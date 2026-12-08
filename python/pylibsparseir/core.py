"""
Core functionality for the SparseIR Python bindings.
"""

import os
import sys
import ctypes
import weakref
from ctypes import c_int, c_double, c_int64, c_size_t, c_bool, POINTER, byref
from ctypes import CDLL
import numpy as np
import platform

from .ctypes_wrapper import spir_kernel, spir_sve_result, spir_basis, spir_funcs, spir_sampling, spir_gemm_backend
from pylibsparseir.constants import COMPUTATION_SUCCESS, SPIR_ORDER_ROW_MAJOR, SPIR_ORDER_COLUMN_MAJOR, SPIR_TWORK_FLOAT64, SPIR_TWORK_FLOAT64X2, SPIR_STATISTICS_FERMIONIC, SPIR_STATISTICS_BOSONIC

__all__ = [
    "KernelHandle", "SVEResultHandle", "BasisHandle", "FuncsHandle",
    "SamplingHandle", "GemmBackendHandle",
    "get_default_blas_backend", "release_blas_backend",
    "logistic_kernel_new", "reg_bose_kernel_new",
    "sve_result_new", "sve_result_get_size", "sve_result_truncate", "sve_result_get_svals",
    "basis_new", "basis_get_size", "basis_get_svals", "basis_get_stats",
    "basis_get_u", "basis_get_v", "basis_get_uhat",
    "funcs_get_size", "funcs_eval_single_float64", "funcs_eval_single_complex128",
    "funcs_get_n_knots", "funcs_get_knots",
    "basis_get_default_tau_sampling_points", "basis_get_default_tau_sampling_points_ext",
    "basis_get_default_omega_sampling_points",
    "basis_get_default_matsubara_sampling_points",
    "basis_get_n_default_matsus_ext", "basis_get_default_matsus_ext",
    "tau_sampling_new", "tau_sampling_new_with_matrix",
    "matsubara_sampling_new", "matsubara_sampling_new_with_matrix",
    "COMPUTATION_SUCCESS", "SPIR_ORDER_ROW_MAJOR", "SPIR_ORDER_COLUMN_MAJOR",
    "SPIR_TWORK_FLOAT64", "SPIR_TWORK_FLOAT64X2",
    "SPIR_STATISTICS_FERMIONIC", "SPIR_STATISTICS_BOSONIC",
    "spir_kernel", "spir_sve_result", "spir_basis", "spir_funcs",
    "spir_sampling", "spir_gemm_backend",
]


def _find_library():
    """Find the SparseIR shared library."""
    if sys.platform == "darwin":
        libname = "libsparse_ir_capi.dylib"
    elif sys.platform == "win32":
        libname = "sparse_ir_capi.dll"
    else:
        libname = "libsparse_ir_capi.so"

    # Try to find the library in common locations
    script_dir = os.path.dirname(os.path.abspath(__file__))
    search_paths = [
        script_dir,  # Same directory as this file
        os.path.join(script_dir, "..", "build"),
        os.path.join(script_dir, "..", "..", "build"),
    ]

    # Try to find workspace root by going up from package location
    # The package might be installed in site-packages, so we need to go up several levels
    current = script_dir
    for _ in range(10):  # Limit search depth
        target_release = os.path.join(current, "target", "release")
        target_debug = os.path.join(current, "target", "debug")
        if os.path.exists(os.path.join(current, "sparse-ir-capi")) or os.path.exists(os.path.join(current, "Cargo.toml")):
            # Found workspace root
            search_paths.append(target_release)
            search_paths.append(target_debug)
            break
        parent = os.path.dirname(current)
        if parent == current:  # Reached filesystem root
            break
        current = parent

    # Also check common workspace locations relative to package
    # From site-packages/pylibsparseir, workspace root is typically 6-7 levels up
    for levels in range(3, 8):
        candidate = script_dir
        for _ in range(levels):
            candidate = os.path.dirname(candidate)
        candidate_release = os.path.join(candidate, "target", "release")
        candidate_debug = os.path.join(candidate, "target", "debug")
        if os.path.exists(candidate_release) or os.path.exists(candidate_debug):
            search_paths.append(candidate_release)
            search_paths.append(candidate_debug)

    for path in search_paths:
        libpath = os.path.join(path, libname)
        if os.path.exists(libpath):
            return libpath

    raise RuntimeError(f"Could not find {libname} in {search_paths}")


class _OwnedHandle:
    """Owning reference to one opaque C handle.

    Every pylibsparseir function that creates a C object returns an instance
    of one of the subclasses below.  The owner calls the matching
    ``spir_*_release`` exactly once: on the first ``close()``, when the owner
    becomes unreachable, or at interpreter exit, whichever comes first.  It is
    also a context manager that closes the handle on exit.

    An open owner can be passed directly to any ``_lib.spir_*`` function
    (ctypes converts it through ``_as_parameter_``) and is truthy.  Once
    released it is falsy, and passing it to C raises ``ctypes.ArgumentError``
    (wrapping a ``ValueError``) instead of handing C a freed pointer.  The raw
    ``_lib.spir_*_release`` entry points refuse owners with
    ``ctypes.ArgumentError``, because the owner would free the handle again;
    call ``close()`` instead.  Do not close a handle while another thread is
    still using it.

    C handles never depend on the handles they were created from: for example
    ``spir_basis_new`` copies the kernel and deep-clones the SVE result, and
    funcs and samplings own their data.  Owners may therefore be closed in any
    order.

    Calling a subclass directly adopts a raw handle returned by a ``_lib``
    call: the owner takes over its release.  Do not release an adopted handle
    through ``_lib`` and do not adopt the same raw handle twice.
    """

    __slots__ = ("_raw", "_finalizer", "__weakref__")

    # Set by each subclass: the C type name and the ctypes type of the raw
    # handles that the generated prototypes return for it.
    _c_type = None
    _raw_type = None

    def __init__(self, raw):
        cls = type(self)
        if raw is None:
            raise ValueError(f"cannot take ownership of a NULL {cls._c_type} handle")
        if not isinstance(raw, cls._raw_type):
            raise TypeError(
                f"{cls.__name__} takes ownership of a raw {cls._c_type} handle "
                f"({cls._raw_type.__name__}) returned by _lib, "
                f"got {type(raw).__name__}")
        if not raw:
            raise ValueError(f"cannot take ownership of a NULL {cls._c_type} handle")
        self._raw = raw
        # The release function is looked up now, not at exit, and the
        # finalizer keeps it and the raw pointer alive, so it can run safely
        # during interpreter shutdown.  It must not reference self.
        release = getattr(_lib, cls._c_type + "_release")
        self._finalizer = weakref.finalize(self, release, raw)

    @property
    def _as_parameter_(self):
        # ctypes uses this to convert the owner into its raw pointer.
        if not self._finalizer.alive:
            raise ValueError(f"{type(self).__name__} has already been released")
        return self._raw

    @property
    def closed(self):
        """True once the handle has been released."""
        return not self._finalizer.alive

    def close(self):
        """Release the handle now.  Closing a released handle does nothing."""
        self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __bool__(self):
        return self._finalizer.alive

    def __repr__(self):
        if self.closed:
            return f"<{type(self).__name__} (released)>"
        address = ctypes.cast(self._raw, ctypes.c_void_p).value
        return f"<{type(self).__name__} at 0x{address:x}>"


# The generated prototypes map `struct spir_X *` to POINTER(spir_X) (see
# _normalize_type_string), so raw handles are instances of those types; the
# GEMM backend is special-cased there to `spir_gemm_backend` itself.

class KernelHandle(_OwnedHandle):
    """Owned ``spir_kernel`` handle, released with ``spir_kernel_release``."""
    __slots__ = ()
    _c_type = "spir_kernel"
    _raw_type = POINTER(spir_kernel)


class SVEResultHandle(_OwnedHandle):
    """Owned ``spir_sve_result`` handle, released with ``spir_sve_result_release``."""
    __slots__ = ()
    _c_type = "spir_sve_result"
    _raw_type = POINTER(spir_sve_result)


class BasisHandle(_OwnedHandle):
    """Owned ``spir_basis`` handle, released with ``spir_basis_release``."""
    __slots__ = ()
    _c_type = "spir_basis"
    _raw_type = POINTER(spir_basis)


class FuncsHandle(_OwnedHandle):
    """Owned ``spir_funcs`` handle, released with ``spir_funcs_release``."""
    __slots__ = ()
    _c_type = "spir_funcs"
    _raw_type = POINTER(spir_funcs)


class SamplingHandle(_OwnedHandle):
    """Owned ``spir_sampling`` handle, released with ``spir_sampling_release``."""
    __slots__ = ()
    _c_type = "spir_sampling"
    _raw_type = POINTER(spir_sampling)


class GemmBackendHandle(_OwnedHandle):
    """Owned ``spir_gemm_backend`` handle, released with ``spir_gemm_backend_release``."""
    __slots__ = ()
    _c_type = "spir_gemm_backend"
    _raw_type = spir_gemm_backend


_HANDLE_TYPES = (KernelHandle, SVEResultHandle, BasisHandle, FuncsHandle,
                 SamplingHandle, GemmBackendHandle)


class _RawReleaseArgument:
    """``argtypes`` converter for the raw ``_lib.spir_*_release`` entry points.

    Raw handles (created directly through ``_lib``) and ``None`` convert as
    before.  Owners are refused: releasing an owned handle through the raw
    entry point would free it a second time when the owner is finalized.
    """

    _raw_type = None
    _release_name = None

    @classmethod
    def from_param(cls, obj):
        if isinstance(obj, _OwnedHandle):
            raise TypeError(
                f"{type(obj).__name__} is owned by pylibsparseir and released "
                f"automatically; call its close() method instead of "
                f"{cls._release_name}(), which would free it twice")
        return cls._raw_type.from_param(obj)


def _guard_raw_release_prototypes():
    """Make each raw ``spir_*_release`` prototype refuse owned handles."""
    for handle_type in _HANDLE_TYPES:
        name = handle_type._c_type + "_release"
        argument = type(f"_{name}_argument", (_RawReleaseArgument,), {
            "_raw_type": handle_type._raw_type,
            "_release_name": name,
        })
        release = getattr(_lib, name)
        release.argtypes = [argument]
        release.restype = None


def _adopt_result(handle_type, raw, status, failure):
    """Take ownership of the handle returned by a C constructor.

    ``failure`` prefixes the error raised when the call did not succeed.
    """
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"{failure}: {status}")
    if not raw:
        raise RuntimeError(
            f"{failure}: C API returned a NULL handle with status {status}")
    return handle_type(raw)


def _check_cpu_supports_build(lib):
    """Raise if the library uses the fused multiply-add and the CPU lacks it.

    The default build of libsparseir uses FMA instructions (x86-64 CPUs
    since 2013, every aarch64 CPU); on a CPU without them the first one would
    kill the process with SIGILL. Both functions are safe to call on any CPU.
    A library older than this check does not export them and is not checked.
    """
    if not (hasattr(lib, "spir_build_uses_fma") and hasattr(lib, "spir_cpu_has_fma")):
        return
    lib.spir_build_uses_fma.argtypes = []
    lib.spir_build_uses_fma.restype = ctypes.c_int
    lib.spir_cpu_has_fma.argtypes = []
    lib.spir_cpu_has_fma.restype = ctypes.c_int
    if lib.spir_build_uses_fma() and not lib.spir_cpu_has_fma():
        # PyPI has wheels only, so the source build comes from the git tag.
        try:
            from importlib.metadata import version
            ref = "v" + version("pylibsparseir")
        except Exception:
            ref = "main"
        raise RuntimeError(
            "libsparseir was built for CPUs with the fused multiply-add (FMA) "
            "instruction, which this CPU does not have. Build pylibsparseir "
            "from source without it: "
            'RUSTFLAGS="-C target-feature=-fma" pip install '
            f'"pylibsparseir @ git+https://github.com/SpM-lab/sparse-ir-rs@{ref}'
            '#subdirectory=python"')


# Load the library
_blas_backend = None
try:
    import scipy.linalg.cython_blas as blas
    # dgemm capsule
    # Get the PyCapsule objects for dgemm and zgemm
    capsule = blas.__pyx_capi__["dgemm"]
    capsule_z = blas.__pyx_capi__["zgemm"]

    # Get the name of the PyCapsule (optional, but safer to be explicit)
    ctypes.pythonapi.PyCapsule_GetName.restype = ctypes.c_char_p
    ctypes.pythonapi.PyCapsule_GetName.argtypes = [ctypes.py_object]
    name = ctypes.pythonapi.PyCapsule_GetName(capsule)
    name_z = ctypes.pythonapi.PyCapsule_GetName(capsule_z)
    # Extract the pointer from the PyCapsule
    ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
    ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [
        ctypes.py_object, ctypes.c_char_p]
    ptr = ctypes.pythonapi.PyCapsule_GetPointer(capsule, name)
    ptr_z = ctypes.pythonapi.PyCapsule_GetPointer(capsule_z, name_z)

    _lib = ctypes.CDLL(_find_library())
    # Before anything that may execute an FMA instruction
    _check_cpu_supports_build(_lib)

    # Create GEMM backend handle from SciPy BLAS functions
    # Note: SciPy BLAS typically uses LP64 interface (32-bit integers)
    _lib.spir_gemm_backend_new_from_fblas_lp64.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _lib.spir_gemm_backend_new_from_fblas_lp64.restype = spir_gemm_backend
    _blas_backend = _lib.spir_gemm_backend_new_from_fblas_lp64(ptr, ptr_z)

    if not _blas_backend:
        raise RuntimeError("Failed to create BLAS backend handle")
    # Owned like every other handle: released once, at the latest at exit.
    _blas_backend = GemmBackendHandle(_blas_backend)

    if os.environ.get("SPARSEIR_DEBUG", "").lower() in ("1", "true", "yes", "on"):
        print(f"[core.py] Created SciPy BLAS backend handle")
        print(f"[core.py] Registered SciPy BLAS dgemm @ {hex(ptr)}")
        print(f"[core.py] Registered SciPy BLAS zgemm @ {hex(ptr_z)}")
except Exception as e:
    raise RuntimeError(f"Failed to load SparseIR library: {e}")

# Module-level variable to store the default BLAS backend
# Users can pass None to use default backend, or pass _blas_backend explicitly
_default_blas_backend = _blas_backend

def get_default_blas_backend():
    """Get the default BLAS backend handle (created from SciPy BLAS at import).

    Returns:
        GemmBackendHandle: The process-wide default backend.  It is owned by
        pylibsparseir and released at interpreter exit; once it has been
        released with ``release_blas_backend``, passing it to C raises
        ``ctypes.ArgumentError``.
    """
    return _default_blas_backend

def release_blas_backend(backend):
    """Release a BLAS backend handle.

    Args:
        backend: A ``GemmBackendHandle`` (such as the default backend), which
            is closed; releasing it again does nothing.  A raw
            ``spir_gemm_backend`` pointer created directly through ``_lib`` is
            released with ``spir_gemm_backend_release`` and must not be
            released twice.  ``None`` is ignored.
    """
    if isinstance(backend, GemmBackendHandle):
        backend.close()
    elif backend:
        _lib.spir_gemm_backend_release(backend)


class c_double_complex(ctypes.Structure):
    """complex is a c structure
    https://docs.python.org/3/library/ctypes.html#module-ctypes suggests
    to use ctypes.Structure to pass structures (and, therefore, complex)
    See: https://stackoverflow.com/questions/13373291/complex-number-in-ctypes
    """
    _fields_ = [("real", ctypes.c_double), ("imag", ctypes.c_double)]

    @property
    def value(self):
        return self.real+1j*self.imag  # fields declared above

# Set up function prototypes using auto-generated bindings
try:
    from .ctypes_autogen import FUNCTIONS, c_double_complex as _autogen_c_double_complex
    # Use the generated c_double_complex if available, otherwise use the one defined below
    # (They should be identical, but we keep the local definition for backward compatibility)
except ImportError:
    # Fallback: if autogen file doesn't exist, use manual setup
    FUNCTIONS = {}
    print("WARNING: ctypes_autogen.py not found. Run tools/gen_ctypes.py to generate it.")


def _normalize_type_string(type_str):
    """Normalize type string by replacing 'struct X' with 'X' for eval compatibility."""
    # Special case: spir_gemm_backend is already a POINTER type, so POINTER(struct spir_gemm_backend)
    # should map to just spir_gemm_backend, not POINTER(spir_gemm_backend)
    if type_str == 'POINTER(struct spir_gemm_backend)':
        return 'spir_gemm_backend'

    # Replace 'struct spir_*' with 'spir_*' and 'struct Complex64' with 'c_double_complex'
    # This allows eval() to work with the type_map
    normalized = type_str.replace('struct spir_kernel', 'spir_kernel')
    normalized = normalized.replace('struct spir_funcs', 'spir_funcs')
    normalized = normalized.replace('struct spir_basis', 'spir_basis')
    normalized = normalized.replace('struct spir_sampling', 'spir_sampling')
    normalized = normalized.replace('struct spir_sve_result', 'spir_sve_result')
    normalized = normalized.replace('struct spir_gemm_backend', 'spir_gemm_backend')
    normalized = normalized.replace('struct spir_pole_repr', 'spir_pole_repr')
    normalized = normalized.replace('struct spir_threadpool', 'spir_threadpool')
    normalized = normalized.replace('struct Complex64', 'c_double_complex')
    return normalized


def _setup_prototypes():
    """Set up function prototypes from auto-generated bindings."""
    if not FUNCTIONS:
        # Fallback to manual setup if generation failed
        return

    # Import necessary types into local namespace for eval
    from ctypes import c_int, c_double, c_int64, c_size_t, c_bool, POINTER, c_char_p
    from .ctypes_wrapper import (
        spir_kernel, spir_funcs, spir_basis, spir_sampling, spir_sve_result,
        spir_gemm_backend, spir_pole_repr, spir_threadpool,
    )
    # Use the c_double_complex from this module (core.py), not from ctypes_autogen
    # This ensures type consistency

    # Type mapping for eval
    type_map = {
        'c_int': c_int, 'c_double': c_double, 'c_int64': c_int64,
        'c_size_t': c_size_t, 'c_bool': c_bool,
        'POINTER': POINTER, 'c_char_p': c_char_p,
        'spir_kernel': spir_kernel, 'spir_funcs': spir_funcs,
        'spir_basis': spir_basis, 'spir_sampling': spir_sampling,
        'spir_sve_result': spir_sve_result,
        'spir_gemm_backend': spir_gemm_backend,
        'spir_pole_repr': spir_pole_repr,
        'spir_threadpool': spir_threadpool,
        'c_double_complex': c_double_complex,  # Use the one defined in this module
    }

    # Apply generated prototypes to the library
    for name, (restype_str, argtypes_list) in FUNCTIONS.items():
        if not hasattr(_lib, name):
            continue

        func = getattr(_lib, name)
        try:
            # Evaluate restype
            if restype_str == 'None':
                func.restype = None
            else:
                normalized_restype = _normalize_type_string(restype_str)
                func.restype = eval(normalized_restype, globals(), type_map)

            # Evaluate argtypes
            evaluated_argtypes = []
            for i, argtype_str in enumerate(argtypes_list):
                normalized_argtype = _normalize_type_string(argtype_str)
                try:
                    evaluated_argtypes.append(eval(normalized_argtype, globals(), type_map))
                except (NameError, AttributeError, SyntaxError) as e:
                    # If evaluation fails for this argument, skip setting argtypes for this function
                    if os.environ.get("SPARSEIR_DEBUG", "").lower() in ("1", "true", "yes", "on"):
                        print(f"WARNING: Could not evaluate argtype {i} '{argtype_str}' (normalized: '{normalized_argtype}') for {name}: {e}")
                    raise  # Re-raise to skip this function
            func.argtypes = evaluated_argtypes
        except (NameError, AttributeError, SyntaxError) as e:
            # Skip functions that can't be evaluated (might be missing types)
            if os.environ.get("SPARSEIR_DEBUG", "").lower() in ("1", "true", "yes", "on"):
                print(f"WARNING: Could not set prototype for {name}: {e}")


_setup_prototypes()
_guard_raw_release_prototypes()

# Python wrapper functions
#
# Every function below that creates a C object returns an owning handle
# (KernelHandle, SVEResultHandle, BasisHandle, FuncsHandle or SamplingHandle);
# see _OwnedHandle for the ownership model.


def logistic_kernel_new(lambda_val):
    """Create a new logistic kernel.

    Returns:
        KernelHandle: owned handle, released automatically (or by ``close()``).
    """
    status = c_int()
    kernel = _lib.spir_logistic_kernel_new(lambda_val, byref(status))
    return _adopt_result(KernelHandle, kernel, status.value,
                         "Failed to create logistic kernel")


def reg_bose_kernel_new(lambda_val):
    """Create a new regularized bosonic kernel.

    Returns:
        KernelHandle: owned handle, released automatically (or by ``close()``).
    """
    status = c_int()
    kernel = _lib.spir_reg_bose_kernel_new(lambda_val, byref(status))
    return _adopt_result(KernelHandle, kernel, status.value,
                         "Failed to create regularized bosonic kernel")


def sve_result_new(kernel, epsilon, cutoff=None, lmax=None, n_gauss=None, Twork=None):
    """Create a new SVE result.

    Note: cutoff parameter is deprecated and ignored (C-API doesn't have it).
    It's kept for backward compatibility but not passed to C-API.

    Returns:
        SVEResultHandle: owned handle, released automatically (or by
        ``close()``).  It does not depend on ``kernel``.
    """
    # Validate epsilon
    if epsilon <= 0:
        raise RuntimeError(
            f"Failed to create SVE result: epsilon must be positive, got {epsilon}")

    # Note: cutoff parameter was removed from C-API, kept for backward compatibility
    if lmax is None:
        lmax = -1
    if n_gauss is None:
        n_gauss = -1
    if Twork is None:
        Twork = SPIR_TWORK_FLOAT64X2

    status = c_int()
    # C-API signature: spir_sve_result_new(kernel, epsilon, lmax, n_gauss, Twork, status)
    sve = _lib.spir_sve_result_new(
        kernel, c_double(epsilon), c_int(lmax), c_int(n_gauss), c_int(Twork), byref(status))
    return _adopt_result(SVEResultHandle, sve, status.value,
                         "Failed to create SVE result")


def sve_result_get_size(sve):
    """Get the size of an SVE result."""
    size = c_int()
    status = _lib.spir_sve_result_get_size(sve, byref(size))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get SVE result size: {status}")
    return size.value

def sve_result_truncate(sve, epsilon, max_size):
    """Truncate an SVE result.

    Returns:
        SVEResultHandle: a new, independently owned handle; ``sve`` itself is
        left unchanged and stays owned by its caller.
    """
    status = c_int()
    truncated = _lib.spir_sve_result_truncate(sve, epsilon, max_size, byref(status))
    return _adopt_result(SVEResultHandle, truncated, status.value,
                         "Failed to truncate SVE result")

def sve_result_get_svals(sve):
    """Get the singular values from an SVE result."""
    size = sve_result_get_size(sve)
    svals = np.zeros(size, dtype=np.float64)
    status = _lib.spir_sve_result_get_svals(
        sve, svals.ctypes.data_as(POINTER(c_double)))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get singular values: {status}")
    return svals

def basis_new(statistics, beta, omega_max, epsilon, kernel, sve, max_size):
    """Create a new basis.

    Returns:
        BasisHandle: owned handle, released automatically (or by ``close()``).
        The C basis copies what it needs from ``kernel`` and ``sve``, which
        may be released independently.
    """
    status = c_int()
    basis = _lib.spir_basis_new(
        statistics, beta, omega_max, epsilon, kernel, sve, max_size, byref(status)
    )
    return _adopt_result(BasisHandle, basis, status.value,
                         "Failed to create basis")


def basis_get_size(basis):
    """Get the size of a basis."""
    size = c_int()
    status = _lib.spir_basis_get_size(basis, byref(size))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get basis size: {status}")
    return size.value


def basis_get_svals(basis):
    """Get the singular values of a basis."""
    size = basis_get_size(basis)
    svals = np.zeros(size, dtype=np.float64)
    status = _lib.spir_basis_get_svals(
        basis, svals.ctypes.data_as(POINTER(c_double)))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get singular values: {status}")
    return svals


def basis_get_stats(basis):
    """Get the statistics type of a basis."""
    stats = c_int()
    status = _lib.spir_basis_get_stats(basis, byref(stats))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get basis statistics: {status}")
    return stats.value


def basis_get_u(basis):
    """Get the imaginary-time basis functions.

    Returns:
        FuncsHandle: a new owned handle per call, independent of ``basis``.
    """
    status = c_int()
    funcs = _lib.spir_basis_get_u(basis, byref(status))
    return _adopt_result(FuncsHandle, funcs, status.value,
                         "Failed to get u basis functions")


def basis_get_v(basis):
    """Get the real-frequency basis functions.

    Returns:
        FuncsHandle: a new owned handle per call, independent of ``basis``.
    """
    status = c_int()
    funcs = _lib.spir_basis_get_v(basis, byref(status))
    return _adopt_result(FuncsHandle, funcs, status.value,
                         "Failed to get v basis functions")


def basis_get_uhat(basis):
    """Get the Matsubara frequency basis functions.

    Returns:
        FuncsHandle: a new owned handle per call, independent of ``basis``.
    """
    status = c_int()
    funcs = _lib.spir_basis_get_uhat(basis, byref(status))
    return _adopt_result(FuncsHandle, funcs, status.value,
                         "Failed to get uhat basis functions")


def funcs_get_size(funcs):
    """Get the size of a basis function set."""
    size = c_int()
    status = _lib.spir_funcs_get_size(funcs, byref(size))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get function size: {status}")
    return size.value

# TODO: Rename funcs_eval_single


def funcs_eval_single_float64(funcs, x):
    """Evaluate basis functions at a single point."""
    # Get number of functions
    size = c_int()
    status = _lib.spir_funcs_get_size(funcs, byref(size))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get function size: {status}")

    # Prepare output array
    out = np.zeros(size.value, dtype=np.float64)

    # Evaluate
    status = _lib.spir_funcs_eval(
        funcs, c_double(x),
        out.ctypes.data_as(POINTER(c_double))
    )
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to evaluate functions: {status}")

    return out

# TODO: Rename to funcs_eval_matsu_single


def funcs_eval_single_complex128(funcs, x):
    """Evaluate basis functions at a single point."""
    # Get number of functions
    size = c_int()
    status = _lib.spir_funcs_get_size(funcs, byref(size))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get function size: {status}")

    # Prepare output array
    out = np.zeros(size.value, dtype=np.complex128)

    # Evaluate
    status = _lib.spir_funcs_eval_matsu(
        funcs, c_int64(x),
        out.ctypes.data_as(POINTER(c_double_complex))
    )
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to evaluate functions: {status}")

    return out


def funcs_get_n_knots(funcs):
    """Get the number of knots of the underlying piecewise Legendre polynomial."""
    n_knots = c_int()
    status = _lib.spir_funcs_get_n_knots(funcs, byref(n_knots))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get number of knots: {status}")
    return n_knots.value


def funcs_get_knots(funcs):
    """Get the knots of the underlying piecewise Legendre polynomial."""
    n_knots = funcs_get_n_knots(funcs)
    knots = np.zeros(n_knots, dtype=np.float64)
    status = _lib.spir_funcs_get_knots(
        funcs, knots.ctypes.data_as(POINTER(c_double)))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get knots: {status}")
    return knots


def basis_get_default_tau_sampling_points(basis):
    """Get default tau sampling points for a basis."""
    # Get number of points
    n_points = c_int()
    status = _lib.spir_basis_get_n_default_taus(basis, byref(n_points))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(
            f"Failed to get number of default tau points: {status}")

    # Get the points
    points = np.zeros(n_points.value, dtype=np.float64)
    status = _lib.spir_basis_get_default_taus(
        basis, points.ctypes.data_as(POINTER(c_double)))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get default tau points: {status}")

    return points


def basis_get_default_tau_sampling_points_ext(basis, n_points):
    """Get default tau sampling points for a basis."""
    points = np.zeros(n_points, dtype=np.float64)
    n_points_returned = c_int()
    status = _lib.spir_basis_get_default_taus_ext(
        basis, n_points, points.ctypes.data_as(POINTER(c_double)), byref(n_points_returned))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get default tau points: {status}")
    # The C API writes only n_points_returned = min(n_points, available) points.
    return points[:n_points_returned.value]


def basis_get_default_omega_sampling_points(basis):
    """Get default omega (real frequency) sampling points for a basis."""
    # Get number of points
    n_points = c_int()
    status = _lib.spir_basis_get_n_default_ws(basis, byref(n_points))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(
            f"Failed to get number of default omega points: {status}")

    # Get the points
    points = np.zeros(n_points.value, dtype=np.float64)
    status = _lib.spir_basis_get_default_ws(
        basis, points.ctypes.data_as(POINTER(c_double)))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get default omega points: {status}")

    return points


def basis_get_default_matsubara_sampling_points(basis, positive_only=False):
    """Get default Matsubara sampling points for a basis."""
    # Get number of points
    n_points = c_int()
    status = _lib.spir_basis_get_n_default_matsus(
        basis, c_bool(positive_only), byref(n_points))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(
            f"Failed to get number of default Matsubara points: {status}")

    # Get the points
    points = np.zeros(n_points.value, dtype=np.int64)
    status = _lib.spir_basis_get_default_matsus(basis, c_bool(
        positive_only), points.ctypes.data_as(POINTER(c_int64)))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get default Matsubara points: {status}")

    return points


def basis_get_n_default_matsus_ext(basis, basis_size, positive_only, fence=False):
    """Get the number of default Matsubara sampling points for a basis size.

    ``basis_size`` is the size of the basis the points are chosen for; for an
    augmented basis, pass the augmented size.
    """
    n_points_total = c_int()
    status = _lib.spir_basis_get_n_default_matsus_ext(
        basis, c_bool(positive_only), c_bool(fence), c_int(basis_size), byref(n_points_total))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(
            f"Failed to get number of default Matsubara points: {status}")
    return n_points_total.value


def basis_get_default_matsus_ext(basis, basis_size, positive_only, fence=False):
    """Get default Matsubara sampling points for a basis size.

    ``basis_size`` is the size of the basis the points are chosen for; for an
    augmented basis, pass the augmented size. Returns all points.
    """
    n_points = basis_get_n_default_matsus_ext(basis, basis_size, positive_only, fence)
    points = np.zeros(n_points, dtype=np.int64)
    n_points_total = c_int()
    status = _lib.spir_basis_get_default_matsus_ext(
        basis, c_bool(positive_only), c_bool(fence), c_int(basis_size), c_int(n_points),
        points.ctypes.data_as(POINTER(c_int64)), byref(n_points_total))
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"Failed to get default Matsubara points: {status}")
    if n_points_total.value != n_points:
        raise RuntimeError(
            f"Default Matsubara point count changed between calls: "
            f"{n_points} then {n_points_total.value}")
    return points


def tau_sampling_new(basis, sampling_points=None):
    """Create a new tau sampling object.

    Returns:
        SamplingHandle: owned handle, released automatically (or by
        ``close()``), independent of ``basis``.
    """
    if sampling_points is None:
        sampling_points = basis_get_default_tau_sampling_points(basis)

    sampling_points = np.asarray(sampling_points, dtype=np.float64)
    n_points = len(sampling_points)

    status = c_int()
    sampling = _lib.spir_tau_sampling_new(
        basis, n_points,
        sampling_points.ctypes.data_as(POINTER(c_double)),
        byref(status)
    )
    return _adopt_result(SamplingHandle, sampling, status.value,
                         "Failed to create tau sampling")


def _statistics_to_c(statistics):
    """Convert statistics to c type."""
    if statistics == "F":
        return SPIR_STATISTICS_FERMIONIC
    elif statistics == "B":
        return SPIR_STATISTICS_BOSONIC
    else:
        raise ValueError(f"Invalid statistics: {statistics}")


def tau_sampling_new_with_matrix(basis, statistics, sampling_points, matrix):
    """Create a new tau sampling object with a matrix.

    Returns:
        SamplingHandle: owned handle, released automatically (or by
        ``close()``), independent of ``basis``.
    """
    status = c_int()
    sampling = _lib.spir_tau_sampling_new_with_matrix(
        SPIR_ORDER_ROW_MAJOR,
        _statistics_to_c(statistics),
        basis_get_size(basis),
        len(sampling_points),
        sampling_points.ctypes.data_as(POINTER(c_double)),
        matrix.ctypes.data_as(POINTER(c_double)),
        byref(status)
    )
    return _adopt_result(SamplingHandle, sampling, status.value,
                         "Failed to create tau sampling")


def matsubara_sampling_new(basis, positive_only=False, sampling_points=None):
    """Create a new Matsubara sampling object.

    Returns:
        SamplingHandle: owned handle, released automatically (or by
        ``close()``), independent of ``basis``.
    """
    if sampling_points is None:
        sampling_points = basis_get_default_matsubara_sampling_points(
            basis, positive_only)

    sampling_points = np.asarray(sampling_points, dtype=np.int64)
    n_points = len(sampling_points)

    status = c_int()
    sampling = _lib.spir_matsu_sampling_new(
        basis, c_bool(positive_only), n_points,
        sampling_points.ctypes.data_as(POINTER(c_int64)),
        byref(status)
    )
    return _adopt_result(SamplingHandle, sampling, status.value,
                         "Failed to create Matsubara sampling")


def matsubara_sampling_new_with_matrix(statistics, basis_size, positive_only, sampling_points, matrix):
    """Create a new Matsubara sampling object with a matrix.

    Returns:
        SamplingHandle: owned handle, released automatically (or by
        ``close()``).
    """
    status = c_int()
    sampling = _lib.spir_matsu_sampling_new_with_matrix(
        SPIR_ORDER_ROW_MAJOR,                           # order
        _statistics_to_c(statistics),                   # statistics
        c_int(basis_size),                              # basis_size
        c_bool(positive_only),                          # positive_only
        c_int(len(sampling_points)),                    # num_points
        sampling_points.ctypes.data_as(POINTER(c_int64)),  # points
        matrix.ctypes.data_as(POINTER(c_double_complex)),  # matrix
        byref(status)                                   # status
    )
    return _adopt_result(SamplingHandle, sampling, status.value,
                         "Failed to create Matsubara sampling")
