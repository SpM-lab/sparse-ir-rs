//! Explicit thread pool handle for C API parallel execution
//!
//! By default, every C API entry point runs sequentially on the calling thread
//! without starting or touching any thread pool. Callers that want parallel
//! execution of SVE or basis construction create a [`spir_threadpool`] with an
//! explicit thread count via [`spir_threadpool_new`], pass it together with a
//! per-call thread budget to `*_threadpool` entry points, and destroy it with
//! [`spir_threadpool_destroy`].

use sparse_ir::threadteam::{Error as ThreadteamError, Exec, Pool};

use crate::ffi::{Out, new_handle, obj, status_call};
use crate::{SPIR_INTERNAL_ERROR, SPIR_INVALID_ARGUMENT, StatusCode};

/// Maximum thread count accepted by the C API (`1..=MAX_THREADPOOL_THREADS`).
///
/// Rejects absurd caller inputs (e.g. `INT_MAX` or huge counts that would
/// exhaust OS thread or virtual-memory limits) before attempting to spawn
/// workers.
pub(crate) const MAX_THREADPOOL_THREADS: usize = 1024;

/// Validate a C API thread count or per-call thread budget (`1..=MAX_THREADPOOL_THREADS`).
pub(crate) fn validate_num_threads(num_threads: libc::c_int) -> Result<usize, StatusCode> {
    let n = usize::try_from(num_threads).map_err(|_| SPIR_INVALID_ARGUMENT)?;
    if n == 0 || n > MAX_THREADPOOL_THREADS {
        return Err(SPIR_INVALID_ARGUMENT);
    }
    Ok(n)
}

/// Map a `threadteam::Error` to a C API status code.
fn status_from_threadteam(err: ThreadteamError) -> StatusCode {
    match err {
        ThreadteamError::ZeroThreads
        | ThreadteamError::ZeroBudget
        | ThreadteamError::InvalidSplit
        | ThreadteamError::SharesExceedBudget { .. }
        | ThreadteamError::SlotsMismatch { .. } => SPIR_INVALID_ARGUMENT,
        ThreadteamError::PoolBuild(_) => SPIR_INTERNAL_ERROR,
        _ => SPIR_INTERNAL_ERROR,
    }
}

/// Opaque thread pool handle for explicit parallel execution in the C API
///
/// Owns a `threadteam::Pool` with a caller-specified number of worker threads
/// and lends an execution budget (`threadteam::Exec`) to `*_threadpool` calls.
/// The handle has unique ownership: create it with `spir_threadpool_new` and
/// destroy it with `spir_threadpool_destroy`.
///
/// Note: The internal structure is hidden using a void pointer so no Rust or
/// scheduler types are exposed to C.
#[repr(C)]
pub struct spir_threadpool {
    pub(crate) _private: *const std::ffi::c_void,
}

impl spir_threadpool {
    /// Build a new thread pool with `num_threads` worker threads.
    pub(crate) fn new(num_threads: usize) -> Result<Self, StatusCode> {
        let pool = Pool::builder()
            .threads(num_threads)
            .build()
            .map_err(status_from_threadteam)?;
        Ok(Self {
            _private: Box::into_raw(Box::new(pool)) as *const std::ffi::c_void,
        })
    }

    /// Borrow the underlying `threadteam::Pool`.
    pub(crate) fn pool(&self) -> &Pool {
        // SAFETY: every `spir_threadpool` is constructed by `Self::new` by
        // boxing a `Pool` with `Box::into_raw`; `_private` is therefore
        // non-null, aligned, live, and unmutated until `Drop`.
        unsafe { &*self._private.cast::<Pool>() }
    }

    /// Mint a fresh linear `threadteam::Exec` token for one C API call.
    ///
    /// The returned token borrows `&self` for the duration of the call and is
    /// never stored across C API calls. Budgets larger than the pool's width
    /// (up to `MAX_THREADPOOL_THREADS`) are clamped to the pool's width,
    /// matching `threadteam::Exec::new`.
    pub(crate) fn exec(&self, num_threads: libc::c_int) -> Result<Exec<'_>, StatusCode> {
        let budget = validate_num_threads(num_threads)?;
        Exec::new(self.pool(), budget).map_err(status_from_threadteam)
    }

    /// Number of worker threads owned by this pool.
    pub(crate) fn width(&self) -> usize {
        self.pool().width().get()
    }
}

impl Drop for spir_threadpool {
    fn drop(&mut self) {
        if !self._private.is_null() {
            // SAFETY: a non-null `_private` came from `Box::into_raw` on a
            // `Box<Pool>` in `Self::new` and `drop` runs once, reclaiming it.
            drop(unsafe { Box::from_raw(self._private.cast_mut().cast::<Pool>()) });
        }
    }
}

/// Create a thread pool with an explicit number of worker threads
///
/// # Arguments
/// * `num_threads` - Number of worker threads to create (must be in `1..=1024`)
/// * `status` - Pointer to store status code
///
/// # Returns
/// * Pointer to a new `spir_threadpool` handle on success, or `NULL` on failure
/// * Status code (when `status` is non-NULL):
///   - `SPIR_COMPUTATION_SUCCESS` (0) on success
///   - `SPIR_INVALID_ARGUMENT` (-6) if `num_threads` is `<= 0` or `> 1024`
///   - `SPIR_INTERNAL_ERROR` (-7) if the OS refuses to start the worker threads
///     or an internal panic occurs
///
/// # Safety
/// * If `status` is non-NULL, it must be aligned and valid for a write of one
///   `StatusCode`. If `status` is NULL, this function returns `NULL` without
///   creating a pool.
/// * The returned handle must be destroyed with `spir_threadpool_destroy` when
///   no longer needed, after all calls using it have returned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_threadpool_new(
    num_threads: libc::c_int,
    status: *mut StatusCode,
) -> *mut spir_threadpool {
    let build = || {
        let n = validate_num_threads(num_threads)?;
        spir_threadpool::new(n)
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Destroy a thread pool created by `spir_threadpool_new`
///
/// Passing `NULL` is a no-op.
///
/// # Safety
/// * A non-NULL `pool` must have been returned by `spir_threadpool_new`, must
///   not have been destroyed already, and must not be used concurrently by any
///   other thread during or after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_threadpool_destroy(pool: *mut spir_threadpool) {
    if !pool.is_null() {
        let _ = crate::ffi_call(std::panic::AssertUnwindSafe(|| {
            // SAFETY: a non-null `pool` is a handle boxed by `spir_threadpool_new`
            // and destroyed at most once by the caller.
            drop(unsafe { Box::from_raw(pool) });
        }));
    }
}

/// Check if a thread pool pointer is non-null
///
/// Note: This only performs a null check. It cannot detect dangling pointers.
///
/// # Safety
/// Only inspects `obj` for null; does not dereference it.
///
/// # Returns
/// `1` if `obj` is non-null, `0` otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_threadpool_is_assigned(obj: *const spir_threadpool) -> i32 {
    if obj.is_null() { 0 } else { 1 }
}

/// Get the number of worker threads owned by a thread pool
///
/// # Arguments
/// * `pool` - Thread pool handle
/// * `num_threads` - Pointer to store the worker thread count
///
/// # Safety
/// `pool` must be NULL or a live `spir_threadpool` handle, and `num_threads`
/// must be NULL or aligned and valid for a write of one `c_int`.
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if `pool` or `num_threads` is NULL
/// * `SPIR_INTERNAL_ERROR` (-7) if an internal error occurs
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_threadpool_get_num_threads(
    pool: *const spir_threadpool,
    num_threads: *mut libc::c_int,
) -> StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // threadpool handle and an aligned writable `c_int`.
        let (pool, out) = unsafe { (obj(pool)?, Out::new(num_threads)?) };
        let width = libc::c_int::try_from(pool.width()).map_err(|_| SPIR_INTERNAL_ERROR)?;
        out.write(width);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SPIR_COMPUTATION_SUCCESS;
    use std::ptr;

    #[test]
    fn threadpool_lifecycle_and_width() {
        let mut status = SPIR_INTERNAL_ERROR;
        let pool = unsafe { spir_threadpool_new(4, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!pool.is_null());
        assert_eq!(unsafe { spir_threadpool_is_assigned(pool) }, 1);

        let mut width = -1;
        assert_eq!(
            unsafe { spir_threadpool_get_num_threads(pool, &mut width) },
            SPIR_COMPUTATION_SUCCESS
        );
        assert_eq!(width, 4);

        unsafe { spir_threadpool_destroy(pool) };
        // Destroying NULL is a safe no-op.
        unsafe { spir_threadpool_destroy(ptr::null_mut()) };
        assert_eq!(unsafe { spir_threadpool_is_assigned(ptr::null()) }, 0);
    }

    #[test]
    fn threadpool_rejects_invalid_thread_counts_and_nulls() {
        for bad in [
            0,
            -1,
            libc::c_int::MIN,
            (MAX_THREADPOOL_THREADS as libc::c_int) + 1,
            100_000,
            libc::c_int::MAX,
        ] {
            let mut status = SPIR_COMPUTATION_SUCCESS;
            let pool = unsafe { spir_threadpool_new(bad, &mut status) };
            assert!(pool.is_null(), "expected NULL for num_threads={bad}");
            assert_eq!(
                status, SPIR_INVALID_ARGUMENT,
                "expected SPIR_INVALID_ARGUMENT for num_threads={bad}"
            );
        }

        // NULL status returns NULL without creating a pool.
        assert!(unsafe { spir_threadpool_new(4, ptr::null_mut()) }.is_null());

        // get_num_threads rejects NULL pool or NULL out pointer.
        let mut width = 0;
        assert_eq!(
            unsafe { spir_threadpool_get_num_threads(ptr::null(), &mut width) },
            SPIR_INVALID_ARGUMENT
        );
        let mut status = SPIR_INTERNAL_ERROR;
        let pool = unsafe { spir_threadpool_new(2, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert_eq!(
            unsafe { spir_threadpool_get_num_threads(pool, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        unsafe { spir_threadpool_destroy(pool) };
    }
}
