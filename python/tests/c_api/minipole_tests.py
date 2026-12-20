"""
Tests for the C API independent DLR constructor and MiniPole entry points.
"""

import numpy as np
import pytest
from ctypes import c_int, c_double, byref, POINTER, c_int64

from pylibsparseir.core import _lib, COMPUTATION_SUCCESS, c_double_complex
from pylibsparseir.constants import (
    SPIR_STATISTICS_FERMIONIC,
    SPIR_STATISTICS_BOSONIC,
    SPIR_ORDER_ROW_MAJOR,
    SPIR_ORDER_COLUMN_MAJOR,
)

SPIR_NOT_SUPPORTED = -5
SPIR_INVALID_ARGUMENT = -6
SPIR_INPUT_DIMENSION_MISMATCH = -3


def _dlr_independent(stat, beta, wmax, eps):
    status = c_int()
    dlr = _lib.spir_dlr_new_independent(stat, beta, wmax, eps, byref(status))
    assert status.value == COMPUTATION_SUCCESS
    return dlr


def _cptr(a):
    return a.ctypes.data_as(POINTER(c_double_complex))


def _green(beta, ns, xs, amps):
    """G[ch, i] = sum_j amps[ch, j] / (i nu_i - xs[j])."""
    z = 1j * np.pi * np.asarray(ns) / beta
    return (amps[:, None, :] / (z[None, :, None] - xs[None, None, :])).sum(axis=2)


@pytest.mark.parametrize("stat", [SPIR_STATISTICS_FERMIONIC, SPIR_STATISTICS_BOSONIC])
def test_dlr_independent_default_points(stat):
    dlr = _dlr_independent(stat, 50.0, 2.0, 1e-10)
    npoles = c_int()
    assert _lib.spir_dlr_get_npoles(dlr, byref(npoles)) == COMPUTATION_SUCCESS
    assert npoles.value > 0

    ntau = c_int()
    assert _lib.spir_basis_get_n_default_taus(dlr, byref(ntau)) == COMPUTATION_SUCCESS
    assert ntau.value == npoles.value
    taus = np.zeros(ntau.value)
    assert _lib.spir_basis_get_default_taus(
        dlr, taus.ctypes.data_as(POINTER(c_double))) == COMPUTATION_SUCCESS
    assert np.all(np.diff(taus) > 0)
    assert 0 <= taus[0] and taus[-1] <= 50.0

    nm = c_int()
    assert _lib.spir_basis_get_n_default_matsus(dlr, False, byref(nm)) == COMPUTATION_SUCCESS
    assert nm.value == npoles.value
    ns = np.zeros(nm.value, dtype=np.int64)
    assert _lib.spir_basis_get_default_matsus(
        dlr, False, ns.ctypes.data_as(POINTER(c_int64))) == COMPUTATION_SUCCESS
    zeta = 1 if stat == SPIR_STATISTICS_FERMIONIC else 0
    assert np.all(np.abs(ns) % 2 == zeta)
    _lib.spir_basis_release(dlr)


def test_dlr_independent_invalid():
    status = c_int()
    dlr = _lib.spir_dlr_new_independent(7, 10.0, 1.0, 1e-8, byref(status))
    assert not dlr
    assert status.value != COMPUTATION_SUCCESS
    dlr = _lib.spir_dlr_new_independent(SPIR_STATISTICS_FERMIONIC, -1.0, 1.0, 1e-8, byref(status))
    assert not dlr
    assert status.value != COMPUTATION_SUCCESS
