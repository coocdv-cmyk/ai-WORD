"""Tests for the 1-bit XNOR-popcount GEMV kernel and its NumPy fallback."""

from __future__ import annotations

import numpy as np
import pytest

from omega_core.runtime.kernel import (
    NUMBA_AVAILABLE,
    BitwiseKernel,
    pack_bit_rows,
    pack_bits,
)


def _reference(x_bits: np.ndarray, w_bits: np.ndarray) -> np.ndarray:
    xs = 2 * x_bits.astype(np.int32) - 1
    ws = 2 * w_bits.astype(np.int32) - 1
    return (xs @ ws.T).astype(np.float32)


@pytest.mark.parametrize("cols", [1, 7, 8, 9, 63, 64, 65, 255, 256, 300])
def test_xnor_gemv_matches_exact_reference_for_unaligned_widths(cols):
    rng = np.random.default_rng(100 + cols)
    rows = 17
    x_bits = rng.random(cols) < 0.5
    w_bits = rng.random((rows, cols)) < 0.5
    xp, nbits = pack_bits(x_bits)
    wp, wcols = pack_bit_rows(w_bits)
    assert nbits == cols == wcols
    assert xp.size == (cols + 7) // 8
    ref = _reference(x_bits, w_bits)
    kernel = BitwiseKernel()
    fast = kernel.xnor_gemv(xp, wp, nbits)
    kernel.use_numba = False
    slow = kernel.xnor_gemv(xp, wp, nbits)
    assert fast.dtype == np.float32 and fast.shape == (rows,)
    assert np.array_equal(fast, ref)
    assert np.array_equal(slow, ref)


def test_xnor_matrix_dot_matches_reference():
    rng = np.random.default_rng(3)
    x_bits = rng.random((5, 40)) < 0.5
    w_bits = rng.random((9, 40)) < 0.5
    out = BitwiseKernel().xnor_matrix_dot(x_bits, w_bits)
    assert np.array_equal(out, _reference(x_bits, w_bits))
    with pytest.raises(ValueError):
        BitwiseKernel().xnor_matrix_dot(x_bits, w_bits[:, :10])


def test_xnor_gemv_row_scale_defaults_and_errors():
    rng = np.random.default_rng(5)
    x = rng.integers(0, 256, size=4, dtype=np.uint8)
    w = rng.integers(0, 256, size=(6, 4), dtype=np.uint8)
    kernel = BitwiseKernel()
    base = kernel.xnor_gemv(x, w, 32)
    # Default n_bits is the full width in bits.
    assert np.array_equal(base, kernel.xnor_gemv(x, w, None))
    scaled = kernel.xnor_gemv(x, w, 32, row_scale=0.5)
    assert np.allclose(scaled, base * 0.5)
    with pytest.raises(ValueError):
        kernel.xnor_gemv(x, w[:, :2], 32)
    with pytest.raises(ValueError):
        kernel.xnor_gemv(x, w, 33)
    with pytest.raises(ValueError):
        kernel.xnor_gemv(x, w, -1)
    # 1-D weight arrays are treated as a single row.
    assert kernel.xnor_gemv(x, w[0], 32).shape == (1,)


def test_kernel_benchmark_verifies_numba_against_numpy():
    kernel = BitwiseKernel()
    report = kernel.benchmark(rows=128, cols=256, iterations=2)
    assert report["verified"] is True
    assert report["max_abs_diff_vs_numpy"] == 0.0
    assert report["numba"] == bool(NUMBA_AVAILABLE and kernel.use_numba)
    assert report["kernel"] == "xnor_popcount_1bit"
    assert report["elapsed_s"] >= 0 and report["effective_gops"] > 0
    assert report["rows"] == 128 and report["cols"] == 256 and report["iterations"] == 2
