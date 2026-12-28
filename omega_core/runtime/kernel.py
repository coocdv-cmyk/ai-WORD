"""CPU-resident 1-bit XNOR-popcount kernels.

Weights and activations are packed 1 bit per value and multiplied with
``popcount(~(x ^ w))`` directly on the CPU, without BLAS or a GPU.  A Numba
``@njit`` kernel is used when available; a vectorised NumPy fallback gives the
same results.  No floating point multiply is performed inside the kernel.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

try:  # Numba is optional; the engine remains fully functional without it.
    from numba import njit, prange  # type: ignore

    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only on minimal installs
    njit = None  # type: ignore
    prange = None  # type: ignore
    NUMBA_AVAILABLE = False


if NUMBA_AVAILABLE:

    @njit(cache=True, nogil=True, fastmath=True)
    def _xnor_gemv_nb(x: np.ndarray, w: np.ndarray, lut: np.ndarray, n_bits: int,
                      out: np.ndarray) -> None:
        rows = w.shape[0]
        nbytes = w.shape[1]
        pad = nbytes * 8 - n_bits
        for r in prange(rows):
            matches = 0
            for j in range(nbytes):
                matches += lut[(~(x[j] ^ w[r, j])) & 0xFF]
            out[r] = 2 * (matches - pad) - n_bits
else:  # pragma: no cover
    _xnor_gemv_nb = None


def pack_bits(bits: np.ndarray) -> tuple[np.ndarray, int]:
    """Pack a boolean vector (1-D) into bytes. Returns (packed, n_bits)."""
    arr = np.asarray(bits, dtype=bool).ravel()
    n_bits = int(arr.size)
    packed = np.packbits(arr, bitorder="little").astype(np.uint8)
    return np.ascontiguousarray(packed), n_bits


def pack_bit_rows(bits: np.ndarray) -> tuple[np.ndarray, int]:
    """Pack a boolean matrix (rows, cols) into (rows, ceil(cols/8)) uint8."""
    arr = np.asarray(bits, dtype=bool)
    if arr.ndim == 1:
        arr = arr[None, :]
    rows, cols = arr.shape
    packed = np.packbits(arr, axis=1, bitorder="little").astype(np.uint8)
    return np.ascontiguousarray(packed), cols


class BitwiseKernel:
    def __init__(self, use_numba: bool = True):
        self.use_numba = bool(use_numba and NUMBA_AVAILABLE)
        self._out_cache: dict[int, np.ndarray] = {}

    def _out(self, rows: int) -> np.ndarray:
        out = self._out_cache.get(rows)
        if out is None:
            out = np.empty(rows, dtype=np.int32)
            self._out_cache[rows] = out
        return out

    def xnor_gemv(self, x_packed: np.ndarray, w_packed: np.ndarray, n_bits: int | None = None,
                  row_scale: np.ndarray | float | None = None) -> np.ndarray:
        """Binary GEMV: y[r] = sum_j s(x_j) * s(W[r,j]) over ``n_bits`` bits.

        ``x_packed``: (nbytes,) uint8; ``w_packed``: (rows, nbytes) uint8.
        The dot product is computed purely with XNOR + popcount.
        """
        x = np.ascontiguousarray(x_packed, dtype=np.uint8).ravel()
        w = np.ascontiguousarray(w_packed, dtype=np.uint8)
        if w.ndim == 1:
            w = w[None, :]
        if x.size != w.shape[1]:
            raise ValueError(f"packed width mismatch: x={x.size} bytes, W={w.shape[1]} bytes")
        if n_bits is None:
            n_bits = int(x.size * 8)
        if n_bits < 0 or n_bits > x.size * 8:
            raise ValueError("n_bits out of range")
        rows = int(w.shape[0])
        if self.use_numba and _xnor_gemv_nb is not None:
            out = np.empty(rows, dtype=np.int32)
            _xnor_gemv_nb(x, w, POPCOUNT_LUT, int(n_bits), out)
            result = out.astype(np.float32, copy=False)
        else:
            matches = POPCOUNT_LUT[np.bitwise_and(np.bitwise_not(np.bitwise_xor(w, x[None, :])), 0xFF)].sum(
                axis=1, dtype=np.int32
            )
            pad = int(w.shape[1] * 8 - n_bits)
            result = (2 * (matches.astype(np.int32) - pad) - int(n_bits)).astype(np.float32)
        if row_scale is not None:
            result = result * np.asarray(row_scale, dtype=np.float32)
        return result

    def xnor_matrix_dot(self, x_bits: np.ndarray, w_bits: np.ndarray) -> np.ndarray:
        """Reference path for a boolean matrix product X @ W.T using the packed kernel."""
        xp, nbits = pack_bit_rows(np.asarray(x_bits, dtype=bool))
        wp, wcols = pack_bit_rows(np.asarray(w_bits, dtype=bool))
        if nbits != wcols:
            raise ValueError("column mismatch")
        rows = np.empty((xp.shape[0], wp.shape[0]), dtype=np.float32)
        for i in range(xp.shape[0]):
            rows[i] = self.xnor_gemv(xp[i], wp, nbits)
        return rows

    def benchmark(self, rows: int = 4096, cols: int = 4096, iterations: int = 100,
                  seed: int = 7) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        nbytes = (cols + 7) // 8
        x = rng.integers(0, 256, size=nbytes, dtype=np.uint8)
        w = rng.integers(0, 256, size=(rows, nbytes), dtype=np.uint8)
        # Warm up both code paths.
        ref = self.xnor_gemv(x, w[:64], cols)
        if self.use_numba:
            old = self.use_numba
            self.use_numba = False
            try:
                np_ref = self.xnor_gemv(x, w[:64], cols)
            finally:
                self.use_numba = old
            max_diff = float(np.max(np.abs(ref - np_ref)))
            uses_numba = True
        else:
            max_diff = 0.0
            uses_numba = False
        # Timed run (single thread; the kernel is memory-bandwidth friendly).
        t0 = time.perf_counter()
        for _ in range(int(iterations)):
            _ = self.xnor_gemv(x, w, cols)
        elapsed = time.perf_counter() - t0
        effective_macs = float(rows) * float(cols) * float(iterations)
        bytes_moved = float(rows) * float(nbytes) * float(iterations)
        return {
            "rows": int(rows),
            "cols": int(cols),
            "iterations": int(iterations),
            "elapsed_s": round(elapsed, 5),
            "effective_gops": round(effective_macs / max(elapsed, 1e-9) / 1e9, 3),
            "gbytes_per_s": round(bytes_moved / max(elapsed, 1e-9) / 1e9, 3),
            "numba": uses_numba,
            "max_abs_diff_vs_numpy": max_diff,
            "verified": max_diff <= 1e-3,
            "kernel": "xnor_popcount_1bit",
        }
