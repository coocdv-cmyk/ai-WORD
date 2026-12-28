"""Bit-packed Hyperdimensional Computing (HDC / VSA) primitives.

Everything is done with native CPU bit operations: XOR is binding,
(weighted) majority is bundling and cyclic bit-shift is permutation.
Similarity is Hamming similarity computed via hardware popcount.
"""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict

import numpy as np

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def _popcount(x: np.ndarray) -> int:
    """Population count for uint64 arrays using NumPy 2.x or SWAR fallback."""
    if hasattr(np, "bitwise_count"):
        return int(np.bitwise_count(x).sum(dtype=np.uint64))
    x = x.astype(np.uint64, copy=False)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int(((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).sum(dtype=np.uint64))


class HDC:
    """Hyperdimensional vector algebra over ``dim`` bits packed into uint64 words."""

    def __init__(self, dim: int = 4096, seed: int = 20261228, cache_size: int = 8192):
        if dim % 64 != 0 or dim < 64:
            raise ValueError("HDC dim must be a positive multiple of 64")
        self.dim = int(dim)
        self.words = self.dim // 64
        self.seed = int(seed)
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_size = cache_size
        self._tie = self._generate("__tie_breaker__")

    # ------------------------------------------------------------------ vectors
    def _generate(self, key: str) -> np.ndarray:
        digest = hashlib.blake2b(f"{self.seed}:{key}".encode("utf-8"), digest_size=16).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "little")))
        raw = rng.bytes(self.dim // 8)
        return np.frombuffer(raw, dtype="<u8").astype(np.uint64).copy()

    def vector(self, key: object) -> np.ndarray:
        """Deterministic random hypervector for an atomic symbol."""
        key = str(key)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit.copy()
        vec = self._generate(key)
        self._cache[key] = vec
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return vec.copy()

    def zeros(self) -> np.ndarray:
        return np.zeros(self.words, dtype=np.uint64)

    # ------------------------------------------------------------------ algebra
    @staticmethod
    def bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Binding via bitwise XOR (self-inverse, preserves similarity)."""
        return np.bitwise_xor(a, b)

    def bundle(self, vectors: list[np.ndarray] | tuple[np.ndarray, ...],
               weights: list[float] | None = None) -> np.ndarray:
        """Majority bundling with deterministic tie-breaking."""
        if not vectors:
            return self.zeros()
        stack = np.stack([np.asarray(v, dtype=np.uint64) for v in vectors], axis=0)
        if weights is None:
            weights_arr = np.ones(len(vectors), dtype=np.float64)
        else:
            weights_arr = np.asarray(weights, dtype=np.float64)
            if len(weights_arr) != len(vectors):
                raise ValueError("weights length mismatch")
            if np.any(weights_arr < 0):
                raise ValueError("bundle weights must be non-negative")
        if float(weights_arr.sum()) <= 0:
            return self.zeros()
        bits = np.unpackbits(stack.view(np.uint8), axis=1, bitorder="little")
        scores = bits.T.astype(np.float32) @ weights_arr.astype(np.float32)
        total = float(weights_arr.sum())
        tie_bits = np.unpackbits(self._tie.view(np.uint8), bitorder="little")
        out_bits = (scores + 1e-6 * tie_bits) > (total / 2.0)
        packed = np.packbits(out_bits.astype(np.uint8), bitorder="little")
        return packed.view(np.uint64).astype(np.uint64, copy=True)

    def permute(self, v: np.ndarray, shift: int = 1) -> np.ndarray:
        """Cyclic left shift of the bit string by ``shift`` positions."""
        shift %= self.dim
        if shift == 0:
            return np.asarray(v, dtype=np.uint64).copy()
        ws, bs = divmod(shift, 64)
        v = np.asarray(v, dtype=np.uint64)
        rolled = np.roll(v, -ws) if ws else v
        if bs == 0:
            return rolled.copy()
        left = rolled << np.uint64(bs)
        prev = np.roll(rolled, 1)
        right = prev >> np.uint64(64 - bs)
        return (left | right).astype(np.uint64, copy=False)

    def popcount_distance(self, a: np.ndarray, b: np.ndarray) -> int:
        return _popcount(np.bitwise_xor(np.asarray(a, dtype=np.uint64), np.asarray(b, dtype=np.uint64)))

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Hamming similarity in [-1, 1]; 1.0 means identical."""
        return 1.0 - 2.0 * self.popcount_distance(a, b) / self.dim

    # ------------------------------------------------------------------ text
    def encode_tokens(self, tokens: list[str], order_sensitive: bool = False,
                      max_tokens: int = 192) -> np.ndarray:
        tokens = [t.lower() for t in tokens if t][:max_tokens]
        if not tokens:
            return self.zeros()
        if not order_sensitive:
            return self.bundle([self.vector(f"tok:{t}") for t in tokens])
        pieces: list[np.ndarray] = []
        for i, tok in enumerate(tokens):
            tv = self.vector(f"tok:{tok}")
            pieces.append(self.permute(tv, (7 * i + 1) % self.dim))
            if i + 1 < len(tokens):
                nxt = self.vector(f"tok:{tokens[i + 1]}")
                bigram = self.bind(tv, self.permute(nxt, 3))
                pieces.append(self.permute(bigram, (13 * i + 5) % self.dim))
        return self.bundle(pieces)

    def encode_text(self, text: str, order_sensitive: bool = False,
                    max_tokens: int = 192) -> np.ndarray:
        tokens = _TOKEN_RE.findall(text or "")
        return self.encode_tokens(tokens, order_sensitive=order_sensitive, max_tokens=max_tokens)

    # ------------------------------------------------------------------ io
    def pack(self, v: np.ndarray) -> bytes:
        return np.asarray(v, dtype="<u8").tobytes()

    def unpack(self, data: bytes) -> np.ndarray:
        if len(data) != self.words * 8:
            raise ValueError("bad HDC byte length")
        return np.frombuffer(data, dtype="<u8").astype(np.uint64).copy()
