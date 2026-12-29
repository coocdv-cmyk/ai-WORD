"""Online Hebbian associative memory (zero-retraining, CPU, O(k^2) per update).

Tokens are hashed into ``dim`` slots; a sparse k-winner-take-all code is formed
per context window and the outer product of the active code updates a symmetric
synaptic matrix with local decay.  This is a real online-learning mechanism:
there is no gradient step and no stored training set.  Unicode tokenization
allows associations to form in any script and across languages that co-occur.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..memory.text import STOPWORDS, tokenize
from ..utils import atomic_write_bytes, zstd_compress, zstd_decompress

MAGIC = b"OMHB1"


class HebbianMemory:
    def __init__(self, dim: int = 2048, active: int = 24, lr: float = 0.06,
                 decay: float = 2e-5, seed: int = 20261228, window: int = 48,
                 stride: int = 32, max_tokens_per_slot: int = 16):
        if dim < 64:
            raise ValueError("dim too small")
        self.dim = int(dim)
        self.active = int(active)
        self.lr = float(lr)
        self.decay = float(decay)
        self.seed = int(seed)
        self.window = int(window)
        self.stride = int(stride)
        self.max_tokens_per_slot = int(max_tokens_per_slot)
        self.weights = np.zeros((self.dim, self.dim), dtype=np.float32)
        self.slot_tokens: list[Counter[str]] = [Counter() for _ in range(self.dim)]
        self.observations = 0
        self.tokens_seen = 0
        self._since_decay = 0

    # ------------------------------------------------------------------ hashing
    def slot(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.dim

    def _register(self, token: str, weight: float = 1.0) -> int:
        idx = self.slot(token)
        counter = self.slot_tokens[idx]
        counter[token] += weight
        if len(counter) > self.max_tokens_per_slot:
            # Keep only the strongest tokens to bound memory on unbounded streams.
            top = counter.most_common(self.max_tokens_per_slot // 2)
            counter.clear()
            counter.update(dict(top))
        return idx

    def canonical_token(self, slot: int) -> str | None:
        counter = self.slot_tokens[slot]
        return counter.most_common(1)[0][0] if counter else None

    # ------------------------------------------------------------------ learning
    @staticmethod
    def _clean_tokens(tokens: Iterable[str]) -> list[str]:
        out: list[str] = []
        for tok in tokens:
            tok = tok.lower()
            if len(tok) < 2 and not tok.isdigit():
                continue
            if tok in STOPWORDS:
                continue
            out.append(tok)
        return out

    def observe(self, text_or_tokens: str | Iterable[str], weight: float = 1.0,
                register_only: bool = False) -> int:
        """Learn from a stream of tokens. Returns the number of context updates."""
        raw_tokens = tokenize(text_or_tokens) if isinstance(text_or_tokens, str) else list(text_or_tokens)
        tokens = self._clean_tokens(raw_tokens)
        if not tokens:
            return 0
        self.tokens_seen += len(tokens)
        if register_only:
            for tok in tokens:
                self._register(tok, 0.25)
            return 0

        updates = 0
        n = len(tokens)
        if n <= self.window:
            windows = [tokens]
        else:
            starts = list(range(0, n - self.window + 1, self.stride))
            if starts[-1] != n - self.window:
                starts.append(n - self.window)
            windows = [tokens[s: s + self.window] for s in starts]
        # Normalize influence per call so long documents do not saturate weights.
        per_window = float(weight) / max(1.0, len(windows) ** 0.5)
        for window_tokens in windows:
            counts: dict[int, float] = {}
            for tok in window_tokens:
                idx = self._register(tok, 0.25)
                counts[idx] = counts.get(idx, 0.0) + 1.0
            if len(counts) < 2:
                continue
            items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: self.active]
            slots = np.fromiter((idx for idx, _ in items), dtype=np.int64, count=len(items))
            raw = np.fromiter((c for _, c in items), dtype=np.float32, count=len(items))
            vec = np.sqrt(raw)
            norm = float(np.linalg.norm(vec))
            if norm <= 0:
                continue
            vec = vec / norm
            delta = (self.lr * per_window) * np.outer(vec, vec).astype(np.float32)
            block = self.weights[np.ix_(slots, slots)]
            block += delta
            np.clip(block, -1.0, 1.0, out=block)
            self.weights[np.ix_(slots, slots)] = block
            self.observations += 1
            updates += 1
            self._since_decay += 1
            if self._since_decay >= 64:
                self._apply_decay()
        return updates

    def _apply_decay(self) -> None:
        if self.decay > 0:
            self.weights *= np.float32(1.0 - self.decay)
        self._since_decay = 0

    def homeostasis(self, target_density: float = 0.5,
                    prune_quantile: float | None = None,
                    weak_threshold: float | None = None,
                    max_abs: float = 1.0) -> dict[str, Any]:
        """Normalise and sparsify the association matrix.

        Keeps the strongest symmetric associations up to ``target_density``,
        drops very weak weights, preserves symmetry and rescales if the peak
        magnitude exceeds ``max_abs``.  This prevents Hebbian saturation where
        almost every pair of slots carries a non-zero weight.
        """
        n = self.dim
        total = n * n
        w = np.asarray(self.weights, dtype=np.float32)
        if not np.isfinite(w).all():
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        # Enforce symmetry: the Hebbian matrix is an undirected association map.
        w = ((w + w.T) * np.float32(0.5)).astype(np.float32)

        before_nz = int(np.count_nonzero(w))
        before_density = before_nz / float(total) if total else 0.0
        before_max = float(np.max(np.abs(w))) if w.size else 0.0

        target = float(target_density)
        if prune_quantile is not None:
            q = float(prune_quantile)
            if q > 1.0:
                q = q / 100.0
            q = min(1.0, max(0.0, q))
            target = min(target, max(0.0, 1.0 - q))
        target = min(1.0, max(0.0, target))

        if weak_threshold is None:
            weak_cut = max(1e-6, before_max * 1e-4) if before_max > 0 else 0.0
        else:
            weak_cut = max(0.0, float(weak_threshold))
        if weak_cut > 0:
            w = np.where(np.abs(w) >= weak_cut, w, 0.0).astype(np.float32)

        threshold = weak_cut
        if target < 1.0:
            iu = np.triu_indices(n)
            vals = np.abs(w[iu])
            nz = np.flatnonzero(vals > 0)
            max_full = int(np.floor(target * total + 1e-9))
            if nz.size == 0 or max_full <= 0:
                w = np.zeros((n, n), dtype=np.float32)
                threshold = float(np.max(vals)) if vals.size else 0.0
            else:
                order = nz[np.argsort(-vals[nz], kind="stable")]
                is_diag = (iu[0][order] == iu[1][order])
                costs = np.where(is_diag, 1, 2)
                cumulative = np.cumsum(costs)
                keep_count = int(np.searchsorted(cumulative, max_full, side="right"))
                keep_mask = np.zeros(vals.size, dtype=bool)
                if keep_count > 0:
                    keep_idx = order[:keep_count]
                    keep_mask[keep_idx] = True
                    threshold = float(vals[keep_idx[-1]])
                else:
                    threshold = float(vals[order[0]])
                rows = iu[0][keep_mask]
                cols = iu[1][keep_mask]
                new_w = np.zeros((n, n), dtype=np.float32)
                new_w[rows, cols] = w[rows, cols]
                w = (np.triu(new_w) + np.triu(new_w, 1).T).astype(np.float32)

        scale = 1.0
        peak = float(np.max(np.abs(w))) if w.size else 0.0
        if max_abs is not None and float(max_abs) > 0 and peak > float(max_abs):
            scale = float(max_abs) / peak
            w = (w * np.float32(scale)).astype(np.float32)
            peak = float(max_abs)
        self.weights = w
        after_nz = int(np.count_nonzero(self.weights))
        after_density = after_nz / float(total) if total else 0.0
        pruned = max(0, before_nz - after_nz)
        return {
            "ok": True,
            "before_density": before_density,
            "after_density": after_density,
            "density_before": before_density,
            "density_after": after_density,
            "before_nonzero": before_nz,
            "after_nonzero": after_nz,
            "pruned": pruned,
            "pruned_weights": pruned,
            "pruned_count": pruned,
            "threshold": float(threshold),
            "weak_threshold": float(weak_cut),
            "scale": float(scale),
            "before_max_abs": before_max,
            "after_max_abs": peak,
            "dim": n,
        }

    # ------------------------------------------------------------------ recall
    def recall(self, seed: str | Iterable[str], topn: int = 8, threshold: float = 0.02) -> list[dict[str, Any]]:
        raw_tokens = tokenize(seed) if isinstance(seed, str) else list(seed)
        seed_tokens = self._clean_tokens(raw_tokens)
        if not seed_tokens:
            return []
        seed_slots: list[int] = []
        for tok in seed_tokens:
            idx = self.slot(tok)
            # Require the exact token: a hash-slot collision with an unknown word must not recall.
            if tok in self.slot_tokens[idx] and idx not in seed_slots:
                seed_slots.append(idx)
        if not seed_slots:
            return []
        scores = self.weights[seed_slots].mean(axis=0)
        if seed_slots:
            scores[seed_slots] = -np.inf
        k = min(max(topn * 4, topn), self.dim)
        cand = np.argpartition(-scores, kth=k - 1)[:k]
        cand = cand[np.argsort(-scores[cand])]
        out: list[dict[str, Any]] = []
        seen_tokens: set[str] = set()
        for idx in cand:
            score = float(scores[int(idx)])
            if score < threshold:
                break
            token = self.canonical_token(int(idx))
            if not token or token in seen_tokens or token in seed_tokens:
                continue
            seen_tokens.add(token)
            out.append({"token": token, "slot": int(idx), "score": round(score, 5)})
            if len(out) >= topn:
                break
        return out

    def walk(self, seed: str | Iterable[str], steps: int = 3, topn: int = 4) -> list[dict[str, Any]]:
        """Multi-hop associative walk, avoiding revisiting tokens."""
        current = list(self._clean_tokens(tokenize(seed) if isinstance(seed, str) else seed))
        visited: set[str] = set(current)
        hops: list[dict[str, Any]] = []
        for step in range(steps):
            neighbours = self.recall(current, topn=topn)
            fresh = [n for n in neighbours if n["token"] not in visited]
            if not fresh:
                break
            for item in fresh:
                item["hop"] = step + 1
                hops.append(item)
            current = [fresh[0]["token"]]
            visited.update(current)
        return hops

    def top_associations(self, limit: int = 10) -> list[dict[str, Any]]:
        if not np.any(self.weights):
            return []
        flat_idx = np.argpartition(-np.abs(self.weights).ravel(), min(limit * 3, self.dim * self.dim - 1))[: limit * 3]
        out: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for pos in flat_idx:
            i, j = divmod(int(pos), self.dim)
            if i >= j:
                continue
            ti, tj = self.canonical_token(i), self.canonical_token(j)
            if not ti or not tj or ti == tj:
                continue
            key = (min(ti, tj), max(ti, tj))
            if key in seen:
                continue
            seen.add(key)
            out.append({"a": ti, "b": tj, "weight": round(float(self.weights[i, j]), 5)})
            if len(out) >= limit:
                break
        out.sort(key=lambda r: -abs(r["weight"]))
        return out

    # ------------------------------------------------------------------ stats / io
    def stats(self) -> dict[str, Any]:
        nonzero = int(np.count_nonzero(self.weights))
        registered = sum(len(c) for c in self.slot_tokens)
        return {
            "dim": self.dim,
            "active_k": self.active,
            "observations": self.observations,
            "tokens_seen": self.tokens_seen,
            "registered_tokens": registered,
            "nonzero_weights": nonzero,
            "density": nonzero / float(self.dim * self.dim),
            "matrix_bytes": int(self.weights.nbytes),
            "mean_abs_nonzero": float(np.abs(self.weights[self.weights != 0]).mean()) if nonzero else 0.0,
        }

    def dumps(self, level: int = 10) -> bytes:
        # Adaptive int8 quantisation: use the full int8 range even when weights are
        # small (single-pass learning), so relative association scores survive reload.
        max_abs = float(np.max(np.abs(self.weights))) if self.weights.size else 0.0
        scale = (max_abs / 127.0) if max_abs > 1e-12 else (1.0 / 127.0)
        q = np.rint(np.clip(self.weights / scale, -127.0, 127.0)).astype(np.int8)
        slots = []
        for counter in self.slot_tokens:
            if counter:
                # Truncate long decimal counts (e.g., 0.25 increments).
                slots.append([[tok, round(float(c), 2)] for tok, c in counter.most_common(6)])
            else:
                slots.append([])
        header = {
            "format": "omega-hebbian",
            "version": 1,
            "dim": self.dim,
            "active": self.active,
            "lr": self.lr,
            "decay": self.decay,
            "seed": self.seed,
            "window": self.window,
            "stride": self.stride,
            "observations": self.observations,
            "tokens_seen": self.tokens_seen,
            "quant_scale": scale,
            "slots": slots,
        }
        hb = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        raw = struct.pack("<I", len(hb)) + hb + q.tobytes()
        return MAGIC + zstd_compress(raw, level=level)

    def loads(self, blob: bytes) -> None:
        if not blob.startswith(MAGIC):
            raise ValueError("not an OMHB snapshot")
        raw = zstd_decompress(blob[len(MAGIC):])
        (hlen,) = struct.unpack("<I", raw[:4])
        header = json.loads(raw[4: 4 + hlen].decode("utf-8"))
        if int(header["dim"]) != self.dim:
            raise ValueError(f"dimension mismatch: snapshot={header['dim']} memory={self.dim}")
        q = np.frombuffer(raw[4 + hlen:], dtype=np.int8)
        if q.size != self.dim * self.dim:
            raise ValueError("corrupt Hebbian weight payload")
        scale = float(header.get("quant_scale", 1.0 / 127.0))
        self.weights = q.reshape(self.dim, self.dim).astype(np.float32) * np.float32(scale)
        self.slot_tokens = [Counter() for _ in range(self.dim)]
        for idx, items in enumerate(header.get("slots", [])):
            if idx >= self.dim:
                break
            self.slot_tokens[idx] = Counter({str(tok): float(c) for tok, c in items})
        self.observations = int(header.get("observations", 0))
        self.tokens_seen = int(header.get("tokens_seen", 0))
        self.active = int(header.get("active", self.active))
        self.lr = float(header.get("lr", self.lr))
        self.decay = float(header.get("decay", self.decay))
        self.window = int(header.get("window", self.window))
        self.stride = int(header.get("stride", self.stride))
        self._since_decay = 0

    def save(self, path: str | Path, level: int = 10) -> int:
        blob = self.dumps(level=level)
        atomic_write_bytes(path, blob)
        return len(blob)

    def load(self, path: str | Path) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        self.loads(path.read_bytes())
        return True
