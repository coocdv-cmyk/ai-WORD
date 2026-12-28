"""Fractal 1-bit language core (pure NumPy, CPU-only, trainable from scratch).

Architecture
------------
byte context (K bytes) -> frozen 32-bit bipolar byte codes -> 256 input bits
  -> FractalBitLinear(in_dim -> H)           [base 64x64, XOR-indexed + sign twist]
  -> L-1 hidden layers reusing ONE shared   [base 64x64 fractal block]
  -> FractalBitLinear(H -> 256 byte logits)

All matrix weights are binary {-1,+1}, stored only as small fractal base tiles.
The effective matrices are reconstructed on the fly.  Forward dot products are
XNOR-popcount relations (implemented as ±1 integer matrix products), and
training uses Adam with straight-through estimators for the binary weights and
hidden activations.

Virtual parameters (default): 512*256 + 512*512 + 256*512 = 524,288 weights,
represented by 3 * 64 * 64 = 12,288 stored sign bits (1,536 bytes; 42.67x
compression) plus biases, scales and the 8,192-bit frozen byte-code table.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

from ..utils import b64d, b64e, utc_now, zstd_compress, zstd_decompress, atomic_write_bytes

MAGIC = b"OMGB1"


@dataclass
class BitNetConfig:
    context: int = 8
    embed_bits: int = 32
    hidden: int = 512
    base: int = 64
    layers: int = 2
    vocab: int = 256
    seed: int = 1337

    def validate(self) -> None:
        if self.layers < 2:
            raise ValueError("layers must be >= 2")
        if self.base <= 0 or (self.base & (self.base - 1)) != 0:
            raise ValueError("base must be a power of two")
        in_dim = self.context * self.embed_bits
        if in_dim % self.base or self.hidden % self.base or self.vocab % self.base:
            raise ValueError("input dim, hidden dim and vocab must be multiples of base")
        if self.vocab != 256:
            raise ValueError("byte-level model requires vocab=256")


def _popcount_rows(values: np.ndarray) -> np.ndarray:
    """Row-wise popcount for a 2-D uint32 array (used for sign-twist matrices)."""
    out = np.zeros(values.shape[0], dtype=np.uint32)
    for bit in range(32):
        out += (values >> np.uint32(bit)) & np.uint32(1)
    return out


def fractal_maps(out_dim: int, in_dim: int, base: int) -> dict[str, np.ndarray]:
    """Build XOR-folded indices plus a Hadamard sign twist for a fractal tile.

    Effective weight at (i, j) = base[bi(i), bj(j)] * flip(i, j), where
      bi(i) = (i mod B) XOR ((i // B) mod B)
      bj(j) = (j mod B) XOR ((j // B) mod B)
      flip(i, j) = (-1) ** popcount((i // B) & (j // B)).
    The construction is deterministic, self-similar across scales and exposes
    more distinct effective rows/columns than a plain tiling would.
    """
    rb = (np.arange(out_dim) // base).astype(np.int32)
    cb = (np.arange(in_dim) // base).astype(np.int32)
    bi = ((np.arange(out_dim) % base) ^ (rb % base)).astype(np.int32)
    bj = ((np.arange(in_dim) % base) ^ (cb % base)).astype(np.int32)
    block_parity = np.zeros((out_dim, in_dim), dtype=np.uint8)
    for bit in range(16):
        a = ((rb >> bit) & 1).astype(np.uint8)[:, None]
        b = ((cb >> bit) & 1).astype(np.uint8)[None, :]
        block_parity ^= (a & b)
    flip = np.where(block_parity == 0, 1.0, -1.0).astype(np.float32)
    eff_idx = (bi[:, None] * base + bj[None, :]).astype(np.int32)
    return {"bi": bi, "bj": bj, "flip": flip, "eff_idx": eff_idx}


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


class FractalBitNet:
    def __init__(self, config: BitNetConfig | dict[str, Any] | None = None):
        if isinstance(config, dict):
            config = BitNetConfig(**config)
        self.config = config or BitNetConfig()
        self.config.validate()
        c = self.config
        self.in_dim = c.context * c.embed_bits
        self.rng = np.random.default_rng(c.seed)
        b = c.base

        # Frozen bipolar byte codes (8,192 bits = 1 KB): each byte gets a
        # deterministic, well-separated 32-bit code.
        emb = self.rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(c.vocab, c.embed_bits))
        self.byte_embed = np.ascontiguousarray(emb, dtype=np.float32)

        # Only the fractal base tiles are learnable / stored.
        init_std = 0.9
        self.w_in = self.rng.normal(0.0, init_std, size=(b, b)).astype(np.float32)
        self.w_hid = self.rng.normal(0.0, init_std, size=(b, b)).astype(np.float32)
        self.w_out = self.rng.normal(0.0, init_std, size=(b, b)).astype(np.float32)
        self.b_in = np.zeros(c.hidden, dtype=np.float32)
        self.b_hid = np.zeros((max(1, c.layers - 1), c.hidden), dtype=np.float32)
        self.b_out = np.zeros(c.vocab, dtype=np.float32)
        self.out_gain = np.ones(1, dtype=np.float32)

        self.inv_in = np.float32(1.0 / math.sqrt(self.in_dim))
        self.inv_hidden = np.float32(1.0 / math.sqrt(c.hidden))

        self._maps = {
            "in": fractal_maps(c.hidden, self.in_dim, b),
            "hid": fractal_maps(c.hidden, c.hidden, b),
            "out": fractal_maps(c.vocab, c.hidden, b),
        }
        self._params = ["w_in", "w_hid", "w_out", "b_in", "b_hid", "b_out", "out_gain"]
        self._adam: dict[str, dict[str, np.ndarray]] = {}
        self._reset_adam()
        self.training_meta: dict[str, Any] = {}

    # ------------------------------------------------------------------ topology
    @property
    def stored_sign_bits(self) -> int:
        return 3 * self.config.base * self.config.base

    @property
    def virtual_params(self) -> int:
        c = self.config
        return int(c.hidden * self.in_dim + (c.layers - 1) * c.hidden * c.hidden + c.vocab * c.hidden)

    @property
    def stored_bits_total(self) -> int:
        c = self.config
        return int(self.stored_sign_bits + c.vocab * c.embed_bits + c.hidden + (c.layers - 1) * c.hidden + c.vocab)

    def _reset_adam(self) -> None:
        self._adam = {}
        for name in self._params:
            p = getattr(self, name)
            self._adam[name] = {
                "m": np.zeros_like(p),
                "v": np.zeros_like(p),
                "t": 0,
            }

    # ------------------------------------------------------------------ fractal ops
    def _effective(self, latent: np.ndarray, maps: dict[str, np.ndarray]) -> np.ndarray:
        expanded = latent[maps["bi"][:, None], maps["bj"][None, :]] * maps["flip"]
        return np.where(expanded >= 0.0, 1.0, -1.0).astype(np.float32)

    @staticmethod
    def _scatter_grad(grad_eff: np.ndarray, maps: dict[str, np.ndarray], base: int) -> np.ndarray:
        weighted = (grad_eff * maps["flip"]).ravel()
        flat = np.bincount(maps["eff_idx"].ravel(), weights=weighted, minlength=base * base)
        return flat.reshape(base, base).astype(np.float32)

    # ------------------------------------------------------------------ forward/backward
    def forward(self, inputs: np.ndarray, training: bool = False, cache: dict[str, Any] | None = None) -> np.ndarray:
        c = self.config
        x_ids = np.asarray(inputs, dtype=np.int64)
        if x_ids.ndim == 1:
            x_ids = x_ids[None, :]
        if x_ids.shape[1] != c.context:
            raise ValueError(f"expected context length {c.context}, got {x_ids.shape[1]}")
        batch = x_ids.shape[0]
        x = self.byte_embed[x_ids].reshape(batch, self.in_dim).astype(np.float32)

        maps_in, maps_hid, maps_out = self._maps["in"], self._maps["hid"], self._maps["out"]
        W_in = self._effective(self.w_in, maps_in)
        a_in = (x @ W_in.T) * self.inv_in + self.b_in
        h = np.where(a_in >= 0.0, 1.0, -1.0).astype(np.float32)
        mask_in = (np.abs(a_in) <= 1.0).astype(np.float32)

        W_hid = self._effective(self.w_hid, maps_hid)
        hidden_cache: list[tuple[np.ndarray, np.ndarray]] = []
        for layer in range(c.layers - 1):
            prev = h
            a = (h @ W_hid.T) * self.inv_hidden + self.b_hid[layer]
            mask = (np.abs(a) <= 1.0).astype(np.float32)
            h = np.where(a >= 0.0, 1.0, -1.0).astype(np.float32)
            hidden_cache.append((prev, mask))

        W_out = self._effective(self.w_out, maps_out)
        pre_out = (h @ W_out.T) * self.inv_hidden
        logits = pre_out * self.out_gain[0] + self.b_out

        if cache is not None:
            cache.clear()
            cache.update({
                "x": x,
                "mask_in": mask_in,
                "h": h,
                "pre_out": pre_out,
                "hidden_cache": hidden_cache,
                "W_in": W_in,
                "W_hid": W_hid,
                "W_out": W_out,
            })
        return logits.astype(np.float32, copy=False)

    def loss_and_grads(self, inputs: np.ndarray, targets: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        c = self.config
        inputs = np.asarray(inputs, dtype=np.int64)
        targets = np.asarray(targets, dtype=np.int64).ravel()
        batch = inputs.shape[0]
        cache: dict[str, Any] = {}
        logits = self.forward(inputs, training=True, cache=cache)
        probs = _softmax(logits, axis=1)
        eps = 1e-9
        loss = float(-np.mean(np.log(probs[np.arange(batch), targets] + eps)))

        dlogits = probs
        dlogits[np.arange(batch), targets] -= 1.0
        dlogits /= float(batch)

        d_gain = np.array([float(np.sum(dlogits * cache["pre_out"]))], dtype=np.float32)
        d_pre_out = dlogits * self.out_gain[0]
        d_b_out = np.sum(dlogits, axis=0).astype(np.float32)
        dW_out_eff = (d_pre_out.T @ cache["h"]) * self.inv_hidden

        dh = (d_pre_out @ cache["W_out"]) * self.inv_hidden
        dW_hid_eff_total = np.zeros((c.hidden, c.hidden), dtype=np.float32)
        d_b_hid = np.zeros_like(self.b_hid)
        for layer in reversed(range(c.layers - 1)):
            prev, mask = cache["hidden_cache"][layer]
            dpre = dh * mask
            d_b_hid[layer] = np.sum(dpre, axis=0).astype(np.float32)
            dW_hid_eff_total += (dpre.T @ prev) * self.inv_hidden
            dh = (dpre @ cache["W_hid"]) * self.inv_hidden

        dpre_in = dh * cache["mask_in"]
        d_b_in = np.sum(dpre_in, axis=0).astype(np.float32)
        dW_in_eff = (dpre_in.T @ cache["x"]) * self.inv_in

        grads = {
            "w_in": self._scatter_grad(dW_in_eff, self._maps["in"], c.base),
            "w_hid": self._scatter_grad(dW_hid_eff_total, self._maps["hid"], c.base),
            "w_out": self._scatter_grad(dW_out_eff, self._maps["out"], c.base),
            "b_in": d_b_in,
            "b_hid": d_b_hid,
            "b_out": d_b_out,
            "out_gain": d_gain,
        }
        return loss, grads

    def _adam_step(self, grads: dict[str, np.ndarray], lr: float, beta1: float = 0.9,
                   beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.0,
                   clip_norm: float = 4.0) -> None:
        # Global gradient-norm clipping for stable STE training.
        total_sq = float(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values()))
        clip = 1.0
        if clip_norm > 0 and total_sq > clip_norm * clip_norm:
            clip = clip_norm / math.sqrt(total_sq + 1e-12)
        for name in self._params:
            p = getattr(self, name)
            g = grads[name] * np.float32(clip)
            state = self._adam[name]
            state["t"] += 1
            t = state["t"]
            m, v = state["m"], state["v"]
            m *= beta1
            m += (1.0 - beta1) * g
            v *= beta2
            v += (1.0 - beta2) * (g * g)
            m_hat = m / (1.0 - beta1 ** t)
            v_hat = v / (1.0 - beta2 ** t)
            if weight_decay > 0 and name.startswith("w_"):
                p *= (1.0 - lr * weight_decay)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def train_step(self, inputs: np.ndarray, targets: np.ndarray, lr: float = 3e-3,
                   weight_decay: float = 1e-4) -> float:
        loss, grads = self.loss_and_grads(inputs, targets)
        self._adam_step(grads, lr=lr, weight_decay=weight_decay)
        return loss

    # ------------------------------------------------------------------ training API
    def _batch_from(self, arr: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        offsets = np.arange(self.config.context, dtype=np.int64)
        ctx = self.config.context
        # arr is the full byte array; indices are start positions valid in arr.
        inputs = arr[indices[:, None] + offsets[None, :]].astype(np.int64)
        targets = arr[indices + ctx].astype(np.int64)
        return inputs, targets

    def evaluate(self, data: bytes | np.ndarray, max_samples: int = 512, seed: int = 0) -> dict[str, float]:
        arr = np.frombuffer(data, dtype=np.uint8) if isinstance(data, (bytes, bytearray)) else np.asarray(data, dtype=np.uint8)
        ctx = self.config.context
        n = len(arr) - ctx
        if n <= 0:
            raise ValueError("evaluation data shorter than context")
        rng = np.random.default_rng(seed)
        m = min(max_samples, n)
        if m == n:
            start = np.arange(n, dtype=np.int64)
        else:
            start = rng.choice(n, size=m, replace=False).astype(np.int64)
        inputs, targets = self._batch_from(arr, start)
        logits = self.forward(inputs, training=False)
        probs = _softmax(logits, axis=1)
        nll = -np.log(probs[np.arange(m), targets] + 1e-9)
        loss = float(np.mean(nll))
        acc = float(np.mean(np.argmax(logits, axis=1) == targets))
        return {"loss": loss, "bpb": loss / math.log(2.0), "accuracy": acc, "samples": int(m)}

    def fit(self, data: bytes, steps: int = 400, batch_size: int = 64, lr: float = 3e-3,
            eval_every: int = 50, val_samples: int = 512, seed: int = 123,
            weight_decay: float = 1e-4, progress: Callable[[dict[str, Any]], None] | None = None,
            val_fraction: float = 0.1) -> dict[str, Any]:
        """Train on a raw byte stream. Returns a JSON-serialisable report."""
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("data must be bytes")
        data = bytes(data)
        ctx = self.config.context
        if len(data) < ctx + 16:
            raise ValueError("training data too short for the configured context")
        arr = np.frombuffer(data, dtype=np.uint8)
        n_windows = len(arr) - ctx
        n_val = max(8, int(n_windows * val_fraction)) if n_windows >= 64 else max(1, n_windows // 5)
        n_train = n_windows - n_val
        if n_train < 4:
            raise ValueError("not enough windows for train/validation split")
        train_rng = np.random.default_rng(seed)
        eval_rng = np.random.default_rng(seed + 1)
        val_count = min(val_samples, n_val)
        val_idx = (n_train + eval_rng.choice(n_val, size=val_count, replace=False)).astype(np.int64) if val_count < n_val \
            else np.arange(n_train, n_windows, dtype=np.int64)

        def val_metrics() -> dict[str, float]:
            vin, vtar = self._batch_from(arr, val_idx)
            logits = self.forward(vin, training=False)
            probs = _softmax(logits, axis=1)
            nll = -np.log(probs[np.arange(len(val_idx)), vtar] + 1e-9)
            loss = float(np.mean(nll))
            acc = float(np.mean(np.argmax(logits, axis=1) == vtar))
            return {"val_loss": loss, "val_bpb": loss / math.log(2.0), "val_accuracy": acc}

        baseline = val_metrics()
        best = {"val_loss": baseline["val_loss"], "step": 0, "params": self._snapshot_params()}
        history: list[dict[str, Any]] = [{
            "step": 0, "train_loss": None, **{k: round(v, 5) for k, v in baseline.items()},
        }]
        t0 = time.perf_counter()
        running = 0.0
        running_n = 0
        bs = max(2, int(batch_size))
        for step in range(1, int(steps) + 1):
            # Cosine decay to 10% of the initial learning rate.
            frac = (step - 1) / max(1, int(steps) - 1)
            cur_lr = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            if n_train >= bs:
                idx = train_rng.integers(0, n_train, size=bs, dtype=np.int64)
            else:
                idx = train_rng.integers(0, n_train, size=bs, dtype=np.int64)
            xb, yb = self._batch_from(arr, idx)
            loss = self.train_step(xb, yb, lr=cur_lr, weight_decay=weight_decay)
            running += loss
            running_n += 1
            if step % max(1, int(eval_every)) == 0 or step == int(steps):
                vm = val_metrics()
                entry = {
                    "step": step,
                    "lr": round(cur_lr, 6),
                    "train_loss": round(running / max(1, running_n), 5),
                    **{k: round(v, 5) for k, v in vm.items()},
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                }
                history.append(entry)
                if progress:
                    progress(entry)
                if vm["val_loss"] < best["val_loss"]:
                    best = {"val_loss": vm["val_loss"], "step": step, "params": self._snapshot_params()}
                running = 0.0
                running_n = 0
        # Restore the best validation checkpoint.
        self._restore_params(best["params"])
        final_val = val_metrics()
        self.training_meta = {
            "trained_at": utc_now(),
            "steps": int(steps),
            "batch_size": bs,
            "base_lr": float(lr),
            "context": ctx,
            "data_bytes": len(data),
            "data_sha256": hashlib.sha256(data).hexdigest(),
            "best_step": int(best["step"]),
            "baseline_val_loss": round(baseline["val_loss"], 5),
            "final_val_loss": round(final_val["val_loss"], 5),
            "final_val_bpb": round(final_val["val_bpb"], 5),
            "final_val_accuracy": round(final_val["val_accuracy"], 5),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        return {"history": history, "baseline": baseline, "final": final_val, "best_step": int(best["step"]),
                "training_meta": self.training_meta}

    def _snapshot_params(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name).copy() for name in self._params}

    def _restore_params(self, snap: dict[str, np.ndarray]) -> None:
        for name in self._params:
            setattr(self, name, snap[name].copy())

    # ------------------------------------------------------------------ generation
    def generate(self, prompt: str | bytes = "", max_new_tokens: int = 120, temperature: float = 0.8,
                 top_k: int = 0, seed: int | None = None, repetition_penalty: float = 1.05) -> str:
        if max_new_tokens < 1:
            return prompt if isinstance(prompt, str) else prompt.decode("utf-8", "replace")
        c = self.config
        raw_prompt = prompt.encode("utf-8") if isinstance(prompt, str) else bytes(prompt)
        context = np.zeros(c.context, dtype=np.int64)
        if raw_prompt:
            tail = np.frombuffer(raw_prompt[-c.context:], dtype=np.uint8).astype(np.int64)
            context[-len(tail):] = tail
        rng = np.random.default_rng(c.seed if seed is None else seed)
        out = bytearray()
        for _ in range(int(max_new_tokens)):
            logits = self.forward(context[None, :], training=False)[0].astype(np.float64)
            if repetition_penalty and repetition_penalty != 1.0:
                recent = set(int(b) for b in list(out[-24:]) + list(raw_prompt[-24:]))
                for b in recent:
                    logits[b] = logits[b] / repetition_penalty if logits[b] > 0 else logits[b] * repetition_penalty
            temp = max(1e-4, float(temperature))
            logits = logits / temp
            if top_k and 0 < int(top_k) < c.vocab:
                kth = np.partition(logits, -int(top_k))[-int(top_k)]
                logits = np.where(logits < kth, -np.inf, logits)
            probs = _softmax(logits)
            nxt = int(rng.choice(c.vocab, p=probs))
            out.append(nxt)
            context = np.concatenate([context[1:], np.array([nxt], dtype=np.int64)])
        return out.decode("utf-8", "replace")

    # ------------------------------------------------------------------ persistence
    def dumps(self, level: int = 12, include_meta: bool = True) -> bytes:
        c = self.config
        def pack_bits_bool(bits: np.ndarray) -> str:
            return b64e(np.packbits(np.asarray(bits, dtype=bool).ravel(), bitorder="little").tobytes())
        payload: dict[str, Any] = {
            "format": "omega-fractal-bitnet",
            "version": 1,
            "config": asdict(c),
            "created": utc_now(),
            "weights": {
                "w_in": pack_bits_bool(self.w_in >= 0.0),
                "w_hid": pack_bits_bool(self.w_hid >= 0.0),
                "w_out": pack_bits_bool(self.w_out >= 0.0),
                "byte_embed": pack_bits_bool(self.byte_embed >= 0.0),
            },
            "floats": {
                "b_in": b64e(self.b_in.astype("<f4").tobytes()),
                "b_hid": b64e(self.b_hid.astype("<f4").tobytes()),
                "b_out": b64e(self.b_out.astype("<f4").tobytes()),
                "out_gain": b64e(self.out_gain.astype("<f4").tobytes()),
            },
        }
        if include_meta:
            payload["training_meta"] = self.training_meta
        return MAGIC + zstd_compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"), level=level)

    @classmethod
    def loads(cls, blob: bytes) -> "FractalBitNet":
        if not blob.startswith(MAGIC):
            raise ValueError("not an OMGB fractal-bitnet checkpoint")
        payload = json.loads(zstd_decompress(blob[len(MAGIC):]).decode("utf-8"))
        model = cls(BitNetConfig(**payload["config"]))
        w = payload["weights"]
        fl = payload["floats"]
        base = model.config.base

        def unpack_signs(text: str, shape: tuple[int, ...]) -> np.ndarray:
            raw = np.frombuffer(b64d(text), dtype=np.uint8)
            bits = np.unpackbits(raw, bitorder="little")[: int(np.prod(shape))].astype(bool)
            return np.where(bits.reshape(shape), 1.0, -1.0).astype(np.float32)

        model.w_in = unpack_signs(w["w_in"], (base, base))
        model.w_hid = unpack_signs(w["w_hid"], (base, base))
        model.w_out = unpack_signs(w["w_out"], (base, base))
        model.byte_embed = unpack_signs(w["byte_embed"], (model.config.vocab, model.config.embed_bits))
        model.b_in = np.frombuffer(b64d(fl["b_in"]), dtype="<f4").astype(np.float32).copy()
        model.b_hid = np.frombuffer(b64d(fl["b_hid"]), dtype="<f4").astype(np.float32).copy().reshape(
            max(1, model.config.layers - 1), model.config.hidden)
        model.b_out = np.frombuffer(b64d(fl["b_out"]), dtype="<f4").astype(np.float32).copy()
        model.out_gain = np.frombuffer(b64d(fl["out_gain"]), dtype="<f4").astype(np.float32).copy()
        model._reset_adam()
        model.training_meta = payload.get("training_meta", {}) or {}
        return model

    def save(self, path: Any, level: int = 12) -> int:
        blob = self.dumps(level=level)
        atomic_write_bytes(path, blob)
        return len(blob)

    @classmethod
    def load(cls, path: Any) -> "FractalBitNet":
        from pathlib import Path
        return cls.loads(Path(path).read_bytes())

    def stats(self) -> dict[str, Any]:
        c = self.config
        return {
            "architecture": "fractal_bitnet_byte_lm",
            "context": c.context,
            "embed_bits": c.embed_bits,
            "in_dim": self.in_dim,
            "hidden": c.hidden,
            "base": c.base,
            "layers": c.layers,
            "vocab": c.vocab,
            "stored_sign_bits": self.stored_sign_bits,
            "stored_sign_bytes": self.stored_sign_bits // 8,
            "virtual_binary_weights": self.virtual_params,
            "fractal_compression_ratio": round(self.virtual_params / self.stored_sign_bits, 2),
            "checkpoint_bytes": len(self.dumps(level=12)),
            "training_meta": self.training_meta,
        }
