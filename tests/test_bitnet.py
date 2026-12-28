"""Tests for the fractal 1-bit byte language model (pure NumPy, CPU-only)."""

from __future__ import annotations

import numpy as np
import pytest

from omega_core.neural.fractal_bitnet import BitNetConfig, FractalBitNet, fractal_maps

TINY = dict(context=4, embed_bits=8, hidden=64, base=16, layers=2, vocab=256, seed=7)
TRAIN_TEXT = b"to be or not to be, that is the question. " * 24


def test_default_topology_counts_and_storage():
    model = FractalBitNet()
    stats = model.stats()
    assert stats["in_dim"] == 256
    assert stats["virtual_binary_weights"] == 512 * 256 + 512 * 512 + 256 * 512 == 524_288
    assert stats["stored_sign_bits"] == 3 * 64 * 64 == 12_288
    assert stats["stored_sign_bytes"] == 1_536
    assert stats["fractal_compression_ratio"] == round(524_288 / 12_288, 2) == 42.67
    assert model.stored_bits_total == 12_288 + 256 * 32 + 512 + 512 + 256
    assert stats["checkpoint_bytes"] < 20_000
    assert stats["architecture"] == "fractal_bitnet_byte_lm"
    assert model.training_meta == {}


def test_config_validation():
    for kwargs in (
        dict(layers=1),
        dict(base=48),
        dict(base=0),
        dict(hidden=100),
        dict(vocab=128),
    ):
        cfg = BitNetConfig(**{**TINY, **kwargs})
        with pytest.raises(ValueError):
            FractalBitNet(cfg)
    model = FractalBitNet(dict(TINY))
    assert model.stored_sign_bits == 3 * 16 * 16
    assert model.virtual_params == 64 * 32 + 64 * 64 + 256 * 64
    assert model.stats()["context"] == 4


def test_fractal_maps_shapes_and_effective_weights_are_binary():
    maps = fractal_maps(64, 32, 16)
    assert maps["eff_idx"].shape == (64, 32)
    assert int(maps["eff_idx"].min()) >= 0 and int(maps["eff_idx"].max()) < 16 * 16
    assert set(np.unique(maps["flip"]).tolist()) == {-1.0, 1.0}
    model = FractalBitNet(dict(TINY))
    for latent, name in ((model.w_in, "in"), (model.w_hid, "hid"), (model.w_out, "out")):
        eff = model._effective(latent, model._maps[name])
        assert eff.dtype == np.float32
        assert set(np.unique(eff).tolist()) == {-1.0, 1.0}
        assert eff.shape == model._maps[name]["eff_idx"].shape


def test_forward_is_deterministic_and_shape_checked():
    model = FractalBitNet(dict(TINY))
    rng = np.random.default_rng(1)
    x = rng.integers(0, 256, size=(5, 4), dtype=np.int64)
    logits_a = model.forward(x, training=False)
    logits_b = model.forward(x, training=True)
    assert logits_a.shape == (5, 256)
    assert logits_a.dtype == np.float32
    assert np.all(np.isfinite(logits_a))
    assert np.array_equal(logits_a, logits_b)
    # 1-D input is promoted to a single-window batch.
    single = model.forward(x[0], training=False)
    assert single.shape == (1, 256) and np.array_equal(single[0], logits_a[0])
    with pytest.raises(ValueError):
        model.forward(np.zeros((2, 3), dtype=np.int64), training=False)


def test_loss_and_gradients_have_expected_shapes():
    model = FractalBitNet(dict(TINY))
    rng = np.random.default_rng(2)
    x = rng.integers(0, 256, size=(8, 4), dtype=np.int64)
    y = rng.integers(0, 256, size=(8,), dtype=np.int64)
    loss, grads = model.loss_and_grads(x, y)
    assert np.isfinite(loss) and loss > 0
    for name in model._params:
        assert name in grads
        assert grads[name].shape == getattr(model, name).shape
        assert np.all(np.isfinite(grads[name]))
    assert grads["w_in"].shape == (16, 16)
    assert grads["b_hid"].shape == (1, 64)
    before = model.w_out.copy()
    step_loss = model.train_step(x, y, lr=1e-2)
    assert np.isfinite(step_loss) and step_loss > 0
    assert not np.array_equal(before, model.w_out)


def test_fit_learns_generates_deterministically_and_roundtrips(tmp_path):
    model = FractalBitNet(dict(TINY))
    seen: list[dict] = []
    report = model.fit(TRAIN_TEXT, steps=40, batch_size=16, lr=5e-3, eval_every=10, seed=3,
                       progress=seen.append)
    assert len(seen) == 4 and seen[-1]["step"] == 40
    assert report["final"]["val_loss"] < report["baseline"]["val_loss"]
    assert report["final"]["val_accuracy"] >= report["baseline"]["val_accuracy"]
    assert report["best_step"] in (10, 20, 30, 40)
    assert report["history"][0]["step"] == 0
    meta = model.training_meta
    assert meta["steps"] == 40 and meta["data_bytes"] == len(TRAIN_TEXT)
    assert meta["final_val_loss"] == round(report["final"]["val_loss"], 5)
    assert meta["data_sha256"] and meta["elapsed_s"] >= 0

    gen_a = model.generate("to be ", max_new_tokens=12, temperature=0.7, top_k=5, seed=11)
    gen_b = model.generate("to be ", max_new_tokens=12, temperature=0.7, top_k=5, seed=11)
    assert gen_a == gen_b
    assert model.generate("prompt", max_new_tokens=0) == "prompt"
    gen_greedy = model.generate("to be ", max_new_tokens=8, temperature=1e-4, top_k=1, seed=1)
    assert len(gen_greedy) <= 8

    x = np.array([[116, 111, 32, 98], [101, 32, 111, 114]], dtype=np.int64)
    blob = model.dumps(level=3)
    assert blob.startswith(b"OMGB1")
    clone = FractalBitNet.loads(blob)
    assert clone.training_meta == meta
    assert np.array_equal(clone.forward(x, training=False), model.forward(x, training=False))
    assert clone.generate("to be ", max_new_tokens=12, temperature=0.7, top_k=5, seed=11) == gen_a

    path = tmp_path / "bitnet.omgb"
    written = model.save(path)
    assert written == path.stat().st_size
    loaded = FractalBitNet.load(path)
    assert np.array_equal(loaded.forward(x, training=False), model.forward(x, training=False))
    with pytest.raises(ValueError):
        FractalBitNet.loads(b"NOTMAGIC")


def test_fit_rejects_bad_corpus():
    model = FractalBitNet(dict(TINY))
    with pytest.raises(ValueError):
        model.fit(b"tiny", steps=5)
    with pytest.raises(TypeError):
        model.fit("not bytes", steps=5)  # type: ignore[arg-type]
    assert model.evaluate(TRAIN_TEXT, max_samples=16)["samples"] == 16
