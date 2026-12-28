"""Tests for the sparse online Hebbian associative memory."""

from __future__ import annotations

import numpy as np
import pytest

from omega_core.learning.hebbian import HebbianMemory


def test_observe_recall_and_statistics():
    hb = HebbianMemory(dim=256, active=8, lr=0.5, window=16, stride=16)
    text = "heat temperature pressure expansion energy work " * 3
    updates = hb.observe(text)
    assert updates >= 1
    assert hb.observations == updates
    assert hb.tokens_seen == 18
    stats = hb.stats()
    assert stats["dim"] == 256 and stats["active_k"] == 8
    assert stats["nonzero_weights"] > 0
    assert 0.0 < stats["density"] < 1.0
    assert stats["registered_tokens"] >= 6
    # Weights remain bounded.
    assert float(np.max(np.abs(hb.weights))) <= 1.0

    recalled = hb.recall("heat", topn=5, threshold=0.005)
    tokens = [item["token"] for item in recalled]
    assert "temperature" in tokens
    assert "heat" not in tokens  # the seed is excluded from its own associations
    assert all(item["score"] > 0 for item in recalled)
    assert hb.recall("zzzz-unknown-token") == []
    assert hb.recall("") == []

    top = hb.top_associations(limit=5)
    assert top and all(item["a"] != item["b"] for item in top)
    walk = hb.walk("heat", steps=2, topn=3)
    assert walk and all(item["hop"] in (1, 2) for item in walk)


def test_observe_edge_cases_and_register_only():
    hb = HebbianMemory(dim=128, active=4, lr=0.5, window=8, stride=8)
    assert hb.observe("") == 0
    assert hb.observe(["the", "and", "of"]) == 0  # stopwords only
    assert hb.observe(["the", "and"]) == 0
    assert hb.observe(["alpha", "beta"], register_only=True) == 0
    assert hb.observations == 0
    assert hb.stats()["registered_tokens"] == 2
    # Two-token document forms a single update; associations are symmetric.
    assert hb.observe(["alpha", "beta"]) == 1
    a, b = hb.slot("alpha"), hb.slot("beta")
    assert hb.weights[a, b] == pytest.approx(hb.weights[b, a])
    assert hb.weights[a, b] > 0
    with pytest.raises(ValueError):
        HebbianMemory(dim=32)


def test_decay_triggers_periodically():
    hb = HebbianMemory(dim=128, active=4, lr=0.2, window=8, stride=8, decay=0.1)
    for _ in range(64):
        hb.observe(["alpha", "beta", "gamma"])
    # After decay the diagonal blocks shrink; weights stay bounded and positive.
    assert hb._since_decay == 0
    assert 0 < float(hb.weights.max()) <= 1.0


def test_hebbian_roundtrip_int8_quantisation_and_dimension_check(tmp_path):
    hb = HebbianMemory(dim=128, active=6, lr=0.5, window=12, stride=12)
    hb.observe("neural networks contain layers of weights and biases " * 2)
    blob = hb.dumps(level=3)
    assert blob.startswith(b"OMHB")
    clone = HebbianMemory(dim=128, active=6)
    clone.loads(blob)
    assert clone.observations == hb.observations
    assert clone.tokens_seen == hb.tokens_seen
    delta = float(np.max(np.abs(clone.weights - hb.weights)))
    assert delta <= 0.01
    assert clone.recall("neural", topn=5, threshold=0.005)

    path = tmp_path / "hebbian.omhb"
    written = hb.save(path)
    assert written == path.stat().st_size
    on_disk = HebbianMemory(dim=128, active=6)
    assert on_disk.load(path) is True
    assert on_disk.observations == hb.observations
    assert on_disk.load(tmp_path / "missing.omhb") is False

    with pytest.raises(ValueError):
        HebbianMemory(dim=256).loads(blob)
    with pytest.raises(ValueError):
        HebbianMemory(dim=128).loads(b"BADMAGIC")
