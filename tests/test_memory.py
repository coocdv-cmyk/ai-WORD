"""Tests for HDC vectors, multilingual text utilities and the causal hypergraph."""

from __future__ import annotations

import numpy as np
import pytest

from omega_core.memory.hdc import HDC
from omega_core.memory.hypergraph import CausalHypergraph
from omega_core.memory.text import (
    content_tokens,
    detect_scripts,
    extract_claims,
    is_causal_relation,
    relation_display,
    split_sentences,
    tokenize,
)

CORPUS = (
    "Heat increases temperature. Temperature increases pressure in a closed gas. "
    "Pressure causes expansion. Expansion enables mechanical work. "
    "Photosynthesis requires sunlight. Sleep improves memory.\n"
    "الحرارة تزيد الضغط. النوم يحسن الذاكرة."
)


def test_hdc_determinism_and_bitwise_algebra():
    h = HDC(dim=256, seed=1)
    twin = HDC(dim=256, seed=1)
    apple = h.vector("apple")
    assert np.array_equal(apple, twin.vector("apple"))
    assert not np.array_equal(apple, h.vector("banana"))
    assert apple.dtype == np.uint64 and apple.shape == (4,)
    assert np.array_equal(apple, h.vector("apple"))  # cache returns copies
    apple[0] ^= np.uint64(1)
    restored = apple.copy()
    restored[0] ^= np.uint64(1)
    assert np.array_equal(restored, h.vector("apple"))  # cache not corrupted

    x, y = h.vector("x"), h.vector("y")
    bound = h.bind(x, y)
    assert np.array_equal(bound, x ^ y)
    assert np.array_equal(h.bind(bound, y), x)  # binding is self-inverse
    assert h.similarity(x, x) == 1.0
    assert abs(h.similarity(x, h.vector("other"))) < 0.3
    perm = h.permute(x, 5)
    assert h.similarity(perm, h.permute(x, 5)) == 1.0
    assert h.similarity(perm, x) < 0.5
    assert np.array_equal(h.permute(x, 0), x)
    assert h.popcount_distance(x, x) == 0
    assert np.array_equal(h.unpack(h.pack(x)), x)
    with pytest.raises(ValueError):
        h.unpack(b"short")


def test_hdc_bundle_majority_and_text_encoding():
    h = HDC(dim=512)
    vectors = [h.vector(f"v{i}") for i in range(7)]
    bundled = h.bundle(vectors)
    # A majority of 7 random vectors retains each input at ~0.31 expected similarity.
    for v in vectors:
        assert h.similarity(bundled, v) > 0.2
    assert all(abs(h.similarity(bundled, v)) < 0.25 for v in [h.vector(f"unrelated{i}") for i in range(7)])
    weighted = h.bundle(vectors, weights=[1, 1, 1, 1, 1, 1, 1])
    assert np.array_equal(bundled, weighted)
    assert np.array_equal(h.bundle(vectors, weights=[0] * 7), h.zeros())
    assert np.array_equal(h.bundle([]), h.zeros())
    with pytest.raises(ValueError):
        h.bundle(vectors, weights=[1, 2])
    with pytest.raises(ValueError):
        h.bundle(vectors, weights=[1, -1, 1, 1, 1, 1, 1])
    with pytest.raises(ValueError):
        HDC(dim=100)

    bag = h.encode_text("heat increases temperature")
    reordered = h.encode_text("temperature heat increases")
    assert h.similarity(bag, reordered) > 0.9  # order-insensitive bag by default
    order_a = h.encode_text("heat increases temperature", order_sensitive=True)
    order_b = h.encode_text("temperature increases heat", order_sensitive=True)
    assert h.similarity(order_a, order_a) == 1.0
    assert h.similarity(order_a, order_b) < 0.95
    assert np.array_equal(h.encode_text(""), h.zeros())


def test_text_utilities_and_claim_extraction():
    assert tokenize("Hello, World! hello") == ["hello", "world", "hello"]
    assert content_tokens("the heat increases temperature") == ["heat", "increases", "temperature"]
    scripts = detect_scripts("Hello مرحبا")
    assert scripts == {"latin": 5, "arabic": 5}
    sentences = split_sentences("Short. This sentence is long enough to count. Another long sentence here.")
    assert len(sentences) == 2
    assert is_causal_relation("increases") and is_causal_relation("depends_on")
    assert not is_causal_relation("contains")
    assert relation_display("depends_on") == "depends on"

    claims = extract_claims(CORPUS)
    by_sentence = {(c["subject"], c["relation"], c["object"]) for c in claims}
    assert ("Heat", "increases", "temperature") in by_sentence
    assert ("Temperature", "increases", "pressure in a closed gas") in by_sentence
    assert ("Photosynthesis", "requires", "sunlight") in by_sentence
    assert ("الحرارة", "increases", "الضغط") in by_sentence
    assert ("النوم", "improves", "الذاكرة") in by_sentence
    # Every claim keeps provenance (the sentence it came from) and a confidence.
    for claim in claims:
        assert claim["sentence"] and 0.0 < claim["confidence"] <= 1.0
    # Imperative conditional Arabic sentence maps to an implication.
    cond = extract_claims("إذا ارتفعت الحرارة فإن الضغط يزيد.")
    assert any(c["relation"] == "implies" for c in cond)


def test_hypergraph_claims_causal_chains_and_search():
    hdc = HDC(dim=1024)
    hg = CausalHypergraph(hdc=hdc)
    doc_id = hg.add_document("Thermo notes", CORPUS, source="test", url="https://example.test/thermo")
    assert doc_id.startswith("d_")

    claims = extract_claims(CORPUS)
    edge_ids = []
    for claim in claims:
        eid = hg.add_claim(
            claim["subject"], claim["relation"], claim["object"],
            confidence=claim["confidence"],
            evidence={"doc_id": doc_id, "title": "Thermo notes", "sentence": claim["sentence"], "source": "test"},
        )
        assert eid is not None
        edge_ids.append(eid)
    assert len(set(edge_ids)) == len(claims)  # distinct claims deduplicate by content

    stats = hg.stats()
    assert stats["documents"] == 1
    assert stats["claims"] == len(claims)
    assert stats["languages"].get("latin", 0) > 50
    assert stats["languages"].get("arabic", 0) > 10

    # Subject == object claims are rejected.
    assert hg.add_claim("heat", "is", "Heat") is None

    found = hg.search_claims("What does heat increase?", limit=5)
    assert found and found[0]["statement"] == "Heat increases temperature"
    assert found[0]["evidence"][0]["doc_id"] == doc_id

    closure = hg.causal_closure("temperature", max_depth=3)
    labels = [step["label"] for step in closure]
    assert "pressure in a closed gas" in labels
    assert "expansion" in labels
    deps = {step["label"]: step["depth"] for step in closure}
    assert deps["expansion"] > deps["pressure in a closed gas"]

    docs = hg.search_documents("pressure expansion work", limit=2)
    assert docs and docs[0]["doc_id"] == doc_id
    assert "pressure" in docs[0]["snippet"].lower()

    lex = hg.search_nodes("temperature", kinds=("concept",))
    assert any(node["label"] == "temperature" for node, _ in lex)
    hdc_hits = hg.search_hdc("heat temperature pressure expansion", limit=5, kinds=("concept",))
    assert any(node["label"] == "temperature" for node, _ in hdc_hits)


def test_hypergraph_evidence_merges_with_noisy_or_confidence():
    hg = CausalHypergraph(hdc=HDC(dim=256))
    eid1 = hg.add_claim("rain", "causes", "wet ground", confidence=0.6, evidence={"doc_id": "d1", "sentence": "Rain causes wet ground."})
    before = hg.edges[eid1]["confidence"]
    eid2 = hg.add_claim("rain", "causes", "wet ground", confidence=0.6, evidence={"doc_id": "d2", "sentence": "Rain causes wet ground."})
    assert eid1 == eid2
    edge = hg.edges[eid1]
    assert edge["confidence"] > before
    assert len(edge["evidence"]) == 2
    # The identical evidence from the same doc is not counted twice.
    hg.add_claim("rain", "causes", "wet ground", confidence=0.6, evidence={"doc_id": "d2", "sentence": "Rain causes wet ground."})
    assert len(hg.edges[eid1]["evidence"]) == 2


def test_hypergraph_serialisation_roundtrip(tmp_path):
    hg = CausalHypergraph(hdc=HDC(dim=512))
    hg.add_document("Notes", CORPUS, source="test")
    for claim in extract_claims(CORPUS):
        hg.add_claim(claim["subject"], claim["relation"], claim["object"], confidence=claim["confidence"],
                     evidence={"sentence": claim["sentence"], "doc_id": "d"})
    blob = hg.dumps(level=3)
    assert blob.startswith(b"OMHG")
    clone = CausalHypergraph(hdc=HDC(dim=512))
    clone.loads(blob)
    assert len(clone.nodes) == len(hg.nodes)
    assert len(clone.edges) == len(hg.edges)
    assert clone.stats()["claims"] == hg.stats()["claims"]
    assert clone.search_claims("heat increase")[0]["statement"] == "Heat increases temperature"
    assert clone.causal_closure("temperature")

    path = tmp_path / "graph.omhg"
    written = hg.save(path)
    assert written == path.stat().st_size and written > 10
    loaded = CausalHypergraph.from_file(path, hdc=HDC(dim=512))
    assert len(loaded.nodes) == len(hg.nodes)
    with pytest.raises(ValueError):
        CausalHypergraph(hdc=HDC(dim=512)).loads(b"NOTMAGIC")
