"""Compressed causal hypergraph with hyperdimensional similarity and provenance.

Nodes are typed entities (concept, document, skill, ...).  Hyperedges can have
multiple sources/targets; causal claims are stored as hyperedges
``subject -> relation -> object`` with evidence sentences and confidence.
Persistence uses a single Zstandard-compressed frame.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..utils import utc_now, zstd_compress, zstd_decompress
from .hdc import HDC
from .text import (
    STOPWORDS,
    content_tokens,
    detect_scripts,
    is_causal_relation,
    normalize_space,
    relation_display,
    tokenize,
)

MAGIC = b"OMHG1"
_NON_WORD_RE = re.compile(r"[^\w\u0600-\u06FF]+", re.UNICODE)
_INVALID_LABELS = {"none", "null", "undefined", "nil", "nan"}


def _valid_triple_part(value: Any, min_chars: int = 3) -> bool:
    """True when a claim subject/relation/object is meaningful and displayable."""
    if value is None:
        return False
    text = normalize_space(str(value)).strip()
    if not text or text.lower() in _INVALID_LABELS:
        return False
    if len(text) < min_chars:
        return False
    return any(ch.isalnum() for ch in text)


def _stem(token: str) -> str:
    """Very light, language-tolerant stem for lexical matching."""
    t = token.lower()
    if len(t) < 4:
        return t
    for suffix in ("ing", "edly", "ingly", "ions", "ation", "ments", "ness", "ies", "es", "s"):
        if len(t) > len(suffix) + 2 and t.endswith(suffix):
            if suffix == "ies":
                return t[: -3] + "y"
            if suffix in ("es", "s") and t.endswith(("ses", "xes", "zes", "ches", "shes")):
                return t[:-2]
            return t[: -len(suffix)]
    return t


def _stems(text: str) -> set[str]:
    return {_stem(t) for t in tokenize(text) if t not in STOPWORDS and (len(t) > 1 or t.isdigit())}


class CausalHypergraph:
    def __init__(self, hdc: HDC | None = None, max_text_chars: int = 120_000):
        self.hdc = hdc or HDC()
        self.max_text_chars = int(max_text_chars)
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: dict[str, dict[str, Any]] = {}
        self._label_index: dict[tuple[str, str], str] = {}
        self._edge_index: dict[tuple[tuple[str, ...], str, tuple[str, ...]], str] = {}
        self._node_hdc: dict[str, np.ndarray] = {}
        self._matrix_nodes: list[str] = []
        self._matrix: np.ndarray | None = None
        self._matrix_dirty = True

    # ------------------------------------------------------------------ nodes
    @staticmethod
    def _norm_label(label: Any) -> str:
        if label is None:
            return ""
        label = normalize_space(str(label))
        label = label.strip(" \t\r\n.,;:!?؟۔\"'«»“”()[]{}")
        return label

    @staticmethod
    def _valid_node_label(node: dict[str, Any]) -> bool:
        label = CausalHypergraph._norm_label(node.get("label"))
        if not label:
            return False
        # Document titles such as "Null" or "C" are part of the stored corpus
        # and must never be dropped (they count toward the document total).
        if node.get("kind") == "document":
            return True
        return _valid_triple_part(label)

    def _claim_parts(self, edge: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str, str, str] | None:
        """Return validated (source_node, target_node, subject, relation, object)."""
        sources = edge.get("sources") or []
        targets = edge.get("targets") or []
        if not sources or not targets:
            return None
        s_node = self.nodes.get(sources[0])
        t_node = self.nodes.get(targets[0])
        if not s_node or not t_node:
            return None
        if s_node.get("kind") != "concept" or t_node.get("kind") != "concept":
            return None
        subj = self._norm_label(s_node.get("label"))
        obj = self._norm_label(t_node.get("label"))
        rel = str(edge.get("relation") or "").strip().lower().replace(" ", "_")
        if not (_valid_triple_part(subj) and _valid_triple_part(rel) and _valid_triple_part(obj)):
            return None
        if subj.lower() == obj.lower():
            return None
        return s_node, t_node, subj, rel, obj

    @staticmethod
    def _node_id(kind: str, label: str) -> str:
        key = f"{kind}|{label.lower()}".encode("utf-8")
        return "n_" + hashlib.sha1(key).hexdigest()[:16]

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        return self.nodes.get(node_id)

    def find_node(self, label: str, kind: str | None = None) -> dict[str, Any] | None:
        label = self._norm_label(label)
        if kind is not None:
            nid = self._label_index.get((kind, label.lower()))
            return self.nodes.get(nid) if nid else None
        # Prefer concept nodes, then any kind.
        nid = self._label_index.get(("concept", label.lower()))
        if nid:
            return self.nodes[nid]
        for (k, lab), nid2 in self._label_index.items():
            if lab == label.lower():
                return self.nodes.get(nid2)
        return None

    def add_node(self, kind: str, label: str, data: dict[str, Any] | None = None,
                 node_id: str | None = None, merge: bool = True) -> str:
        label = self._norm_label(label) or "unknown"
        nid = node_id or self._node_id(kind, label)
        existing = self.nodes.get(nid)
        if existing is not None:
            if merge and data:
                for key, value in data.items():
                    if isinstance(value, str) and key == "text" and existing["data"].get("text"):
                        if len(value) > len(existing["data"]["text"]):
                            existing["data"]["text"] = value[: self.max_text_chars]
                    else:
                        existing["data"][key] = value
                existing["updated"] = utc_now()
            return nid
        now = utc_now()
        self.nodes[nid] = {
            "id": nid,
            "kind": kind,
            "label": label,
            "data": dict(data or {}),
            "created": now,
            "updated": now,
        }
        self._label_index[(kind, label.lower())] = nid
        self._node_hdc.pop(nid, None)
        self._matrix_dirty = True
        return nid

    def ensure_concept(self, label: str) -> str:
        label = self._norm_label(label) or "unknown"
        existing = self._label_index.get(("concept", label.lower()))
        if existing:
            return existing
        return self.add_node("concept", label, {"normalized": label.lower()})

    def add_document(self, title: str, text: str, source: str = "local", url: str = "",
                     lang: str | None = None, extra: dict[str, Any] | None = None) -> str:
        text = text or ""
        title = normalize_space(title) or (text.strip().splitlines()[0][:80] if text.strip() else "Untitled")
        if url:
            key = "url:" + url.strip().lower()
        else:
            key = "text:" + hashlib.sha1((title + "|" + text[:4000]).encode("utf-8", "ignore")).hexdigest()
        doc_id = "d_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
        scripts = detect_scripts(text[:20_000])
        primary_lang = lang or (max(scripts, key=scripts.get) if scripts else "unknown")
        stored_text = text[: self.max_text_chars]
        data = {
            "title": title,
            "text": stored_text,
            "source": source,
            "url": url,
            "lang": primary_lang,
            "scripts": scripts,
            "char_count": len(text),
            "truncated": len(text) > len(stored_text),
        }
        if extra:
            data.update(extra)
        self.add_node("document", title[:120], data=data, node_id=doc_id)
        # Track language stats as lightweight nodes (one per script/language).
        for script, count in scripts.items():
            if count >= 5:
                sid = self.ensure_concept(f"language:{script}")
                self.nodes[sid]["data"]["script_chars"] = int(self.nodes[sid]["data"].get("script_chars", 0)) + int(count)
        return doc_id

    # ------------------------------------------------------------------ edges
    @staticmethod
    def _edge_id(sources: Iterable[str], relation: str, targets: Iterable[str]) -> str:
        src = sorted(sources)
        tgt = sorted(targets)
        key = f"{src}|{relation}|{tgt}".encode("utf-8")
        return "e_" + hashlib.sha1(key).hexdigest()[:16]

    def add_hyperedge(self, sources: Iterable[str], relation: str, targets: Iterable[str],
                      weight: float = 1.0, confidence: float = 0.8,
                      evidence: dict[str, Any] | None = None,
                      data: dict[str, Any] | None = None, merge: bool = True) -> str:
        sources = tuple(dict.fromkeys(sources))
        targets = tuple(dict.fromkeys(targets))
        if not sources or not targets:
            raise ValueError("hyperedge needs at least one source and one target")
        for nid in (*sources, *targets):
            if nid not in self.nodes:
                raise KeyError(f"unknown node in hyperedge: {nid}")
        relation = relation.strip().lower().replace(" ", "_")
        eid = self._edge_id(sources, relation, targets)
        now = utc_now()
        existing = self.edges.get(eid)
        evidence = dict(evidence) if evidence else {}
        if existing is not None and merge:
            new_evidence = True
            if evidence:
                ev_sig = (evidence.get("doc_id"), evidence.get("sentence"), evidence.get("source"))
                for old in existing["evidence"]:
                    if (old.get("doc_id"), old.get("sentence"), old.get("source")) == ev_sig:
                        new_evidence = False
                        break
                if new_evidence and ev_sig != (None, None, None):
                    ev = dict(evidence)
                    ev.setdefault("confidence", round(float(confidence), 4))
                    ev.setdefault("added", now)
                    existing["evidence"].append(ev)
                    if len(existing["evidence"]) > 12:
                        existing["evidence"] = existing["evidence"][-12:]
            if new_evidence or not evidence:
                old_c = float(existing.get("confidence", 0.0))
                new_c = float(np.clip(confidence, 0.0, 1.0))
                # Noisy-OR accumulation from independent evidence; only if truly new.
                existing["confidence"] = float(min(0.995, 1.0 - (1.0 - old_c) * (1.0 - new_c)))
                existing["weight"] = float(min(16.0, float(existing.get("weight", 1.0)) + float(weight)))
                existing["updated"] = now
            if data:
                existing.setdefault("data", {}).update(data)
            return eid
        ev_list = []
        if evidence:
            ev = dict(evidence)
            ev.setdefault("confidence", round(float(confidence), 4))
            ev.setdefault("added", now)
            ev_list.append(ev)
        self.edges[eid] = {
            "id": eid,
            "sources": list(sources),
            "relation": relation,
            "targets": list(targets),
            "weight": float(weight),
            "confidence": float(min(1.0, max(0.0, confidence))),
            "evidence": ev_list,
            "data": dict(data or {}),
            "created": now,
            "updated": now,
        }
        self._edge_index[(sources, relation, targets)] = eid
        return eid

    def add_claim(self, subject: Any, relation: Any, obj: Any, confidence: float = 0.75,
                  evidence: dict[str, Any] | None = None, merge: bool = True) -> str | None:
        subject = self._norm_label(subject)
        obj = self._norm_label(obj)
        relation = self._norm_label(relation).lower().replace(" ", "_")
        if not (_valid_triple_part(subject) and _valid_triple_part(relation) and _valid_triple_part(obj)):
            return None
        if subject.lower() == obj.lower():
            return None
        s_id = self.ensure_concept(subject)
        o_id = self.ensure_concept(obj)
        return self.add_hyperedge([s_id], relation, [o_id], weight=1.0, confidence=confidence,
                                  evidence=evidence, merge=merge)

    # ------------------------------------------------------------------ retrieval
    def _node_hdc_vector(self, node: dict[str, Any]) -> np.ndarray:
        nid = node["id"]
        cached = self._node_hdc.get(nid)
        if cached is not None:
            return cached
        data = node.get("data", {})
        text = node.get("label", "")
        if node["kind"] == "document":
            text = f"{data.get('title', '')} {data.get('text', '')[:2400]}"
        elif node["kind"] == "skill":
            text = f"{node.get('label', '')} {data.get('description', '')} {data.get('summary', '')}"
        vec = self.hdc.encode_text(text)
        self._node_hdc[nid] = vec
        return vec

    def _get_matrix(self) -> tuple[list[str], np.ndarray]:
        if self._matrix_dirty or self._matrix is None:
            ids = list(self.nodes.keys())
            if not ids:
                self._matrix_nodes = []
                self._matrix = np.zeros((0, self.hdc.words), dtype=np.uint64)
            else:
                self._matrix_nodes = ids
                self._matrix = np.stack([self._node_hdc_vector(self.nodes[nid]) for nid in ids], axis=0)
            self._matrix_dirty = False
        return self._matrix_nodes, self._matrix  # type: ignore[return-value]

    def search_hdc(self, query: str, limit: int = 8, kinds: tuple[str, ...] | None = None,
                   min_similarity: float = -1.0) -> list[tuple[dict[str, Any], float]]:
        kinds_set = set(kinds) if kinds is not None else None
        ids = [
            nid for nid, node in self.nodes.items()
            if (kinds_set is None or node.get("kind") in kinds_set)
            and self._valid_node_label(node)
        ]
        if not ids:
            return []
        # Build the projection matrix only over the requested kinds so searching
        # concepts/skills never pays to re-encode tens of thousands of documents.
        matrix = np.stack([self._node_hdc_vector(self.nodes[nid]) for nid in ids], axis=0)
        qv = self.hdc.encode_text(query)
        q = np.broadcast_to(qv, matrix.shape)
        if hasattr(np, "bitwise_count"):
            dists = np.bitwise_count(np.bitwise_xor(matrix, q)).sum(axis=1, dtype=np.uint32)
        else:
            x = np.bitwise_xor(matrix, q)
            # SWAR fallback for older NumPy.
            x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
            x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
            x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
            dists = ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).sum(axis=1, dtype=np.uint32)
        sims = 1.0 - 2.0 * dists.astype(np.float32) / float(self.hdc.dim)
        order = np.argsort(-sims)
        out: list[tuple[dict[str, Any], float]] = []
        for idx in order:
            node = self.nodes[ids[int(idx)]]
            if kinds and node["kind"] not in kinds:
                continue
            if not self._valid_node_label(node):
                continue
            sim = float(sims[int(idx)])
            if sim < min_similarity:
                break
            out.append((node, sim))
            if len(out) >= limit:
                break
        return out

    def search_nodes(self, query: str, limit: int = 8, kinds: tuple[str, ...] | None = None) -> list[tuple[dict[str, Any], float]]:
        q_stems = _stems(query)
        q_raw = content_tokens(query)
        scored: list[tuple[float, dict[str, Any]]] = []
        for node in self.nodes.values():
            if kinds and node["kind"] not in kinds:
                continue
            if not self._valid_node_label(node):
                continue
            label = node["label"]
            label_low = label.lower()
            label_stems = _stems(label)
            if not label_stems and not q_raw:
                continue
            overlap = len(q_stems & label_stems)
            score = 0.0
            if overlap:
                score += 2.5 * overlap / max(1.0, np.sqrt(len(label_stems)))
            joined = " ".join(q_raw)
            if joined and joined in label_low:
                score += 2.0
            for term in q_raw:
                if len(term) >= 3 and term in label_low:
                    score += 0.35
            if score > 0:
                # Slightly prefer concepts over documents.
                if node["kind"] == "concept":
                    score += 0.15
                scored.append((score, node))
        scored.sort(key=lambda item: (-item[0], item[1]["label"].lower()))
        return [(node, float(score)) for score, node in scored[:limit]]

    def node_summary(self, node: dict[str, Any], max_chars: int = 240) -> str:
        data = node.get("data", {})
        if node["kind"] == "document":
            text = normalize_space(data.get("text", ""))
            return text[:max_chars] + ("..." if len(text) > max_chars else "")
        if node["kind"] == "skill":
            return (data.get("description") or data.get("summary") or "")[:max_chars]
        return node["label"]

    def search_documents(self, query: str, limit: int = 4, snippet_chars: int = 360) -> list[dict[str, Any]]:
        q_raw = [t for t in tokenize(query) if t not in STOPWORDS and len(t) > 1]
        q_stems = {_stem(t) for t in q_raw}
        if not q_raw:
            return []
        results: list[tuple[float, dict[str, Any]]] = []
        docs = [n for n in self.nodes.values() if n["kind"] == "document"]
        for doc in docs:
            data = doc.get("data", {})
            text = data.get("text", "")
            title = data.get("title", "")
            hay = (title + " " + text).lower()
            score = 0.0
            # Exact terms are cheap to test on the lowercased text.
            for term in q_raw:
                count = hay.count(term)
                if count:
                    score += 1.0 + np.log1p(count)
            if len(q_stems) > 1:
                doc_stems = _stems(title + " " + text[:20_000])
                score += 0.8 * len(q_stems & doc_stems)
            if score <= 0:
                continue
            # Choose the best matching sentence as a snippet.
            sentences = re.split(r"(?<=[.!?؟۔])\s+|\n+", text)
            best = ""
            best_sc = -1.0
            for sent in sentences[:400]:
                sl = sent.lower()
                sc = sum(1 for term in q_raw if term in sl)
                if sc > best_sc:
                    best_sc = sc
                    best = sent
            if not best:
                best = text[:snippet_chars]
            score += 2.0 * float(best_sc) / max(1, len(q_raw))
            results.append((score, {
                "doc_id": doc["id"],
                "title": title,
                "source": data.get("source", ""),
                "url": data.get("url", ""),
                "lang": data.get("lang", ""),
                "score": float(score),
                "snippet": normalize_space(best)[:snippet_chars],
            }))
        results.sort(key=lambda item: -item[0])
        return [item[1] for item in results[:limit]]

    def search_claims(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        q_raw = [t for t in tokenize(query) if t not in STOPWORDS and len(t) > 1]
        q_stems = {_stem(t) for t in q_raw}
        if not q_raw and not q_stems:
            return []
        query_low = normalize_space(query).lower()
        results: list[tuple[float, dict[str, Any]]] = []
        for edge in self.edges.values():
            parts = self._claim_parts(edge)
            if parts is None:
                continue
            _, _, subj, rel, obj = parts
            label_text = f"{subj} {relation_display(rel)} {obj}"
            label_stems = _stems(label_text)
            overlap = q_stems & label_stems
            score = 0.0
            if overlap:
                score += 2.2 * len(overlap)
                # Reward matching the object / subject directly (likely answer focus).
                obj_stems = _stems(obj)
                subj_stems = _stems(subj)
                score += 0.6 * len(overlap & obj_stems) + 0.4 * len(overlap & subj_stems)
            low = label_text.lower()
            for term in q_raw:
                if len(term) >= 3 and term in low:
                    score += 0.5
            if len(query_low) >= 5 and (query_low in low or low in query_low):
                score += 1.5
            if score <= 0:
                continue
            # Evidence and document relevance.
            ev_score = 0.0
            for ev in edge.get("evidence", []):
                sent = ev.get("sentence", "")
                sent_stems = _stems(sent)
                ev_score = max(ev_score, 0.35 * len(q_stems & sent_stems))
                if ev.get("title"):
                    ev_score = max(ev_score, 0.25 * len(q_stems & _stems(ev["title"])))
            title_hit = 0.0
            for ev in edge.get("evidence", [])[:2]:
                title_stems = _stems(ev.get("title", ""))
                if title_stems and q_stems:
                    title_hit = max(title_hit, len(q_stems & title_stems) / max(1, len(q_stems)))
            score += 0.5 * ev_score + 0.8 * title_hit
            score *= 0.75 + 0.25 * float(edge.get("confidence", 0.7))
            score *= 1.0 + 0.06 * min(5.0, float(edge.get("weight", 1.0)) - 1.0)
            results.append((score, {
                "edge_id": edge["id"],
                "subject": subj,
                "relation": rel,
                "object": obj,
                "confidence": float(edge.get("confidence", 0.0)),
                "weight": float(edge.get("weight", 1.0)),
                "evidence": edge.get("evidence", [])[:3],
                "score": float(score),
                "sentence": (edge.get("evidence") or [{}])[-1].get("sentence", label_text),
                "statement": f"{subj} {relation_display(rel)} {obj}",
            }))
        results.sort(key=lambda item: -item[0])
        return [item[1] for item in results[:limit]]

    # ------------------------------------------------------------------ reasoning
    def causal_closure(self, start_label: str, max_depth: int = 4, min_confidence: float = 0.0,
                       causal_only: bool = True) -> list[dict[str, Any]]:
        """Weighted breadth-first propagation over causal edges (cycle-safe).

        A concept phrased as a head noun plus modifiers (e.g. "pressure in a
        closed gas") also follows outgoing causal edges of its head concept
        ("pressure"), with a small confidence discount.  This keeps simple
        surface-extracted claims chainable without an LLM.
        """
        start = self.find_node(start_label, "concept") or self.find_node(start_label)
        if start is None:
            return []
        adjacency: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for edge in self.edges.values():
            relation = str(edge.get("relation") or "")
            if not relation:
                continue
            if relation == "contains" or relation == "is_a" or relation == "part_of":
                if causal_only:
                    continue
            if causal_only and not is_causal_relation(relation):
                continue
            src_nodes = [self.nodes.get(s) for s in (edge.get("sources") or [])]
            tgt_nodes = [self.nodes.get(t) for t in (edge.get("targets") or [])]
            if not src_nodes or not tgt_nodes or any(n is None for n in src_nodes) or any(n is None for n in tgt_nodes):
                continue
            all_nodes = [n for n in (*src_nodes, *tgt_nodes) if n is not None]
            if not all(self._valid_node_label(n) for n in all_nodes):
                continue
            if all(n.get("kind") == "concept" for n in all_nodes) and self._claim_parts(edge) is None:
                continue
            for s in edge.get("sources") or []:
                for t in edge.get("targets") or []:
                    adjacency.setdefault(s, []).append((t, edge))
        # Head-noun aliases: nodes with extra modifiers inherit outgoing edges of their prefix concept.
        alias_adjacency: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for nid, node in self.nodes.items():
            if node["kind"] != "concept" or not self._valid_node_label(node):
                continue
            words = node["label"].lower().split()
            if len(words) < 2:
                continue
            for k in range(1, len(words)):
                head_id = self._label_index.get(("concept", " ".join(words[:k])))
                if head_id and head_id != nid and head_id in adjacency:
                    alias_adjacency.setdefault(nid, []).extend(adjacency[head_id])
        results: list[dict[str, Any]] = []
        visited: set[str] = {start["id"]}
        queue: deque[tuple[str, int, float, list[str]]] = deque([(start["id"], 0, 1.0, [start["label"]])])
        while queue:
            nid, depth, conf, path = queue.popleft()
            if depth >= max_depth:
                continue
            neighbours = [(nxt, edge, 1.0) for nxt, edge in adjacency.get(nid, [])]
            neighbours.extend((nxt, edge, 0.85) for nxt, edge in alias_adjacency.get(nid, []))
            for nxt, edge, discount in neighbours:
                if nxt in visited:
                    continue
                new_conf = conf * float(edge.get("confidence", 0.7)) * discount
                if new_conf < min_confidence:
                    continue
                node = self.nodes.get(nxt)
                if node is None or not self._valid_node_label(node):
                    continue
                visited.add(nxt)
                new_path = path + [f"--{edge['relation']}-->", node["label"]]
                results.append({
                    "node_id": nxt,
                    "label": node["label"],
                    "kind": node["kind"],
                    "depth": depth + 1,
                    "confidence": round(new_conf, 4),
                    "path": new_path,
                    "relation": edge["relation"],
                    "evidence": (edge.get("evidence") or [{}])[-1],
                })
                queue.append((nxt, depth + 1, new_conf, new_path))
        results.sort(key=lambda r: (-r["confidence"], r["depth"]))
        return results

    # ------------------------------------------------------------------ maintenance
    def prune_low_confidence(self, *, min_confidence: float = 0.35, min_weight: float = 1.0,
                             keep_kinds: tuple[str, ...] = ("document", "skill", "code_pattern")) -> dict[str, int]:
        """Prune weak edges/nodes to keep memory bounded (bounded cleanup heuristic)."""
        removed_edges = 0
        removed_nodes = 0
        keep_edges: dict[str, dict[str, Any]] = {}
        for eid, edge in self.edges.items():
            conf = float(edge.get("confidence", 0.0))
            weight = float(edge.get("weight", 0.0))
            if conf < min_confidence and weight <= min_weight:
                removed_edges += 1
                continue
            keep_edges[eid] = edge
        if removed_edges:
            self.edges = keep_edges
            self._edge_index = {(tuple(e["sources"]), e["relation"], tuple(e["targets"])): eid for eid, e in self.edges.items()}

        referenced: set[str] = set()
        for edge in self.edges.values():
            referenced.update(edge.get("sources", []))
            referenced.update(edge.get("targets", []))
        keep_nodes: dict[str, dict[str, Any]] = {}
        for nid, node in self.nodes.items():
            kind = node.get("kind")
            if nid in referenced or kind in keep_kinds:
                keep_nodes[nid] = node
            else:
                # keep concept nodes that carry language stats
                if kind == "concept" and str(node.get("label", "")).startswith("language:"):
                    keep_nodes[nid] = node
                else:
                    removed_nodes += 1
        if removed_nodes:
            self.nodes = keep_nodes
            self._label_index = {(n["kind"], n["label"].lower()): nid for nid, n in self.nodes.items()}
            self._node_hdc = {nid: v for nid, v in self._node_hdc.items() if nid in self.nodes}
            self._matrix_dirty = True
        return {"removed_edges": removed_edges, "removed_nodes": removed_nodes, "edges": len(self.edges), "nodes": len(self.nodes)}

    def sanitize(self) -> dict[str, int]:
        """Drop empty/invalid nodes and invalid or dangling edges.

        Document nodes are preserved (including unusual titles such as ``Null``)
        so the learned corpus count remains stable; their labels are normalised
        to a non-empty title instead of being removed.
        """
        removed_nodes = 0
        keep_nodes: dict[str, dict[str, Any]] = {}
        for nid, node in self.nodes.items():
            if not isinstance(node, dict):
                removed_nodes += 1
                continue
            node.setdefault("id", nid)
            node.setdefault("kind", "concept")
            node.setdefault("data", {})
            label = self._norm_label(node.get("label"))
            if node.get("kind") == "document":
                if not label:
                    data = node.get("data") or {}
                    label = self._norm_label(data.get("title")) or "Untitled"
                node["label"] = label
                keep_nodes[nid] = node
                continue
            if not label or not _valid_triple_part(label):
                removed_nodes += 1
                continue
            node["label"] = label
            keep_nodes[nid] = node
        self.nodes = keep_nodes
        self._label_index = {
            (str(n.get("kind", "concept")), str(n.get("label", "")).lower()): nid
            for nid, n in self.nodes.items()
        }

        removed_edges = 0
        keep_edges: dict[str, dict[str, Any]] = {}
        for eid, edge in self.edges.items():
            if not isinstance(edge, dict):
                removed_edges += 1
                continue
            sources = list(edge.get("sources") or [])
            targets = list(edge.get("targets") or [])
            relation = edge.get("relation")
            if (not sources or not targets or relation is None
                    or not str(relation).strip()
                    or any(s not in self.nodes for s in sources)
                    or any(t not in self.nodes for t in targets)):
                removed_edges += 1
                continue
            endpoint_nodes = [self.nodes[s] for s in sources] + [self.nodes[t] for t in targets]
            if not all(self._valid_node_label(n) for n in endpoint_nodes):
                removed_edges += 1
                continue
            if all(n.get("kind") == "concept" for n in endpoint_nodes):
                # Concept-to-concept edges are claims and must carry a valid triple.
                if self._claim_parts(edge) is None:
                    removed_edges += 1
                    continue
            edge["sources"] = sources
            edge["targets"] = targets
            keep_edges[eid] = edge
        self.edges = keep_edges
        self._edge_index = {
            (tuple(e["sources"]), str(e["relation"]), tuple(e["targets"])): eid
            for eid, e in self.edges.items()
        }
        self._node_hdc = {nid: v for nid, v in self._node_hdc.items() if nid in self.nodes}
        self._matrix_dirty = True
        return {
            "removed_nodes": removed_nodes,
            "removed_edges": removed_edges,
            "nodes": len(self.nodes),
            "edges": len(self.edges),
        }

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict[str, Any]:
        kinds = Counter(n["kind"] for n in self.nodes.values())
        relations = Counter(e.get("relation", "") for e in self.edges.values())
        docs = [n for n in self.nodes.values() if n["kind"] == "document"]
        languages: Counter[str] = Counter()
        for node in self.nodes.values():
            if node["kind"] == "concept" and node["label"].startswith("language:"):
                languages[node["label"].split(":", 1)[1]] = int(node["data"].get("script_chars", 0))
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "documents": len(docs),
            "node_kinds": dict(kinds.most_common()),
            "relations": dict(relations.most_common(12)),
            "languages": dict(languages.most_common()),
            "claims": sum(1 for e in self.edges.values() if self._claim_parts(e) is not None),
        }

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "omega-causal-hypergraph",
            "version": 1,
            "hdc_dim": self.hdc.dim,
            "saved": utc_now(),
            "nodes": list(self.nodes.values()),
            "edges": list(self.edges.values()),
        }

    def dumps(self, level: int = 10) -> bytes:
        raw = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return MAGIC + zstd_compress(raw, level=level)

    def loads(self, blob: bytes) -> None:
        if not blob.startswith(MAGIC):
            raise ValueError("not an OMHG hypergraph snapshot")
        payload = json.loads(zstd_decompress(blob[len(MAGIC):]).decode("utf-8"))
        self.nodes = {}
        self.edges = {}
        self._label_index = {}
        self._edge_index = {}
        self._node_hdc = {}
        self._matrix_dirty = True
        for node in payload.get("nodes", []):
            nid = node["id"]
            self.nodes[nid] = node
            self._label_index[(node["kind"], node["label"].lower())] = nid
        for edge in payload.get("edges", []):
            eid = edge["id"]
            self.edges[eid] = edge
            self._edge_index[(tuple(edge["sources"]), edge["relation"], tuple(edge["targets"]))] = eid
        self.sanitize()

    def save(self, path: str | Path, level: int = 10) -> int:
        blob = self.dumps(level=level)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        from ..utils import atomic_write_bytes
        atomic_write_bytes(path, blob)
        return len(blob)

    def load(self, path: str | Path) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        self.loads(path.read_bytes())
        return True

    @classmethod
    def from_file(cls, path: str | Path, hdc: HDC | None = None) -> "CausalHypergraph":
        hg = cls(hdc=hdc)
        hg.load(path)
        return hg
