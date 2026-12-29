"""OmegaEngine: the integrated, persistent, CPU-only reasoning core.

One engine instance owns five cooperating layers and keeps all mutable state
inside a single ``home`` directory (default ``./omega_data``) whose total size
is guarded by the 1 GiB core limit:

1. BitNet layer .......... :class:`FractalBitNet` byte language model (trained from scratch)
2. Swarm layer ........... :class:`SwarmDevourer` polite crawler + arXiv seeder
3. Memory layer .......... HDC + causal hypergraph + online Hebbian associations
4. Reasoning layer ....... symbolic math, Horn logic, sandboxed program synthesis
5. Kernel layer .......... 1-bit XNOR-popcount GEMV (Numba/NumPy)
"""

from __future__ import annotations

import ast
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from ..config import (
    APP_NAME,
    BITNET_BASE,
    BITNET_CONTEXT,
    BITNET_EMBED_BITS,
    BITNET_HIDDEN,
    BITNET_LAYERS,
    BITNET_VOCAB,
    CORE_LIMIT_BYTES,
    CRAWL_USER_AGENT,
    DEFAULT_HOME,
    HDC_DIM,
    HEBB_ACTIVE,
    HEBB_DIM,
    VERSION,
)
from ..learning.hebbian import HebbianMemory
from ..memory.hdc import HDC
from ..memory.hypergraph import CausalHypergraph
from ..memory.text import content_tokens, detect_scripts, extract_claims, normalize_arabic, tokenize
from ..neural.fractal_bitnet import BitNetConfig, FractalBitNet
from ..reasoning.first_principles import FirstPrinciplesEngine
from ..reasoning.logic import LogicEngine
from ..reasoning.math_solver import MathSolver
from ..reasoning.sandbox import Sandbox, static_check
from ..reasoning.synthesizer import ProgramSynthesizer
from ..reasoning.verifier import Verifier
from ..skills.registry import SkillRegistry
from ..swarm.crawler import ArxivSeeder, SwarmDevourer
from ..swarm.universal_devourer import UniversalDevourer
from ..swarm.site_dissector import SiteDissector
from ..language.universal_learner import UniversalLanguageLearner
from ..language.discourse_engine import DiscourseEngine
from ..reasoning.project_architect import ProjectArchitect
from ..utils import (
    dir_size,
    human_bytes,
    load_json,
    normalize_ws,
    save_json,
    sha256_hex,
    utc_now,
)
from .kernel import NUMBA_AVAILABLE, BitwiseKernel, pack_bit_rows

__all__ = ["OmegaEngine", "BudgetExceeded", "default_bitnet_config"]


class BudgetExceeded(RuntimeError):
    """Raised when persisting state would push the core above its byte limit."""


def default_bitnet_config() -> BitNetConfig:
    return BitNetConfig(
        context=BITNET_CONTEXT,
        embed_bits=BITNET_EMBED_BITS,
        hidden=BITNET_HIDDEN,
        base=BITNET_BASE,
        layers=BITNET_LAYERS,
        vocab=BITNET_VOCAB,
    )


def _clone_config(cfg: BitNetConfig) -> BitNetConfig:
    return BitNetConfig(
        context=cfg.context, embed_bits=cfg.embed_bits, hidden=cfg.hidden,
        base=cfg.base, layers=cfg.layers, vocab=cfg.vocab, seed=cfg.seed,
    )


def _default_meta() -> dict[str, Any]:
    now = utc_now()
    return {
        "format": "omega-engine-state",
        "version": 1,
        "name": APP_NAME,
        "created": now,
        "updated": now,
        "counters": {
            "learn_calls": 0,
            "crawl_sessions": 0,
            "train_runs": 0,
            "invent_calls": 0,
            "questions": 0,
            "skill_runs": 0,
        },
        "last_crawl": None,
        "last_train": None,
    }


class OmegaEngine:
    def __init__(self, home: str | Path | None = None, *,
                 hdc_dim: int = HDC_DIM, hebb_dim: int = HEBB_DIM, hebb_active: int = HEBB_ACTIVE,
                 hebbian_lr: float = 0.5,
                 bitnet_config: BitNetConfig | None = None, user_agent: str = CRAWL_USER_AGENT,
                 sandbox_timeout: float = 4.0, limit_bytes: int | None = None,
                 autoload: bool = True):
        self.home = Path(home) if home else Path(DEFAULT_HOME)
        self.home.mkdir(parents=True, exist_ok=True)
        self.limit_bytes = int(limit_bytes) if limit_bytes is not None else int(CORE_LIMIT_BYTES)
        self.user_agent = user_agent

        self.hg_path = self.home / "hypergraph.omhg"
        self.hebbian_path = self.home / "hebbian.omhb"
        self.bitnet_path = self.home / "bitnet.omgb"
        self.logic_path = self.home / "logic.json"
        self.meta_path = self.home / "engine.json"
        self.skills_dir = self.home / "skills"
        self.language_path = self.home / "language.omlg"

        # Layer 3: memory.
        self.hdc = HDC(dim=int(hdc_dim))
        self.hypergraph = CausalHypergraph(hdc=self.hdc)
        self.hg = self.hypergraph  # short alias used by FirstPrinciplesEngine
        # lr=0.5 keeps single-pass associations above the int8 persistence step.
        self.hebbian = HebbianMemory(dim=int(hebb_dim), active=int(hebb_active), lr=float(hebbian_lr))

        # Layer 4: reasoning, sandbox, skills.
        self.sandbox = Sandbox(default_timeout=float(sandbox_timeout))
        self.verifier = Verifier(self.sandbox)
        self.synth = ProgramSynthesizer()
        self.skills = SkillRegistry(self.skills_dir, sandbox=self.sandbox)
        self.first_principles = FirstPrinciplesEngine(
            self.hg, self.hdc, self.hebbian, self.skills, verifier=self.verifier, synthesizer=self.synth,
        )
        self.math = MathSolver()
        self.logic = LogicEngine()

        # Layer 1 & 5.
        self.bitnet = FractalBitNet(bitnet_config or default_bitnet_config())
        self.kernel = BitwiseKernel()

        # Language layer (phase 2): learns from raw text, aligns across languages.
        self.language = UniversalLanguageLearner(hdc=self.hdc, dim=int(hdc_dim))
        self.language_loaded = False
        self.discourse = DiscourseEngine(self.language)
        self.architect = ProjectArchitect()

        self.meta = _default_meta()
        self.loaded: dict[str, bool] = {
            "hypergraph": False, "hebbian": False, "bitnet": False, "logic": False, "meta": False,
        }
        if autoload:
            self._load_all()

    # ------------------------------------------------------------------ persistence
    def _load_all(self) -> None:
        if self.hg_path.exists():
            self.hg.load(self.hg_path)
            self.loaded["hypergraph"] = True
        if self.hebbian_path.exists():
            try:
                self.hebbian.load(self.hebbian_path)
            except ValueError as exc:
                raise ValueError(
                    f"cannot load Hebbian memory from {self.hebbian_path}: {exc}; "
                    f"configured dim={self.hebbian.dim}"
                ) from exc
            self.loaded["hebbian"] = True
        if self.bitnet_path.exists():
            self.bitnet = FractalBitNet.load(self.bitnet_path)
            self.loaded["bitnet"] = True
        if self.language_path.exists():
            try:
                loaded = UniversalLanguageLearner.load(self.language_path, hdc=self.hdc)
                if loaded is not None:
                    self.language = loaded
                    self.language_loaded = True
                    self.discourse = DiscourseEngine(self.language)
            except Exception:
                self.language = UniversalLanguageLearner(hdc=self.hdc, dim=int(self.hdc.dim))
                self.language_loaded = False
        if self.logic_path.exists():
            payload = load_json(self.logic_path, None)
            if isinstance(payload, dict):
                facts = payload.get("facts")
                if isinstance(facts, list):
                    for fact in facts:
                        if isinstance(fact, dict) and fact.get("prop"):
                            self.logic.add_fact(
                                str(fact["prop"]),
                                confidence=float(fact.get("confidence", 1.0)),
                                source=str(fact.get("source", "given")),
                            )
                rules = payload.get("rules")
                if isinstance(rules, list):
                    for rule in rules:
                        if not isinstance(rule, dict):
                            continue
                        ants = [str(a) for a in (rule.get("antecedents") or []) if str(a).strip()]
                        cons = str(rule.get("consequent") or "").strip()
                        if ants and cons:
                            try:
                                self.logic.add_rule(ants, cons, confidence=float(rule.get("confidence", 1.0)),
                                                    source=str(rule.get("source", "given")))
                            except ValueError:
                                pass
                # Repair legacy stores on load: drop truncated facts and collapse
                # duplicate rules by canonical form.
                self.logic.clean_facts()
                self.logic.deduplicate_rules()
                self.loaded["logic"] = True
        meta = load_json(self.meta_path, None)
        if isinstance(meta, dict):
            defaults = _default_meta()
            merged = {**defaults, **meta}
            counters = {**defaults["counters"], **(meta.get("counters") if isinstance(meta.get("counters"), dict) else {})}
            merged["counters"] = counters
            self.meta = merged
            self.loaded["meta"] = True

    def _logic_payload(self) -> dict[str, Any]:
        self.logic.clean_facts()
        self.logic.deduplicate_rules()
        facts = []
        for fact in self.logic.facts.values():
            if fact.get("proof") is None:  # persist asserted facts only; derived facts are recomputed
                facts.append({
                    "prop": fact["prop"],
                    "confidence": float(fact.get("confidence", 1.0)),
                    "source": fact.get("source", "given"),
                })
        return {
            "format": "omega-logic-state",
            "version": 1,
            "updated": utc_now(),
            "facts": facts,
            "rules": [dict(rule) for rule in self.logic.rules],
        }

    def _save_logic(self) -> int:
        payload = self._logic_payload()
        save_json(self.logic_path, payload, indent=2)
        return self.logic_path.stat().st_size if self.logic_path.exists() else 0

    def _check_budget(self, extra_bytes: int = 0) -> int:
        used = dir_size(self.home)
        if used + int(extra_bytes) > self.limit_bytes:
            raise BudgetExceeded(
                f"core footprint {human_bytes(used + int(extra_bytes))} exceeds limit "
                f"{human_bytes(self.limit_bytes)} (home={self.home})"
            )
        return used

    def _sizes(self) -> dict[str, int]:
        sizes = {
            "hypergraph_bytes": self.hg_path.stat().st_size if self.hg_path.exists() else 0,
            "hebbian_bytes": self.hebbian_path.stat().st_size if self.hebbian_path.exists() else 0,
            "bitnet_bytes": self.bitnet_path.stat().st_size if self.bitnet_path.exists() else 0,
            "logic_bytes": self.logic_path.stat().st_size if self.logic_path.exists() else 0,
            "meta_bytes": self.meta_path.stat().st_size if self.meta_path.exists() else 0,
            "skills_bytes": dir_size(self.skills_dir),
            "language_bytes": self.language_path.stat().st_size if self.language_path.exists() else 0,
        }
        sizes["total_bytes"] = dir_size(self.home)
        return sizes

    def save(self) -> dict[str, Any]:
        """Persist every layer atomically and enforce the footprint ceiling."""
        self._check_budget()
        sizes: dict[str, Any] = {}
        sizes["hypergraph_bytes"] = int(self.hg.save(self.hg_path))
        sizes["hebbian_bytes"] = int(self.hebbian.save(self.hebbian_path))
        sizes["bitnet_bytes"] = int(self.bitnet.save(self.bitnet_path))
        sizes["logic_bytes"] = int(self._save_logic())
        sizes["language_bytes"] = int(self.language.save(self.language_path))
        self.meta["updated"] = utc_now()
        self.meta["version"] = VERSION
        self.meta["name"] = APP_NAME
        self.meta["last_counts"] = {
            "documents": int(self.hg.stats()["documents"]),
            "claims_edges": int(self.hg.stats()["claims"]),
            "hebbian_observations": int(self.hebbian.observations),
            "skills": len(self.skills.list()),
            "logic_facts": len(self.logic.facts),
            "logic_rules": len(self.logic.rules),
            "language_languages": len(self.language.languages),
            "language_vocab": sum(len((e.get("segmenter").vocab if e.get("segmenter") else e.get("word_counts", {}))) for e in self.language.languages.values()),
        }
        save_json(self.meta_path, self.meta, indent=2)
        sizes["meta_bytes"] = self.meta_path.stat().st_size
        sizes["skills_bytes"] = dir_size(self.skills_dir)
        total = dir_size(self.home)
        sizes["total_bytes"] = total
        sizes["limit_bytes"] = self.limit_bytes
        sizes["used_fraction"] = round(total / max(1, self.limit_bytes), 6)
        sizes["within_budget"] = total <= self.limit_bytes
        if total > self.limit_bytes:
            raise BudgetExceeded(
                f"core footprint {human_bytes(total)} exceeds limit {human_bytes(self.limit_bytes)}"
            )
        self.loaded = {k: True for k in self.loaded}
        return sizes

    # ------------------------------------------------------------------ layer 3: learning
    def learn_text(self, text: str, title: str = "", source: str = "local", url: str = "",
                   *, learn_hebbian: bool = True, extract_causal_claims: bool = True,
                   extra: dict[str, Any] | None = None,
                   learn_language: bool = True, topic: str | None = None, lang_hint: str | None = None) -> dict[str, Any]:
        """Store a document, extract provenance-carrying claims and update Hebbian memory.

        This method mutates in-memory state; call :meth:`save` to persist it.
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("text is empty")
        title = normalize_ws(title)
        if not title:
            first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "Untitled")
            title = normalize_ws(first)[:80] or "Untitled"
        doc_id = self.hg.add_document(title=title, text=text, source=source, url=url, extra=extra)
        claims = extract_claims(text) if extract_causal_claims else []
        claim_edges: list[str] = []
        for claim in claims:
            eid = self.hg.add_claim(
                claim["subject"], claim["relation"], claim["object"],
                confidence=float(claim.get("confidence", 0.75)),
                evidence={
                    "doc_id": doc_id, "title": title[:120], "source": source,
                    "url": url, "sentence": claim.get("sentence", ""),
                },
            )
            if eid:
                claim_edges.append(eid)
        updates = self.hebbian.observe(text) if learn_hebbian else 0
        self.meta["counters"]["learn_calls"] = int(self.meta["counters"].get("learn_calls", 0)) + 1
        doc = self.hg.nodes.get(doc_id, {})
        data = doc.get("data", {})
        language_model = None
        if learn_language:
            try:
                language_model = self.language.observe_document(
                    text, lang=lang_hint, title=title, topic=topic, doc_id=doc_id, claims=claims,
                    allow_align=True, hg=self.hg, hebbian=self.hebbian,
                )
                self.meta["counters"]["language_docs"] = int(self.meta["counters"].get("language_docs", 0)) + 1
            except Exception as exc:
                language_model = {"ok": False, "error": str(exc)}
        return {
            "doc_id": doc_id,
            "title": data.get("title", title),
            "chars": len(text),
            "tokens": len(tokenize(text)),
            "language": data.get("lang", "unknown"),
            "scripts": data.get("scripts", detect_scripts(text[:20_000])),
            "claims_extracted": len(claims),
            "claim_edges": len(set(claim_edges)),
            "hebbian_updates": int(updates),
            "truncated_in_graph": bool(data.get("truncated", False)),
            "lang": (language_model or {}).get("lang") if isinstance(language_model, dict) else None,
            "language_model": language_model,
        }

    def learn_file(self, path: str | Path, title: str | None = None, source: str = "file") -> dict[str, Any]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"file not found: {path}")
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        result = self.learn_text(text, title=title or path.stem.replace("_", " ").replace("-", " "),
                                 source=source, url=path.resolve().as_uri())
        result["file"] = str(path)
        return result

    # ------------------------------------------------------------------ layer 2: swarm
    async def crawl(self, seeds: Iterable[str] | None = None, query: str | None = None, *,
                    max_pages: int = 5, max_depth: int = 1, time_budget: float = 30.0,
                    self_seed: bool = True, self_seed_queries: list[str] | None = None,
                    follow: bool = True, save: bool = True, allow_private: bool = False,
                    default_delay: float = 1.0, max_self_seeds: int = 1, max_bytes: int = 1_500_000,
                    same_domain: bool = False, seeder: ArxivSeeder | None = None,
                    transport: Any = None) -> dict[str, Any]:
        """Crawl permitted pages, learn every fetched document and persist if requested."""
        seeds = [s for s in (seeds or []) if str(s).strip()]
        if not seeds and not query and not self_seed_queries:
            raise ValueError("crawl needs at least one seed URL, an arXiv query, or a self-seed query")
        devourer = SwarmDevourer(
            user_agent=self.user_agent, max_pages=max_pages, max_depth=max_depth,
            time_budget=time_budget, max_bytes=max_bytes, default_delay=default_delay,
            same_domain_only=same_domain, follow_links=follow, allow_private=allow_private,
            self_seed=self_seed, max_self_seeds=max_self_seeds, max_seeds_per_query=3,
            seeder=seeder, transport=transport,
        )
        learned: list[dict[str, Any]] = []
        learn_errors: list[dict[str, Any]] = []

        def on_document(doc: dict[str, Any]) -> dict[str, Any]:
            try:
                result = self.learn_text(
                    doc["text"], title=doc.get("title") or doc.get("url", "web document"),
                    source=doc.get("source", "web"), url=doc.get("url", ""),
                    extra={"crawl": {
                        "depth": doc.get("depth"), "kind": doc.get("kind"),
                        "content_type": doc.get("content_type"), "bytes": doc.get("bytes"),
                        "truncated": doc.get("truncated"), "fetched_at": doc.get("fetched_at"),
                        "discovered_via": doc.get("discovered_via"),
                    }},
                )
                learned.append(result)
            except Exception as exc:  # noqa: BLE001
                learn_errors.append({"url": doc.get("url", ""), "error": f"{type(exc).__name__}: {exc}"})
            return {"follow": follow}

        report = await devourer.crawl(seeds, on_document=on_document, query=query,
                                      self_seed_queries=self_seed_queries, self_seed=self_seed,
                                      max_pages=max_pages, max_depth=max_depth, time_budget=time_budget)
        self.meta["counters"]["crawl_sessions"] = int(self.meta["counters"].get("crawl_sessions", 0)) + 1
        self.meta["last_crawl"] = {
            "at": utc_now(), "pages_fetched": report["pages_fetched"], "pages_skipped": report["pages_skipped"],
            "elapsed_s": report["elapsed_s"], "truncated": report["truncated"],
            "seed_queries": report["seed_queries"], "self_seeds": report["self_seeds"],
            "queries": [q.get("query", "") for q in report["seed_queries"]],
        }
        report["learned"] = learned
        report["learn_errors"] = learn_errors
        report["saved"] = self.save() if (save and learned) else None
        return report

    def crawl_sync(self, seeds: Iterable[str] | None = None, query: str | None = None, **kwargs: Any) -> dict[str, Any]:
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.crawl(seeds, query=query, **kwargs))
        raise RuntimeError("crawl_sync cannot run inside an active event loop; await engine.crawl(...) instead")

    # ------------------------------------------------------------------ retrieval / QA
    def _try_skill_call(self, question: str) -> dict[str, Any] | None:
        m = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)", question)
        if not m:
            return None
        name, inner = m.group(1), m.group(2).strip()
        if self.skills.get(name) is None:
            return None
        try:
            literal = f"({inner}{',' if inner and not inner.rstrip().endswith(',') else ''})"
            parsed = ast.literal_eval(literal)
            args = list(parsed) if isinstance(parsed, tuple) else [parsed]
        except Exception as exc:  # noqa: BLE001
            return {"skill": name, "ok": False, "error": f"could not parse arguments: {exc}", "args": None}
        result = self.skills.run(name, args)
        self.meta["counters"]["skill_runs"] = int(self.meta["counters"].get("skill_runs", 0)) + 1
        return {"skill": name, "args": args, **result}

    def _cross_lingual_query_terms(self, question: str, limit: int = 8) -> list[str]:
        terms: list[str] = []
        seen: set[str] = set()
        def add(t: str) -> None:
            t = normalize_ws(t)
            k = t.lower()
            if not t or k in seen:
                return
            seen.add(k)
            terms.append(t)
        q = normalize_ws(question)
        qn = normalize_arabic(q)
        add(q)
        if qn.lower() != q.lower():
            add(qn)
        # use learner links (lexeme alignments) for content tokens
        toks = content_tokens(qn)[:6]
        for tok in toks:
            add(tok)
            for (lang, word), targets in (self.language.links or {}).items():
                if word != tok and normalize_arabic(word) != normalize_arabic(tok):
                    continue
                for (tlang, tword), score in list((targets or {}).items())[:3]:
                    if score >= 0.15:
                        add(tword)
            # HDC nearest lexical nodes in other languages
            try:
                for node, sim in self.hg.search_hdc(tok, limit=4, kinds=("lexeme", "concept"), min_similarity=0.12):
                    label = node.get("label", "")
                    if ":" in label:
                        _, w = label.split(":", 1)
                        add(w.replace("_", " "))
                    elif label and not label.startswith("language:"):
                        add(label)
            except Exception:
                pass
        return terms[:limit]

    def ask(self, question: str, limit: int = 5, include_associations: bool = True) -> dict[str, Any]:
        """Grounded retrieval over claims, documents, skills, causal chains and Hebbian recall."""
        original_question = normalize_ws(question)
        question = normalize_arabic(original_question)
        if not question:
            raise ValueError("question is empty")
        limit = max(1, min(int(limit), 20))
        self.meta["counters"]["questions"] = int(self.meta["counters"].get("questions", 0)) + 1

        skills_before = len(self.skills.list())
        execution = self._try_skill_call(original_question) or self._try_skill_call(question)

        queries = self._cross_lingual_query_terms(question, limit=8)
        claims = []
        docs = []
        lex_nodes = []
        hdc_nodes = []
        seen_claim = set()
        seen_doc = set()
        seen_node = set()
        # primary query first (preserve original ranking)
        primary = [question] + [q for q in queries if q.lower() != question.lower()]
        for idx, q in enumerate(primary):
            for c in self.hg.search_claims(q, limit=limit):
                cid = c.get("edge_id") or (c.get("subject"), c.get("relation"), c.get("object"), c.get("sentence"))
                if cid in seen_claim:
                    continue
                seen_claim.add(cid)
                claims.append(c)
            for d in self.hg.search_documents(q, limit=min(3, limit), snippet_chars=360):
                did = d.get("doc_id") or d.get("url") or d.get("title")
                if did in seen_doc:
                    continue
                seen_doc.add(did)
                docs.append(d)
            for node, score in self.hg.search_nodes(q, limit=limit, kinds=("concept", "skill")):
                if node["label"].startswith("language:"):
                    continue
                key = node.get("id") or node.get("label")
                if key in seen_node:
                    continue
                seen_node.add(key)
                lex_nodes.append((node, score))
            for node, sim in self.hg.search_hdc(q, limit=limit, kinds=("concept", "skill", "document", "lexeme"), min_similarity=0.08):
                label = node.get("label", "")
                if label.startswith("language:"):
                    continue
                key = ("hdc", node.get("id") or label)
                if key in seen_node:
                    continue
                seen_node.add(key)
                hdc_nodes.append((node, sim))
            # if primary query already yielded good claims, don't let noisy token queries outrank them
            if idx == 0 and claims:
                pass
        # keep primary-query order; only trim
        claims = claims[:limit]
        docs = docs[:min(3, limit)]
        lex_nodes = lex_nodes[:limit]
        hdc_nodes = hdc_nodes[:limit]

        # Bounded causal closure rooted at the top claim object or best lexical concept.
        chain: list[dict[str, Any]] = []
        chain_root: str | None = None
        roots: list[str] = []
        if claims:
            roots.append(claims[0].get("object", ""))
        roots.extend(node["label"] for node, _ in lex_nodes if node["kind"] == "concept")
        for root in roots[:3]:
            if not root:
                continue
            closure = self.hg.causal_closure(root, max_depth=2, min_confidence=0.05)
            if closure:
                chain = closure[:limit]
                chain_root = root
                break

        # Skills explicitly mentioned by name (spaced or with underscores).
        q_low = question.lower()
        skill_hits: list[str] = []
        for rec in self.skills.list():
            name = rec["name"]
            if name.lower() in q_low or name.replace("_", " ").lower() in q_low:
                skill_hits.append(name)
        if execution and execution.get("skill") not in skill_hits:
            skill_hits.insert(0, execution["skill"])

        associations: list[dict[str, Any]] = []
        if include_associations:
            try:
                associations = self.hebbian.recall(question, topn=min(6, limit + 2), threshold=0.005)
            except Exception:  # noqa: BLE001
                associations = []

        concepts: list[dict[str, Any]] = []
        seen_labels: set[str] = set()
        for node, score in lex_nodes:
            if node["kind"] == "concept" and node["label"].lower() not in seen_labels:
                seen_labels.add(node["label"].lower())
                concepts.append({"label": node["label"], "lexical_score": round(float(score), 3)})
        hdc_neighbors = [
            {"label": node["label"], "kind": node["kind"], "similarity": round(float(sim), 4)}
            for node, sim in hdc_nodes[:limit]
        ]

        sources: list[dict[str, Any]] = []
        seen_src: set[str] = set()

        def add_source(title: str, url: str, source: str, doc_id: str, snippet: str) -> None:
            key = (doc_id or "") + "|" + (url or "") + "|" + (title or "")
            if key in seen_src:
                return
            seen_src.add(key)
            sources.append({"title": title, "url": url, "source": source, "doc_id": doc_id,
                            "snippet": snippet})

        for claim in claims[:3]:
            for ev in claim.get("evidence", []):
                add_source(ev.get("title", ""), ev.get("url", ""), ev.get("source", ""),
                           ev.get("doc_id", ""), ev.get("sentence", ""))
        for doc in docs:
            add_source(doc.get("title", ""), doc.get("url", ""), doc.get("source", ""),
                       doc.get("doc_id", ""), doc.get("snippet", ""))

        top_conf = float(claims[0]["confidence"]) if claims else 0.0
        if execution and execution.get("ok"):
            mode = "skill_execution"
            answer = f"{execution['skill']}{tuple(execution.get('args') or [])} = {execution.get('value')!r}"
            confidence = 0.99
        elif execution and execution.get("skill") and not execution.get("ok"):
            mode = "skill_execution_failed"
            answer = f"Skill {execution['skill']} failed: {execution.get('error')}"
            confidence = 0.0
        elif claims:
            top = claims[0]
            mode = "claim"
            statement = top["statement"]
            sentence = (top.get("sentence") or "").strip()
            same = sentence.lower().strip(" .!?؟") == statement.lower().strip(" .!?؟")
            answer = statement if (not sentence or same) else f"{statement}. Evidence: {sentence}"
            confidence = round(min(0.95, 0.3 + 0.55 * top_conf + 0.02 * min(5.0, float(top.get("score", 0.0)))), 3)
        elif docs:
            mode = "document"
            answer = docs[0]["snippet"]
            confidence = round(min(0.7, 0.25 + 0.03 * float(docs[0].get("score", 0.0))), 3)
        elif chain:
            mode = "causal_chain"
            answer = "Causal path from '" + str(chain_root) + "': " + "; ".join(
                f"{step['label']} (conf={step['confidence']})" for step in chain[:4]
            )
            confidence = round(min(0.6, 0.2 + 0.3 * float(chain[0]["confidence"])), 3)
        elif associations:
            mode = "associations"
            answer = "No direct claim or document matched. Nearest associative terms: " + ", ".join(
                f"{a['token']} ({a['score']:.3f})" for a in associations[:6]
            )
            confidence = 0.15
        else:
            mode = "none"
            answer = "No grounded answer in memory for this question."
            confidence = 0.0

        return {
            "question": question,
            "answer": answer,
            "mode": mode,
            "confidence": confidence,
            "claims": [
                {
                    "statement": c["statement"], "subject": c["subject"], "relation": c["relation"],
                    "object": c["object"], "confidence": c["confidence"], "weight": c["weight"],
                    "score": round(float(c["score"]), 3), "sentence": c.get("sentence", ""),
                    "evidence": c.get("evidence", []),
                }
                for c in claims
            ],
            "documents": docs,
            "causal_chain": chain,
            "causal_root": chain_root,
            "concepts": concepts[:limit],
            "hdc_neighbors": hdc_neighbors,
            "skills_mentioned": skill_hits,
            "skill_execution": execution,
            "associations": associations,
            "sources": sources[:6],
            "skills_in_memory": skills_before,
            "answer_scope": "grounded_in_stored_documents_and_skills",
        }

    # ------------------------------------------------------------------ layer 1: BitNet LM
    def _learned_text(self, limit_chars: int | None = None) -> str:
        parts: list[str] = []
        for node in self.hg.nodes.values():
            if node.get("kind") != "document":
                continue
            data = node.get("data", {})
            text = (data.get("text") or "").strip()
            if text:
                parts.append(text)
        joined = "\n\n".join(parts)
        if limit_chars is not None and limit_chars > 0:
            return joined[: int(limit_chars)]
        return joined

    def train_lm(self, text: str | None = None, files: Iterable[str | Path] | None = None,
                 steps: int = 400, batch_size: int = 64, lr: float = 3e-3, eval_every: int = 50,
                 seed: int = 123, val_fraction: float = 0.1, max_bytes: int = 200_000,
                 fresh: bool = True, progress: Callable[[dict[str, Any]], None] | None = None,
                 bitnet_config: BitNetConfig | None = None) -> dict[str, Any]:
        """Train the byte-level FractalBitNet from scratch on a UTF-8 corpus.

        Corpus priority: explicit ``text``, then ``files``, then all learned
        documents in the hypergraph.  Call :meth:`save` to persist the model.
        """
        raw_parts: list[str] = []
        sources: list[str] = []
        if text:
            raw_parts.append(text)
            sources.append("text")
        for path in files or []:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"corpus file not found: {p}")
            raw_parts.append(p.read_text(encoding="utf-8-sig", errors="replace"))
            sources.append(str(p))
        if not raw_parts:
            learned = self._learned_text()
            if not learned.strip():
                raise ValueError("no corpus available: pass text/files or run 'learn' first")
            raw_parts.append(learned)
            sources.append("learned_documents")
        corpus_text = "\n\n".join(part.strip() for part in raw_parts if part.strip())
        corpus = corpus_text.encode("utf-8")
        if max_bytes and max_bytes > 0:
            corpus = corpus[: int(max_bytes)]
        if len(corpus) < 32:
            raise ValueError("training corpus is too small (need at least 32 bytes)")
        if fresh or bitnet_config is not None or not self.bitnet.training_meta:
            self.bitnet = FractalBitNet(_clone_config(bitnet_config or self.bitnet.config))
        report = self.bitnet.fit(
            corpus, steps=max(1, int(steps)), batch_size=max(2, int(batch_size)), lr=float(lr),
            eval_every=max(1, int(eval_every)), seed=int(seed), val_fraction=float(val_fraction),
            progress=progress,
        )
        self.meta["counters"]["train_runs"] = int(self.meta["counters"].get("train_runs", 0)) + 1
        self.meta["last_train"] = {
            "at": utc_now(), "corpus_bytes": len(corpus), "sources": sources,
            **{k: v for k, v in (self.bitnet.training_meta or {}).items()},
        }
        report["corpus_bytes"] = len(corpus)
        report["corpus_chars"] = len(corpus.decode("utf-8", "ignore"))
        report["sources"] = sources
        report["model"] = self.bitnet.stats()
        return report

    def generate(self, prompt: str = "", max_new_tokens: int = 120, temperature: float = 0.8,
                 top_k: int = 0, seed: int | None = None, repetition_penalty: float = 1.05) -> dict[str, Any]:
        text = self.bitnet.generate(
            prompt, max_new_tokens=int(max_new_tokens), temperature=float(temperature),
            top_k=int(top_k), seed=seed, repetition_penalty=float(repetition_penalty),
        )
        return {
            "prompt": prompt,
            "text": text,
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_k": int(top_k),
            "trained": bool(self.bitnet.training_meta),
            "training_meta": dict(self.bitnet.training_meta),
        }

    def generate_text(self, prompt: str = "", **kwargs: Any) -> str:
        return self.generate(prompt, **kwargs)["text"]

    # ------------------------------------------------------------------ layer 4: invention & skills
    def invent(self, spec: dict[str, Any], *, register: bool = True, timeout: float = 5.0,
               max_probes: int = 16, save: bool = True) -> dict[str, Any]:
        result = self.first_principles.invent(spec, register=register, timeout=timeout, max_probes=max_probes)
        self.meta["counters"]["invent_calls"] = int(self.meta["counters"].get("invent_calls", 0)) + 1
        if result.get("status") == "success" and register and save:
            result["saved"] = self.save()
        return result

    def harvest_skills(self, *, limit: int = 12, timeout: float = 3.0,
                       max_probes: int = 6, save: bool = True) -> dict[str, Any]:
        """Extract stored software knowledge, synthesize/verify skills and run homeostasis."""
        from ..reasoning.skill_harvester import harvest_skills as _harvest

        report = _harvest(self, limit=limit, timeout=timeout, max_probes=max_probes)
        counters = self.meta.setdefault("counters", {})
        counters["harvest_calls"] = int(counters.get("harvest_calls", 0)) + 1
        counters["skills_harvested"] = int(counters.get("skills_harvested", 0)) + int(report.get("count", 0))
        if save:
            report["saved"] = self.save()
        return report

    def run_skill(self, name: str, args: list[Any] | None = None) -> dict[str, Any]:
        result = self.skills.run(name, list(args or []))
        if result.get("ok"):
            self.meta["counters"]["skill_runs"] = int(self.meta["counters"].get("skill_runs", 0)) + 1
        return result

    def solve_math(self, text: str) -> dict[str, Any]:
        return self.math.solve(text)

    # ------------------------------------------------------------------ logic
    def logic_add_fact(self, prop: str, confidence: float = 1.0) -> dict[str, Any]:
        display = self.logic.add_fact(prop, confidence=confidence, source="user")
        self._save_logic()
        return {"added": display, "facts": len(self.logic.facts)}

    def logic_add_rule(self, text: str, confidence: float = 1.0) -> dict[str, Any]:
        rule = self.logic.parse_rule(text, confidence=confidence)
        self._save_logic()
        return {"rule": rule, "rules": len(self.logic.rules)}

    def logic_add_file(self, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"logic file not found: {p}")
        facts_added = 0
        rules_added = 0
        for raw in p.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            low = line.lower()
            is_rule = ("->" in line or "=>" in line or "→" in line or "⟹" in line
                       or low.startswith(("if ", "when ")) or line.startswith("إذا "))
            if is_rule:
                self.logic.parse_rule(line)
                rules_added += 1
            else:
                if self.logic.add_fact(line):
                    facts_added += 1
        self._save_logic()
        return {"facts_added": facts_added, "rules_added": rules_added,
                "file": str(p), "facts": len(self.logic.facts), "rules": len(self.logic.rules)}

    def logic_query(self, goal: str) -> dict[str, Any]:
        result = self.logic.entails(goal, auto_chain=True)
        self._save_logic()
        return result

    def logic_list(self) -> dict[str, Any]:
        facts = [
            {"prop": f["prop"], "confidence": f["confidence"], "source": f.get("source", ""),
             "derived": f.get("proof") is not None}
            for f in self.logic.facts.values()
        ]
        return {"facts": facts, "rules": [dict(r) for r in self.logic.rules]}

    def logic_reset(self) -> dict[str, Any]:
        self.logic = LogicEngine()
        if self.logic_path.exists():
            self.logic_path.unlink()
        return {"reset": True}

    # ------------------------------------------------------------------ metrics & verification

    # ------------------------------------------------------------------ language / phase 2
    def learn_language_text(self, text: str, *, lang: str | None = None, topic: str | None = None,
                            title: str = "", doc_id: str = "", claims: list[dict[str, Any]] | None = None,
                            save: bool = False) -> dict[str, Any]:
        result = self.language.observe_document(text, lang=lang, title=title, topic=topic, doc_id=doc_id,
                                                claims=claims or [], allow_align=True, hg=self.hg, hebbian=self.hebbian)
        self.meta["counters"]["language_docs"] = int(self.meta["counters"].get("language_docs", 0)) + 1
        if save:
            result["saved"] = self.save()
        return result

    def learn_language_file(self, path: str | Path, *, lang: str | None = None, topic: str | None = None,
                            title: str | None = None, save: bool = False) -> dict[str, Any]:
        p = Path(path)
        text = p.read_text(encoding="utf-8", errors="replace")
        if len(text) > 1_000_000:
            return self.ingest_stream(text, lang=lang, topic=topic, title=title or p.name, source="file", save=save)
        return self.learn_language_text(text, lang=lang, topic=topic, title=title or p.name, doc_id=str(p), save=save)

    def compose(self, subject: str, relation: str, obj: str, *, lang: str = "en", src_lang: str | None = None,
                relation_surface: str | None = None) -> dict[str, Any] | None:
        self.meta["counters"]["compose_calls"] = int(self.meta["counters"].get("compose_calls", 0)) + 1
        return self.language.compose(subject, relation, obj, lang=lang, src_lang=src_lang,
                                     relation_surface=relation_surface, bitnet=self.bitnet)

    def language_answer(self, question: str, *, lang: str | None = None, limit: int = 3) -> dict[str, Any]:
        self.meta["counters"]["language_questions"] = int(self.meta["counters"].get("language_questions", 0)) + 1
        return self.language.answer(question, self.hg, lang=lang, bitnet=self.bitnet, limit=limit)

    def ingest_stream(self, source: str | Path, *, lang: str | None = None, topic: str | None = None,
                      title: str = "", source_name: str = "stream", chunk_chars: int = 8000,
                      save: bool = False) -> dict[str, Any]:
        """Stream-ingest a large text/file without keeping the full text in memory."""
        t0 = time.perf_counter()
        total_chars = 0
        total_chunks = 0
        total_claims = 0
        total_sentences = 0
        languages: dict[str, int] = {}
        p = Path(source) if isinstance(source, Path) or (isinstance(source, str) and len(source) < 500 and Path(source).exists()) else None
        is_file = p is not None and p.exists() and p.is_file()

        def handle_chunk(chunk: str) -> None:
            nonlocal total_chars, total_chunks, total_claims, total_sentences
            if not chunk.strip():
                return
            claims = extract_claims(chunk)
            total_claims += len(claims)
            # store claims as graph claims without storing the whole chunk as a big document
            for claim in claims:
                try:
                    self.hg.add_claim(claim["subject"], claim["relation"], claim["object"], confidence=float(claim.get("confidence", 0.75)),
                                      evidence={"source": source_name, "title": title[:120], "sentence": claim.get("sentence", "")})
                except Exception:
                    pass
            res = self.language.observe_document(chunk, lang=lang, title=title, topic=topic, claims=claims,
                                                 allow_align=True, hg=self.hg, hebbian=self.hebbian)
            total_chars += len(chunk)
            total_chunks += 1
            if isinstance(res, dict):
                total_sentences += int(res.get("sentences") or 0)
                l = res.get("lang")
                if l:
                    languages[l] = languages.get(l, 0) + 1

        if is_file:
            suffix = p.suffix.lower()
            if suffix == ".json":
                # streaming-ish JSON: read and extract string values
                raw = p.read_text(encoding="utf-8", errors="replace")
                texts: list[str] = []
                try:
                    obj = json.loads(raw)
                    stack = [obj]
                    while stack:
                        cur = stack.pop()
                        if isinstance(cur, str):
                            if len(cur.strip()) >= 20:
                                texts.append(cur)
                        elif isinstance(cur, list):
                            stack.extend(cur[:5000])
                        elif isinstance(cur, dict):
                            stack.extend(list(cur.values())[:5000])
                except Exception:
                    texts = [raw]
                buf = ""
                for t in texts:
                    buf += t + "\n"
                    if len(buf) >= chunk_chars:
                        handle_chunk(buf)
                        buf = ""
                if buf.strip():
                    handle_chunk(buf)
            else:
                buf = ""
                with p.open("r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        buf += line
                        if len(buf) >= chunk_chars:
                            handle_chunk(buf)
                            buf = ""
                if buf.strip():
                    handle_chunk(buf)
            title = title or p.name
        else:
            text = str(source)
            for i in range(0, len(text), chunk_chars):
                handle_chunk(text[i:i + chunk_chars])
        # store one small document node (excerpt only) for provenance
        excerpt = (str(source)[:400] if not is_file else f"stream:{p.name}")[:400]
        try:
            self.hg.add_document(title=title or "stream", text=excerpt, source=source_name, extra={"stream": True, "chars": total_chars})
        except Exception:
            pass
        self.meta["counters"]["stream_ingests"] = int(self.meta["counters"].get("stream_ingests", 0)) + 1
        report = {
            "ok": True,
            "title": title or (p.name if is_file else "stream"),
            "source": source_name,
            "chars": total_chars,
            "chunks": total_chunks,
            "claims": total_claims,
            "sentences": total_sentences,
            "languages": languages,
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }
        if save:
            report["saved"] = self.save()
        return report

    def ingest_book(self, path: str | Path, *, lang: str | None = None, topic: str | None = None,
                    save: bool = False) -> dict[str, Any]:
        return self.ingest_stream(Path(path), lang=lang, topic=topic, title=Path(path).name, source_name="book", save=save)

    def devour_repo(self, source: str | Path, *, max_files: int = 200, max_file_bytes: int = 200_000,
                    save: bool = False) -> dict[str, Any]:
        dev = UniversalDevourer(user_agent=self.user_agent)
        report = dev.ingest_repo(source, max_files=max_files, max_file_bytes=max_file_bytes,
                                 skills=self.skills, hg=self.hg, hebbian=self.hebbian, language=self.language)
        self.meta["counters"]["repo_devours"] = int(self.meta["counters"].get("repo_devours", 0)) + 1
        if save:
            report["saved"] = self.save()
        return report

    def auto_learn(self, *, topics: list[str] | None = None, languages: list[str] | None = None,
                   max_runs: int = 1, pages_per_run: int = 2, include_langlinks: bool = True,
                   wiki_base_url: str | None = None, transport: Any = None, save: bool = True) -> dict[str, Any]:
        dev = UniversalDevourer(user_agent=self.user_agent, transport=transport)
        def on_doc(doc: dict[str, Any]) -> None:
            self.learn_text(doc.get("text", ""), title=doc.get("title", ""), source=doc.get("source", "wikipedia"),
                            url=doc.get("final_url") or doc.get("url", ""), topic=doc.get("topic"),
                            lang_hint=doc.get("lang"))
        report = dev.auto_learn(topics=topics, languages=languages, max_runs=max_runs, pages_per_run=pages_per_run,
                                include_langlinks=include_langlinks, wiki_base_url=wiki_base_url, on_document=on_doc)
        self.meta["counters"]["auto_learn_runs"] = int(self.meta["counters"].get("auto_learn_runs", 0)) + int(report.get("runs_count", 0) or 0)
        if save:
            report["saved"] = self.save()
        return report

    def evolve_once(self, *, topics: list[str] | None = None, languages: list[str] | None = None,
                    urls: list[str] | None = None, train_steps: int = 50) -> dict[str, Any]:
        """One bounded self-evolution cycle: ingest + synthesize skills + train + compact."""
        topics = topics or ["software engineering", "physics", "mathematics", "accounting", "medicine"]
        languages = languages or ["en", "ar", "zh"]
        urls = urls or []
        report: dict[str, Any] = {"ok": True, "started": utc_now(), "ingest": {}, "skills": {}, "train": {}, "compact": {}}
        # 1) multi-source ingest (bulk)
        dev = UniversalDevourer(user_agent=self.user_agent)
        try:
            report["ingest"]["wikipedia_bulk"] = dev.devour_wikipedia_bulk(
                topics=topics[:3], languages=languages[:3], per_topic=10,
                on_document=lambda doc: self.learn_text(doc.get("text",""), title=doc.get("title",""), source=doc.get("source","wikipedia"), url=doc.get("url",""), topic=doc.get("topic"), lang_hint=doc.get("lang")),
                learn=True)
        except Exception as exc:
            report["ingest"]["wikipedia_bulk_error"] = str(exc)
        try:
            report["ingest"]["arxiv_bulk"] = dev.devour_arxiv_bulk(
                query=topics[0] if topics else "machine learning", max_results=20,
                on_document=lambda doc: self.learn_text(doc.get("text",""), title=doc.get("title",""), source="arxiv", url=doc.get("url",""), topic=doc.get("topic"), lang_hint="en"),
                learn=True)
        except Exception as exc:
            report["ingest"]["arxiv_bulk_error"] = str(exc)
        # 2) dissect sites
        dissected = []
        for u in urls[:3]:
            try:
                dissected.append(self.dissect_site(u, learn=True, install_skills=True, max_assets=4))
            except Exception as exc:
                dissected.append({"ok": False, "url": u, "error": str(exc)})
        report["ingest"]["dissected"] = [{"url": d.get("url"), "ok": d.get("ok"), "claims": ((d.get("layers") or {}).get("knowledge") or {}).get("claims") if isinstance(d, dict) else None} for d in dissected]

        # 3) Hebbian reinforcement on recent learned concepts, then mass skill harvesting.
        try:
            recent = [n.get("label","") for n in list(self.hg.nodes.values())[-30:] if n.get("kind") in ("concept","entity") and n.get("label")]
            if recent:
                self.hebbian.observe(" ".join(recent[:20]))
        except Exception:
            pass
        try:
            harvested = self.harvest_skills(limit=10, timeout=2.0, max_probes=4, save=False)
            synthesized = list(harvested.get("installed") or [])
            report["skills"] = {
                "ok": bool(harvested.get("ok")),
                "synthesized": synthesized,
                "installed": synthesized,
                "count": len(synthesized),
                "available": harvested.get("available_skills") or [],
                "available_count": int(harvested.get("available_count", 0)),
                "failed": harvested.get("failed") or [],
                "extracted": harvested.get("extracted") or {},
                "homeostasis": harvested.get("homeostasis") or {},
                "harvest": harvested,
            }
        except Exception as exc:
            report["skills"] = {"ok": False, "synthesized": [], "count": 0,
                                "error": f"{type(exc).__name__}: {exc}"}

        # 4) incremental BitNet training
        if int(train_steps) > 0:
            try:
                text = self._learned_text(limit_chars=120_000)
                if text and len(text.strip()) >= 64:
                    tr = self.train_lm(text=text, steps=int(train_steps), batch_size=32, lr=3e-3,
                                       eval_every=max(1, int(train_steps)), seed=123, val_fraction=0.1,
                                       max_bytes=120_000, fresh=False)
                    report["train"] = {"ok": True, "final_loss": tr.get("final_loss"), "steps": int(train_steps)}
                else:
                    report["train"] = {"ok": False, "skipped": "no_text"}
            except Exception as exc:
                report["train"] = {"ok": False, "error": str(exc)}

        # 5) holographic compaction / prune + Hebbian homeostasis
        try:
            pruned = self.hg.prune_low_confidence(min_confidence=0.25, min_weight=1.0)
            try:
                hebbian_homeostasis = self.hebbian.homeostasis()
            except Exception as hb_exc:
                hebbian_homeostasis = {"ok": False, "error": f"{type(hb_exc).__name__}: {hb_exc}"}
            report["compact"] = {
                "ok": True,
                "pruned": pruned,
                "nodes": len(self.hg.nodes),
                "edges": len(self.hg.edges),
                "hebbian_homeostasis": hebbian_homeostasis,
            }
        except Exception as exc:
            report["compact"] = {"ok": False, "error": str(exc)}

        # 6) inductive rule mining (Horn rules) from causal hypergraph
        try:
            mined = self.logic.mine_from_hypergraph(self.hg, min_support=2, max_rules=30)
            report["logic_mining"] = {"ok": True, "mined_rules": mined.get("mined_rules", 0), "derived_facts": mined.get("derived_facts", 0), "total_rules": mined.get("total_rules", len(self.logic.rules))}
        except Exception as exc:
            report["logic_mining"] = {"ok": False, "error": str(exc)}

        # self-verification (bounded)
        try:
            st = self.status()
            report["self_check"] = {"ok": True, "documents": ((st.get("hypergraph") or {}).get("documents")), "nodes": ((st.get("hypergraph") or {}).get("nodes"))}
        except Exception as exc:
            report["self_check"] = {"ok": False, "error": str(exc)}
        report["finished"] = utc_now()
        report["status"] = self.status()
        return report

    def dissect_site(self, url: str, *, learn: bool = True, install_skills: bool = True,
                     max_assets: int = 8) -> dict[str, Any]:
        """Dissect a website into 4 layers and optionally store as blueprint/knowledge."""
        dissector = SiteDissector(timeout=12.0, max_bytes=1_500_000, max_assets=max_assets, allow_private=False,
                                  user_agent=self.user_agent)
        result = dissector.dissect_sync(url)
        if not result.get("ok"):
            return result
        layers = result.get("layers") or {}
        blueprint = result.get("blueprint") or {}
        # store blueprint node
        bp_id = self.hg.add_node("design_blueprint", blueprint.get("url") or url, data={
            "url": blueprint.get("url"),
            "domain": blueprint.get("domain"),
            "design": (layers.get("design") or {}),
            "api": (layers.get("api") or {}),
            "code_summary": (layers.get("code") or {}).get("patterns", [])[:10],
            "knowledge": {"claims": len((layers.get("knowledge") or {}).get("claims") or [])},
            "code_snippets": blueprint.get("code_snippets", []),
            "created": blueprint.get("created"),
            "updated": utc_now(),
        })
        # knowledge layer
        knowledge = layers.get("knowledge") or {}
        claims_added = 0
        if learn and (knowledge.get("text") or ""):
            learn_res = self.learn_text(knowledge.get("text", ""), title=blueprint.get("domain") or url,
                                        source="site_dissection", url=blueprint.get("url") or url,
                                        topic=blueprint.get("domain") or url)
            claims_added = int(learn_res.get("claim_edges") or 0)
        # code layer -> code patterns / skills
        skills_installed = []
        patterns_added = 0
        code = layers.get("code") or {}
        for pat in (code.get("patterns") or [])[:30]:
            p = dict(pat)
            p["source"] = "site_dissection"
            patterns_added += 1
            self.hg.add_node("code_pattern", f"{p.get('language','code')}:{p.get('name','pattern')}:{sha256_hex(str(p)[:200].encode('utf-8',errors='ignore'))[:10]}", data=p)
        if install_skills:
            for sk in (code.get("skills") or [])[:10]:
                code_text = sk.get("code") or ""
                name = sk.get("name") or "skill"
                try:
                    rec = self.skills.install(name, code_text, metadata={"source": "site_dissection", "url": blueprint.get("url")})
                    skills_installed.append(rec.get("name"))
                except Exception:
                    pass
        result["stored"] = {"blueprint_node": bp_id, "claims_added": claims_added, "patterns_added": patterns_added, "skills_installed": skills_installed}
        self.meta["counters"]["dissect_calls"] = int(self.meta["counters"].get("dissect_calls", 0)) + 1
        return result

    def _latest_blueprints(self, limit: int = 3) -> list[dict[str, Any]]:
        blueprints = []
        for node in self.hg.nodes.values():
            if node.get("kind") != "design_blueprint":
                continue
            data = dict(node.get("data") or {})
            data["label"] = node.get("label")
            blueprints.append(data)
        blueprints.sort(key=lambda d: str(d.get("updated") or d.get("created") or ""), reverse=True)
        return blueprints[: max(0, int(limit))]

    def build_project(self, project_type: str = "finance_audit", out_dir: str | Path | None = None, *,
                      name: str | None = None, spec: dict[str, Any] | None = None, save: bool = False,
                      prompt: str | None = None) -> dict[str, Any]:
        target = Path(out_dir) if out_dir else (self.home / "projects" / (project_type or "project"))
        spec2 = dict(spec or {})
        if prompt:
            spec2["prompt"] = str(prompt)
        if "blueprints" not in spec2:
            spec2["blueprints"] = self._latest_blueprints(limit=3)
        report = self.architect.build(project_type=project_type, out_dir=target, name=name, spec=spec2)
        self.meta["counters"]["build_project_calls"] = int(self.meta["counters"].get("build_project_calls", 0)) + 1
        if save:
            report["saved"] = self.save()
        return report


    # ------------------------------------------------------------------ discourse / phase 3
    def observe_style(self, text: str, style: str, lang: str | None = None) -> dict[str, Any]:
        return self.discourse.observe_style(text, style=style, lang=lang)

    def detect_style(self, text: str, lang: str | None = None) -> dict[str, Any]:
        return self.discourse.detect_style(text, lang=lang)

    def bridge_dialects(self, src_lang: str, dst_lang: str, *, min_similarity: float = 0.30,
                        max_pairs: int = 80) -> dict[str, Any]:
        return self.discourse.bridge_dialects(self.hg, self.hebbian, src_lang=src_lang, dst_lang=dst_lang,
                                              min_similarity=min_similarity, max_pairs=max_pairs)

    def write_article(self, topic: str, *, lang: str | None = "auto", style: str = "formal",
                      max_paragraphs: int = 4, limit_claims: int = 6) -> dict[str, Any]:
        return self.discourse.write_article(topic, self.hg, lang=lang, style=style,
                                            max_paragraphs=max_paragraphs, limit_claims=limit_claims)

    def deep_ask(self, question: str, *, save: bool = False) -> dict[str, Any]:
        """System-2 deep reasoning: decompose, evidence, 3 paths, critic, synthesis."""
        from ..reasoning.deep_thinker import System2Thinker
        thinker = System2Thinker(self.hg, self.logic, math_solver=MathSolver(), hebbian=self.hebbian)
        result = thinker.think(question)
        self.meta["counters"]["deep_ask_calls"] = int(self.meta["counters"].get("deep_ask_calls", 0)) + 1
        if save:
            result["saved"] = self.save()
        return result

    def bench(self, rows: int = 4096, cols: int = 4096, iterations: int = 50) -> dict[str, Any]:
        kernel_report = self.kernel.benchmark(rows=int(rows), cols=int(cols), iterations=int(iterations))
        return {
            "kernel": kernel_report,
            "numba": bool(NUMBA_AVAILABLE),
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "bitnet": self.bitnet.stats(),
            "footprint_bytes": dir_size(self.home),
            "limit_bytes": self.limit_bytes,
        }

    def status(self) -> dict[str, Any]:
        used = dir_size(self.home)
        sizes = self._sizes()
        hg_stats = self.hg.stats()
        sklearn = self.skills.stats()
        return {
            "name": APP_NAME,
            "version": VERSION,
            "home": str(self.home),
            "language": self.language.stats(),
            "loaded_from_disk": dict(self.loaded),
            "budget": {
                "used_bytes": used,
                "used_human": human_bytes(used),
                "limit_bytes": self.limit_bytes,
                "limit_human": human_bytes(self.limit_bytes),
                "used_fraction": round(used / max(1, self.limit_bytes), 6),
                "within_budget": used <= self.limit_bytes,
            },
            "files": sizes,
            "hypergraph": hg_stats,
            "hebbian": self.hebbian.stats(),
            "skills": sklearn,
            "bitnet": {**self.bitnet.stats(), "trained": bool(self.bitnet.training_meta)},
            "logic": {
                "facts": len(self.logic.facts),
                "rules": len(self.logic.rules),
                "derived_facts": sum(1 for f in self.logic.facts.values() if f.get("proof") is not None),
            },
            "kernel": {"numba": bool(NUMBA_AVAILABLE), "device": "cpu"},
            "meta": {
                "created": self.meta.get("created"),
                "updated": self.meta.get("updated"),
                "counters": self.meta.get("counters", {}),
                "last_crawl": self.meta.get("last_crawl"),
                "last_train": self.meta.get("last_train"),
            },
        }

    def verify(self) -> dict[str, Any]:
        """Run artifact integrity and invariant checks (round-trips, kernel, sandbox)."""
        checks: list[dict[str, Any]] = []

        def add(name: str, passed: bool, detail: str = "") -> None:
            checks.append({"name": name, "passed": bool(passed), "detail": str(detail)})

        used = dir_size(self.home)
        add("budget_within_limit", used <= self.limit_bytes,
            f"{human_bytes(used)} / {human_bytes(self.limit_bytes)}")

        # Hypergraph serialisation round-trip.
        try:
            blob = self.hg.dumps(level=3)
            clone = CausalHypergraph(hdc=HDC(dim=self.hdc.dim))
            clone.loads(blob)
            ok = len(clone.nodes) == len(self.hg.nodes) and len(clone.edges) == len(self.hg.edges)
            add("hypergraph_roundtrip", ok,
                f"nodes={len(clone.nodes)} edges={len(clone.edges)} blob={human_bytes(len(blob))}")
        except Exception as exc:  # noqa: BLE001
            add("hypergraph_roundtrip", False, f"{type(exc).__name__}: {exc}")

        # Hebbian serialisation round-trip (int8 quantised weights).
        try:
            hb_blob = self.hebbian.dumps(level=3)
            hb_clone = HebbianMemory(dim=self.hebbian.dim, active=self.hebbian.active)
            hb_clone.loads(hb_blob)
            delta = float(np.max(np.abs(hb_clone.weights - self.hebbian.weights))) if self.hebbian.weights.size else 0.0
            ok = (hb_clone.observations == self.hebbian.observations
                  and hb_clone.tokens_seen == self.hebbian.tokens_seen and delta <= 0.01)
            add("hebbian_roundtrip", ok,
                f"observations={hb_clone.observations} max_weight_delta={delta:.5f} blob={human_bytes(len(hb_blob))}")
        except Exception as exc:  # noqa: BLE001
            add("hebbian_roundtrip", False, f"{type(exc).__name__}: {exc}")

        # BitNet serialisation round-trip (bit-exact forward pass).
        try:
            rng = np.random.default_rng(7)
            x = rng.integers(0, 256, size=(4, self.bitnet.config.context), dtype=np.int64)
            logits_a = self.bitnet.forward(x, training=False)
            bn_clone = FractalBitNet.loads(self.bitnet.dumps(level=3))
            logits_b = bn_clone.forward(x, training=False)
            diff = float(np.max(np.abs(logits_a - logits_b)))
            add("bitnet_roundtrip", diff <= 1e-6, f"max_logit_delta={diff:.2e} blob={human_bytes(len(self.bitnet.dumps(level=3)))}")
        except Exception as exc:  # noqa: BLE001
            add("bitnet_roundtrip", False, f"{type(exc).__name__}: {exc}")

        try:
            bn = self.bitnet.stats()
            expected_virtual = 512 * 256 + 512 * 512 + 256 * 512
            ok = (bn["virtual_binary_weights"] == expected_virtual
                  and bn["stored_sign_bits"] == 3 * 64 * 64
                  and bn["fractal_compression_ratio"] == round(expected_virtual / (3 * 64 * 64), 2))
            add("bitnet_topology", ok,
                f"virtual={bn['virtual_binary_weights']} stored_bits={bn['stored_sign_bits']} "
                f"ratio={bn['fractal_compression_ratio']}x")
        except Exception as exc:  # noqa: BLE001
            add("bitnet_topology", False, f"{type(exc).__name__}: {exc}")

        # XNOR-popcount kernel vs exact integer reference through both code paths.
        try:
            rng = np.random.default_rng(11)
            rows, cols = 96, 256
            x_bits = (rng.random((1, cols)) < 0.5)
            w_bits = (rng.random((rows, cols)) < 0.5)
            xp, nbits = pack_bit_rows(x_bits)
            wp, _ = pack_bit_rows(w_bits)
            ref = ((2 * x_bits.astype(np.int32) - 1) @ (2 * w_bits.astype(np.int32) - 1).T)[0].astype(np.float32)
            old = self.kernel.use_numba
            try:
                self.kernel.use_numba = bool(NUMBA_AVAILABLE)
                fast = self.kernel.xnor_gemv(xp[0], wp, nbits)
                self.kernel.use_numba = False
                slow = self.kernel.xnor_gemv(xp[0], wp, nbits)
            finally:
                self.kernel.use_numba = old
            d_fast = float(np.max(np.abs(fast - ref)))
            d_slow = float(np.max(np.abs(slow - ref)))
            add("xnor_kernel_equivalence", d_fast == 0.0 and d_slow == 0.0,
                f"max_abs_diff numba={d_fast} numpy={d_slow} vs exact ±1 reference (cols={cols}, rows={rows})")
        except Exception as exc:  # noqa: BLE001
            add("xnor_kernel_equivalence", False, f"{type(exc).__name__}: {exc}")

        # Sandbox policy and execution.
        try:
            bad = static_check("import os\ndef f(x):\n    return os.getcwd()\n")
            good = static_check("def f(x):\n    return x + 1\n")
            add("sandbox_static_policy", bool(bad) and not good, f"rejected_bad={bool(bad)} allowed_good={not good}")
        except Exception as exc:  # noqa: BLE001
            add("sandbox_static_policy", False, f"{type(exc).__name__}: {exc}")
        try:
            rep = self.sandbox.run("def probe(x):\n    return x * 3\n", "probe", [{"args": [14]}], repeat=1)
            val = rep["results"][0].get("value") if rep.get("results") else None
            add("sandbox_execution", bool(rep.get("ok")) and val == 42, f"value={val!r}")
        except Exception as exc:  # noqa: BLE001
            add("sandbox_execution", False, f"{type(exc).__name__}: {exc}")

        # Installed skills integrity.
        try:
            bad_skills: list[str] = []
            records = self.skills.list()
            for rec in records:
                code = self.skills.load_code(rec["name"]) or ""
                if static_check(code) or f"def {rec['name']}(" not in code:
                    bad_skills.append(rec["name"])
            add("skills_integrity", not bad_skills,
                f"skills={len(records)} invalid={bad_skills}")
        except Exception as exc:  # noqa: BLE001
            add("skills_integrity", False, f"{type(exc).__name__}: {exc}")

        return {
            "passed": all(c["passed"] for c in checks),
            "checks": checks,
            "verified_at": utc_now(),
            "counts": {
                "documents": int(self.hg.stats()["documents"]),
                "claims": int(self.hg.stats()["claims"]),
                "skills": len(self.skills.list()),
                "hebbian_observations": int(self.hebbian.observations),
                "bitnet_trained": bool(self.bitnet.training_meta),
            },
        }
