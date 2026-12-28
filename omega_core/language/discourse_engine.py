"""Discourse/style engine: dialect fingerprinting, dialect bridge, long-form composition.

Built on top of UniversalLanguageLearner + CausalHypergraph + HebbianMemory.
All signals are statistical/learned from observed text (no external LLM weights).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from ..memory.text import normalize_space
from ..utils import utc_now
from .universal_learner import UniversalLanguageLearner, split_sentences_ml, _CHUNK_RE

_AR_DIAC = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def _char_ngrams(text: str, n: int = 3, limit: int = 2000) -> Counter:
    t = _AR_DIAC.sub("", (text or "").lower())
    t = re.sub(r"\s+", " ", t).strip()
    out: Counter = Counter()
    if len(t) < n:
        return out
    for i in range(len(t) - n + 1):
        out[t[i:i + n]] += 1
        if sum(out.values()) >= limit:
            break
    return out


def _style_features(text: str) -> Counter:
    feats: Counter = Counter()
    toks = [t.lower() for t in _CHUNK_RE.findall(_AR_DIAC.sub("", (text or "").lower())) if t]
    for t in toks[:800]:
        feats[f"tok:{t}"] += 1
        if len(t) >= 3:
            feats[f"pre:{t[:2]}"] += 1
            feats[f"suf:{t[-2:]}"] += 1
    feats.update({f"ng:{k}": v for k, v in _char_ngrams(text, 3).items()})
    if "؟" in (text or ""):
        feats["cue:ar_q"] += 1
    if "?" in (text or ""):
        feats["cue:lat_q"] += 1
    if "!" in (text or ""):
        feats["cue:excl"] += 1
    return feats


def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) | set(b)
    dot = sum(float(a.get(k, 0)) * float(b.get(k, 0)) for k in keys)
    na = math.sqrt(sum(float(v) * float(v) for v in a.values()))
    nb = math.sqrt(sum(float(v) * float(v) for v in b.values()))
    if na <= 0 or nb <= 0:
        return 0.0
    return dot / (na * nb)


def _rootish(word: str) -> str:
    w = _AR_DIAC.sub("", (word or "").lower())
    w = re.sub(r"^[وفبالكستملندأييهة]+", "", w)
    w = re.sub(r"[هةيواكنتم]+$", "", w)
    return w if len(w) >= 2 else _AR_DIAC.sub("", (word or "").lower())


class DiscourseEngine:
    def __init__(self, learner: UniversalLanguageLearner):
        self.learner = learner
        self.style_profiles: dict[str, Counter] = {}
        self.style_counts: Counter = Counter()
        self.updated = utc_now()

    def observe_style(self, text: str, style: str, lang: str | None = None) -> dict[str, Any]:
        style = (style or "formal").strip().lower()
        feats = _style_features(text)
        prof = self.style_profiles.setdefault(style, Counter())
        prof.update(feats)
        if len(prof) > 6000:
            self.style_profiles[style] = Counter(dict(prof.most_common(4000)))
            prof = self.style_profiles[style]
        self.style_counts[style] += 1
        self.learner.observe_document(text, lang=lang, topic=style)
        self.updated = utc_now()
        return {"ok": True, "style": style, "features": sum(feats.values()), "profile_size": len(prof)}

    def detect_style(self, text: str, lang: str | None = None) -> dict[str, Any]:
        feats = _style_features(text)
        scores = []
        for style, prof in self.style_profiles.items():
            scores.append({"style": style, "score": round(_cosine(feats, prof), 4)})
        scores.sort(key=lambda x: -x["score"])
        best = scores[0] if scores else {"style": "formal", "score": 0.0}
        if not self.style_profiles:
            best = {"style": "formal", "score": 0.0}
        return {"style": best["style"], "confidence": best["score"], "scores": scores}

    def bridge_dialects(self, hg: Any, hebbian: Any, src_lang: str, dst_lang: str,
                        min_similarity: float = 0.30, min_shared_root: int = 2,
                        max_pairs: int = 80) -> dict[str, Any]:
        src = self.learner.languages.get(src_lang)
        dst = self.learner.languages.get(dst_lang)
        if not src or not dst:
            return {"ok": False, "reason": "missing_language", "src": src_lang, "dst": dst_lang, "links": 0}
        src_vecs = src.get("word_vectors", {})
        dst_vecs = dst.get("word_vectors", {})
        links = 0
        tried = 0
        dst_by_root: dict[str, list[str]] = {}
        for w in list(dst_vecs.keys())[:800]:
            dst_by_root.setdefault(_rootish(w), []).append(w)
        for w, vec in list(src_vecs.items())[:500]:
            r = _rootish(w)
            cands = list(dst_by_root.get(r, []))
            if not cands:
                for dw in list(dst_vecs.keys())[:120]:
                    if len(set(w) & set(dw)) >= min_shared_root and abs(len(w) - len(dw)) <= 3:
                        cands.append(dw)
            best = None
            best_score = -1.0
            for dw in cands[:40]:
                dv = dst_vecs.get(dw)
                if dv is None:
                    continue
                sim = float(self.learner.hdc.similarity(vec, dv))
                root_bonus = 0.08 if _rootish(dw) == r and len(r) >= min_shared_root else 0.0
                score = sim + root_bonus
                tried += 1
                if score > best_score:
                    best_score = score
                    best = dw
            if best and best_score >= min_similarity:
                self.learner._set_link((src_lang, w), (dst_lang, best), float(max(0.0, min(0.99, best_score))))
                self.learner._record_alignment_edge(hg, hebbian, src_lang, w, dst_lang, best, float(max(0.0, min(0.99, best_score))))
                links += 1
                if links >= max_pairs:
                    break
        return {"ok": True, "src": src_lang, "dst": dst_lang, "links": links, "tried": tried}

    def _pick_connectors(self, lang: str, style: str) -> dict[str, str]:
        entry = self.learner.languages.get(lang, {})
        lead = (entry.get("connectors", {}).get("lead") or Counter())
        def top(counter: Counter, default: str) -> str:
            return counter.most_common(1)[0][0] if counter else default
        if style == "egyptian":
            return {"intro": top(lead, "بص"), "add": top(lead, "وكمان"), "cause": "عشان", "conclude": "في الآخر"}
        if style == "technical":
            return {"intro": "Overview:", "add": "Additionally", "cause": "Therefore", "conclude": "Conclusion:"}
        return {"intro": top(lead, "في البداية"), "add": top(lead, "كما"), "cause": "لذلك", "conclude": "في الختام"}

    def write_article(self, topic: str, hg: Any, *, lang: str = "ar", style: str = "formal",
                      max_paragraphs: int = 4, limit_claims: int = 6) -> dict[str, Any]:
        topic = normalize_space(topic)
        style = (style or "formal").strip().lower()
        lang = (lang or "ar").strip().lower()
        claims = []
        try:
            claims = hg.search_claims(topic, limit=limit_claims)
        except Exception:
            claims = []
        chains = []
        for c in claims[:2]:
            subj = c.get("subject")
            if subj:
                try:
                    chains.extend(hg.causal_closure(subj, max_depth=3, min_confidence=0.0, causal_only=True)[:4])
                except Exception:
                    pass
        seen = set()
        uniq_claims = []
        for c in claims:
            k = (c.get("subject"), c.get("relation"), c.get("object"))
            if k in seen:
                continue
            seen.add(k)
            uniq_claims.append(c)

        connectors = self._pick_connectors(lang, style)
        paragraphs: list[str] = []
        intro_bits = [f"{connectors['intro']} {topic}."]
        if uniq_claims:
            c0 = uniq_claims[0]
            composed = self.learner.compose(c0.get("subject", ""), c0.get("relation", ""), c0.get("object", ""), lang=lang)
            intro_bits.append(composed.get("text") if composed and composed.get("text") else (c0.get("sentence") or c0.get("statement") or ""))
        paragraphs.append(" ".join([b for b in intro_bits if b]).strip())

        body_claims = uniq_claims[1:1 + max(1, max_paragraphs - 2)]
        for i, c in enumerate(body_claims, 1):
            sent = c.get("sentence") or c.get("statement") or ""
            composed = self.learner.compose(c.get("subject", ""), c.get("relation", ""), c.get("object", ""), lang=lang)
            line = composed.get("text") if composed and composed.get("text") else sent
            para = f"{connectors['add']}، {line}" if lang.startswith("ar") else f"{connectors['add']}, {line}"
            if i - 1 < len(chains):
                ch = chains[i - 1]
                para2 = f"{connectors['cause']} {ch.get('subject', '')} {ch.get('relation', '')} {ch.get('object', '')}".strip()
                para = para + " " + para2 + "."
            paragraphs.append(para.strip())

        # conclusion must match requested language
        is_ar = lang.startswith("ar") or bool(re.search(r"[\u0600-\u06FF]", topic))
        if style == "egyptian" and is_ar:
            conclusion = f"{connectors['conclude']} ??????? ?? ????? ?????? ???? ???? ?? ?? ?????."
        elif is_ar:
            conclusion = f"{connectors['conclude']}? {topic} ????? ???? ????? ??????? ??? ???? ?? ?????? ????????."
        elif lang.startswith("zh"):
            conclusion = f"{connectors['conclude']} {topic} ???????????"
        else:
            conclusion = f"{connectors['conclude']} {topic} is linked to multiple learned factors."
        paragraphs.append(conclusion)

        # clean broken/truncated sentence fragments
        cleaned = []
        for para in paragraphs:
            para = normalize_space(para)
            if not para:
                continue
            para = re.sub(r"[\s,;:\-]+$", "", para).strip()
            if para and para[-1] not in ".!???":
                if len(para.split()) >= 3:
                    para = para + "."
            cleaned.append(para)
        paragraphs = cleaned
        text = "\n\n".join([p for p in paragraphs if p])
        return {
            "ok": True,
            "topic": topic,
            "style": style,
            "language": lang,
            "paragraphs": [p for p in paragraphs if p],
            "text": text,
            "claims_used": len(uniq_claims),
            "chains_used": len(chains),
            "verification_kind": "bounded_synthesis_from_learned_claims",
        }

    def stats(self) -> dict[str, Any]:
        return {"styles": dict(self.style_counts), "profiles": {k: len(v) for k, v in self.style_profiles.items()}, "updated": self.updated}
