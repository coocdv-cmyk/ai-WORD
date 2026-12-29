"""Discourse/style engine: dialect fingerprinting, dialect bridge, long-form composition.

Built on top of UniversalLanguageLearner + CausalHypergraph + HebbianMemory.
All signals are statistical/learned from observed text (no external LLM weights).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

from ..memory.text import normalize_space, relation_display
from ..utils import utc_now
from .universal_learner import UniversalLanguageLearner, split_sentences_ml, _CHUNK_RE

_AR_DIAC = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_INVALID_PARTS = {"none", "null", "undefined", "nil", "nan"}
_DANGLING_LINK_RE = re.compile(
    r"^(?:(?:therefore|thus|hence|consequently|so|additionally|moreover|furthermore|"
    r"however|meanwhile|also|as\s+a\s+result|in\s+addition|besides|then)\b[\s,;:\-]*)"
    r"(?:(?:[\w'-]+)\s+){0,3}?"
    r"(?:increases?|decreases?|reduces?|supports?|causes?|enables?|prevents?|"
    r"improves?|worsens?|affects?|requires?|leads?|produces?|results?|yields?|"
    r"triggers?|creates?|drives?|contributes?|helps?|harms?|damages?|changes?|"
    r"provides?|shows?|indicates?|suggests?|means?|implies?|follows?|occurs?|"
    r"happens?)"
    r"(?:\s+(?:the|a|an|this|that|these|those))?\s*[.!?;,:]*$",
    re.IGNORECASE,
)


def _valid_triple_part(value: Any, min_chars: int = 3) -> bool:
    if value is None:
        return False
    text = normalize_space(str(value)).strip()
    if not text or text.lower() in _INVALID_PARTS or len(text) < min_chars:
        return False
    return any(ch.isalnum() for ch in text)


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

    @staticmethod
    def _script_profile(text: str) -> dict[str, int]:
        latin = len(re.findall(r"[A-Za-z]", text or ""))
        arabic = len(re.findall(r"[\u0600-\u06FF]", text or ""))
        cjk = len(re.findall(r"[\u4E00-\u9FFF]", text or ""))
        return {"latin": latin, "arabic": arabic, "cjk": cjk}

    def _language_matches(self, text: str, lang: str) -> bool:
        t = normalize_space(text)
        if not t:
            return False
        p = self._script_profile(t)
        total = p["latin"] + p["arabic"] + p["cjk"]
        if total == 0:
            return True
        lang = (lang or "en").lower()
        if lang.startswith("ar"):
            # Arabic article: reject if latin dominates or text is mostly foreign script noise
            return p["arabic"] >= max(2, p["latin"]) and p["cjk"] == 0
        if lang.startswith("zh"):
            return p["cjk"] >= max(1, p["latin"], p["arabic"])
        # default latin languages (en/fr/de/etc.): reject if Arabic/CJK dominates
        return p["latin"] >= max(2, p["arabic"] + p["cjk"])

    def _filter_text_for_lang(self, text: str, lang: str) -> str:
        t = normalize_space(text)
        if not t:
            return ""
        lang = (lang or "en").lower()
        # keep only sentences/chunks that match requested language script
        parts = re.split(r"(?<=[\.!\?\u061F\u3002])\s+|\n+", t)
        kept: list[str] = []
        for part in parts:
            part = normalize_space(part)
            if not part:
                continue
            if self._language_matches(part, lang):
                # also strip mixed-script stray tokens
                if lang.startswith("en") or lang.startswith("fr") or lang.startswith("de") or lang.startswith("es"):
                    part = re.sub(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\u4E00-\u9FFF]+", " ", part)
                elif lang.startswith("ar"):
                    # remove latin runs that look like foreign injected words (keep digits/symbols)
                    part = re.sub(r"[A-Za-z]{2,}", " ", part)
                elif lang.startswith("zh"):
                    part = re.sub(r"[\u0600-\u06FF]+", " ", part)
                    part = re.sub(r"[A-Za-z]{3,}", " ", part)
                part = normalize_space(part)
                if part:
                    kept.append(part)
        out = " ".join(kept).strip()
        return out

    def _detect_lang(self, text: str, fallback: str = "en") -> str:
        t = str(text or "")
        # script-based fast detection (topic-first)
        arabic = len(re.findall(r"[\u0600-\u06FF]", t))
        latin = len(re.findall(r"[A-Za-z]", t))
        cjk = len(re.findall(r"[\u4E00-\u9FFF]", t))
        if arabic > 0 and arabic >= latin:
            return "ar"
        if cjk > 0 and cjk >= latin:
            return "zh"
        if latin > 0:
            return "en"
        # fallback to learner
        try:
            guess = self.learner.guess_language(t) if t.strip() else None
            if guess and guess.get("lang") and float(guess.get("confidence") or 0.0) >= 0.2:
                return str(guess["lang"]).lower()
        except Exception:
            pass
        return fallback

    @staticmethod
    def _is_dangling_link(text: str) -> bool:
        """True for connector + transitive verb clauses with no explicit object."""
        t = normalize_space(text or "")
        if not t:
            return False
        return bool(_DANGLING_LINK_RE.match(t))

    def _strip_dangling_links(self, text: str, lang: str | None = None) -> str:
        """Remove dangling discourse clauses such as 'Therefore increases.'."""
        t = normalize_space(text or "")
        if not t:
            return ""
        parts = [p.strip() for p in re.split(r"(?<=[.!?\u061F\u3002])\s+|\n+", t) if p.strip()]
        kept: list[str] = []
        for part in parts:
            if self._is_dangling_link(part):
                continue
            if self._is_dangling_link(part.rstrip(".!? ")):
                continue
            # Also trim a dangling trailing fragment after a separator.
            for sep in (",", ";", ":"):
                if sep in part:
                    head, tail = part.rsplit(sep, 1)
                    if tail.strip() and self._is_dangling_link(tail.strip()):
                        part = head.strip() + (part[-1] if part[-1] in ".!?" else ".")
                        break
            if part:
                kept.append(part)
        return normalize_space(" ".join(kept))

    @staticmethod
    def _chain_sentence(ch: Any, connector: str) -> str:
        """Build a valid causal sentence from a causal_closure record."""
        if not isinstance(ch, dict):
            return ""
        subject = ch.get("subject")
        relation = ch.get("relation")
        obj = ch.get("object")
        path = ch.get("path")
        if isinstance(path, list) and len(path) >= 3:
            if not _valid_triple_part(subject):
                subject = path[0]
            if not _valid_triple_part(obj):
                obj = path[-1]
        if not (_valid_triple_part(subject) and _valid_triple_part(relation) and _valid_triple_part(obj)):
            return ""
        subject = normalize_space(str(subject))
        relation = str(relation).strip().lower().replace(" ", "_")
        obj = normalize_space(str(obj))
        if subject.lower() == obj.lower():
            return ""
        return f"{connector} {subject} {relation_display(relation)} {obj}"

    @staticmethod
    def _paragraph_similarity(a: str, b: str) -> float:
        na = normalize_space(a).lower()
        nb = normalize_space(b).lower()
        if not na or not nb:
            return 0.0
        if na == nb:
            return 1.0
        ta = set(re.findall(r"\w+", na, flags=re.UNICODE))
        tb = set(re.findall(r"\w+", nb, flags=re.UNICODE))
        if not ta or not tb:
            return 0.0
        jaccard = len(ta & tb) / float(len(ta | tb))
        seq = SequenceMatcher(None, na, nb).ratio()
        return max(jaccard, seq)

    def _dedupe_paragraphs(self, paragraphs: list[str], threshold: float = 0.8) -> list[str]:
        kept: list[str] = []
        for para in paragraphs:
            para = normalize_space(para)
            if not para:
                continue
            if any(self._paragraph_similarity(para, prev) >= float(threshold) for prev in kept):
                continue
            kept.append(para)
        return kept

    def write_article(self, topic: str, hg: Any, *, lang: str | None = "auto", style: str = "formal",
                      max_paragraphs: int = 4, limit_claims: int = 6) -> dict[str, Any]:
        topic = normalize_space(topic)
        style = (style or "formal").strip().lower()
        lang_norm = (lang or "auto").strip().lower()
        if lang_norm in {"", "auto", "detect", "auto-detect"}:
            lang_norm = self._detect_lang(topic, fallback="en")
        lang = lang_norm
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
        intro_topic = self._filter_text_for_lang(topic, lang) or topic
        intro_bits = [f"{connectors['intro']} {intro_topic}."]
        if uniq_claims:
            c0 = uniq_claims[0]
            if not (_valid_triple_part(c0.get("subject")) and _valid_triple_part(c0.get("relation"))
                    and _valid_triple_part(c0.get("object"))):
                c0 = None
            if c0:
                composed = self.learner.compose(c0.get("subject", ""), c0.get("relation", ""), c0.get("object", ""), lang=lang)
                raw = composed.get("text") if composed and composed.get("text") else (c0.get("sentence") or c0.get("statement") or "")
                line = self._filter_text_for_lang(raw, lang)
                line = self._strip_dangling_links(line, lang)
                if line and not self._is_dangling_link(line):
                    intro_bits.append(line)
        paragraphs.append(" ".join([b for b in intro_bits if b]).strip())

        body_claims = uniq_claims[1:1 + max(1, max_paragraphs - 2)]
        for i, c in enumerate(body_claims, 1):
            if not (_valid_triple_part(c.get("subject")) and _valid_triple_part(c.get("relation"))
                    and _valid_triple_part(c.get("object"))):
                continue
            sent = c.get("sentence") or c.get("statement") or ""
            composed = self.learner.compose(c.get("subject", ""), c.get("relation", ""), c.get("object", ""), lang=lang)
            line = composed.get("text") if composed and composed.get("text") else sent
            line = self._filter_text_for_lang(line, lang)
            line = self._strip_dangling_links(line, lang)
            if not line:
                continue
            para = f"{connectors['add']}? {line}" if lang.startswith("ar") else f"{connectors['add']}, {line}"
            if i - 1 < len(chains):
                ch = chains[i - 1]
                para2 = self._chain_sentence(ch, connectors["cause"])
                para2 = self._filter_text_for_lang(para2, lang)
                para2 = self._strip_dangling_links(para2, lang).rstrip(". ")
                if para2 and not self._is_dangling_link(para2):
                    para = para + " " + para2 + "."
            para = self._strip_dangling_links(para, lang)
            if para:
                paragraphs.append(para.strip())

        # conclusion must match requested language 100%
        is_ar = lang.startswith("ar")
        is_zh = lang.startswith("zh")
        safe_topic = self._filter_text_for_lang(topic, lang) or (topic if not (is_ar or is_zh) else "")
        if not safe_topic:
            # fallback: keep topic only if script matches, else generic label
            if is_ar and self._language_matches(topic, "ar"):
                safe_topic = topic
            elif is_zh and self._language_matches(topic, "zh"):
                safe_topic = topic
            elif (not is_ar and not is_zh) and self._language_matches(topic, lang):
                safe_topic = topic
            else:
                safe_topic = "??? ???????" if is_ar else ("????" if is_zh else "This topic")
        if style == "egyptian" and is_ar:
            conclusion = f"{connectors['conclude']} ??????? ?? ??? ????? ???? ?????? ??? ???? ???? ????."
        elif is_ar:
            conclusion = f"{connectors['conclude']}? {safe_topic} ????? ????? ??????? ????? ???? ??? ??????? ????????? ???????? ??."
        elif is_zh:
            conclusion = f"{connectors['conclude']} {safe_topic} ????????????"
        else:
            conclusion = f"{connectors['conclude']} {safe_topic} is linked to multiple learned factors."
        conclusion = self._filter_text_for_lang(conclusion, lang) or conclusion
        paragraphs.append(conclusion)

        # clean broken/truncated sentence fragments
        cleaned = []
        for para in paragraphs:
            para = normalize_space(para)
            if not para:
                continue
            para = re.sub(r"[\s,;:\-]+$", "", para).strip()
            if para and para[-1] not in ".!??":
                if len(para.split()) >= 3 or lang.startswith("zh"):
                    para = para + ("?" if lang.startswith("zh") else ".")
            # final language purity guard
            para = self._filter_text_for_lang(para, lang) or para
            para = self._strip_dangling_links(para, lang)
            if para and self._language_matches(para, lang):
                cleaned.append(para)
        cleaned = self._dedupe_paragraphs(cleaned)
        # ensure at least intro+conclusion
        if not cleaned:
            cleaned = [conclusion]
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
