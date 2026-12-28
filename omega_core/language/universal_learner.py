"""Zero-hardcoded-grammar universal language acquisition.

Three cooperating, statistics-only mechanisms learn any human or programming
language from raw text without a dictionary, a hand-written grammar or any
pre-trained language-model weights:

1. :class:`EntropySegmenter` -- information-theoretic morphological
   segmentation.  Word boundaries in scripts without spaces are discovered by
   unigram word discovery over substrings that pass *branching entropy* tests
   on both sides (left/right context entropy), solved per chunk with Viterbi
   dynamic programming.  Productive prefixes/suffixes in spaced languages are
   discovered from recurring affixes over distinct vocabulary chunks.
2. Cross-lingual alignment -- every word receives a 4096-bit HDC context
   signature (bundled context tokens plus structural position/topic codes).
   Documents paired by topic (or explicit pairing) are aligned by mutual-best
   HDC similarity with a margin test; aligned pairs become ``equivalent_to``
   lexeme edges inside the causal hypergraph and are reinforced in Hebbian
   memory.  Transitive translation follows those links (BFS, depth <= 2).
3. :class:`MarkovBitNetComposer` -- a self-learned Markov/word-class grammar
   per language guides a beam search that orders semantic graph payload
   (subject, relation, object, plus learned connectors) into a grammatical
   sentence.  An optional byte-level FractalBitNet contributes a bounded
   tie-breaking score.

Nothing here claims human-level language understanding: segmentation quality
tracks corpus frequency, alignment is a similarity heuristic that can produce
false friends, and composition is a Markov/class rearrangement of graph
triples guided by observed sentence statistics ("bounded verification").
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..memory.hdc import HDC
from ..memory.text import STOPWORDS, normalize_space
from ..utils import atomic_write_bytes, b64d, b64e, utc_now, zstd_compress, zstd_decompress

MAGIC = b"OMLG1"

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?؟۔。！？])\s*|\n+")
_CHUNK_RE = re.compile(r"[^\W_]+", re.UNICODE)
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")

_UNSPACED_FAMILIES = {"han", "kana", "thai", "lao", "myanmar", "khmer"}
_UNSPACED_LANGS = {"zh", "ja", "th", "lo", "my", "km"}
_SCRIPT_TO_LANG = {
    "arabic": "ar", "latin": "en", "cyrillic": "ru", "hebrew": "he", "greek": "el",
    "devanagari": "hi", "bengali": "bn", "thai": "th", "hangul": "ko",
    "japanese_kana": "ja", "cjk": "zh",
}
_DECL_PUNCT = ".!۔。"
_QUESTION_PUNCT = "?？؟"


# --------------------------------------------------------------------------- helpers
def split_sentences_ml(text: str, max_sentences: int = 4000) -> list[str]:
    """Sentence split tolerant of Latin, Arabic and CJK punctuation."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    for piece in _SENT_SPLIT_RE.split(text):
        s = normalize_space(piece)
        if len(s) < 2:
            continue
        out.append(s)
        if len(out) >= max_sentences:
            break
    return out


def script_family(ch: str) -> str:
    """Unicode range based script family for a single character."""
    cp = ord(ch)
    if 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF:
        return "kana"
    if 0x3400 <= cp <= 0x4DBF or 0x4E00 <= cp <= 0x9FFF or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x2FA1F:
        return "han"
    if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
        return "hangul"
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF:
        return "arabic"
    if 0x0590 <= cp <= 0x05FF:
        return "hebrew"
    if 0x0370 <= cp <= 0x03FF or 0x1F00 <= cp <= 0x1FFF:
        return "greek"
    if 0x0400 <= cp <= 0x04FF or 0x0500 <= cp <= 0x052F:
        return "cyrillic"
    if 0x0900 <= cp <= 0x097F:
        return "devanagari"
    if 0x0980 <= cp <= 0x09FF:
        return "bengali"
    if 0x0E00 <= cp <= 0x0E7F:
        return "thai"
    if 0x0E80 <= cp <= 0x0EFF:
        return "lao"
    if 0x1000 <= cp <= 0x109F:
        return "myanmar"
    if 0x1780 <= cp <= 0x17FF:
        return "khmer"
    if (0x0041 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
        return "latin"
    return "other"


def text_families(text: str) -> Counter:
    """Count alpha characters per script family."""
    fam: Counter = Counter()
    for ch in text or "":
        if ch.isalpha():
            fam[script_family(ch)] += 1
    return fam


def script_guess_language(text: str) -> str:
    """Map the dominant script of a text to a coarse language code."""
    fam = text_families(text)
    if not fam:
        return ""
    if fam.get("kana", 0) >= max(2, 0.1 * sum(fam.values())):
        # Japanese mixes kana with han; any meaningful kana share wins.
        if fam.get("kana", 0) + fam.get("han", 0) >= 0.5 * sum(fam.values()):
            return "ja"
    dominant = max(fam, key=fam.get)
    if dominant == "han" and fam.get("kana", 0) > 0:
        return "ja"
    return _SCRIPT_TO_LANG.get(dominant, "")


def _shannon_entropy(counter: Counter) -> float:
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for v in counter.values():
        if v:
            p = v / total
            h -= p * math.log(p)
    return h


def _isfinite(x: float) -> bool:
    return x == x and x not in (float("inf"), float("-inf"))


# --------------------------------------------------------------------------- 1. segmentation
class EntropySegmenter:
    """Information-theoretic word/affix segmentation with no dictionary.

    Spaced scripts: whole chunks are words; recurring prefixes/suffixes are
    discovered by counting affix pieces over distinct vocabulary words.

    Unspaced scripts (han, kana, thai, ...): every substring of length <= 6 is
    counted with its left and right neighbour distributions.  A substring is a
    candidate word when it recurs and the Shannon entropy of *both* neighbour
    distributions reaches ``min_branch`` (branching entropy).  Per chunk the
    best segmentation is the Viterbi path maximising the unigram log-probability
    of known pieces (unknown single characters pay a fixed penalty).
    """

    def __init__(self, max_piece: int = 6, max_vocab: int = 8000,
                 min_freq: int = 2, min_branch: float = 0.2):
        self.max_piece = int(max_piece)
        self.max_vocab = int(max_vocab)
        self.min_freq = int(min_freq)
        self.min_branch = float(min_branch)
        self.docs = 0
        self.chars = 0
        self.chunk_counts: Counter = Counter()
        self.count: Counter = Counter()
        self.left: dict[str, Counter] = {}
        self.right: dict[str, Counter] = {}
        self.family_stats: dict[str, list[int]] = {}
        self.script_spaced: dict[str, bool] = {}
        self.vocab: dict[str, int] = {}
        self.total_vocab: int = 0
        self.affixes: dict[str, dict[str, int]] = {"prefixes": {}, "suffixes": {}}
        self._raw_cap = 120_000
        self._dirty = False
        self._segment_cache: dict[str, list[str]] = {}
        self._cache_limit = 20_000

    # ------------------------------------------------------------------ learning
    def is_family_spaced(self, family: str) -> bool:
        if family in ("numeric", "other", ""):
            return True
        return family not in _UNSPACED_FAMILIES

    @staticmethod
    def _chunk_family(chunk: str) -> str:
        for ch in chunk:
            if ch.isalpha():
                return script_family(ch)
        return "numeric"

    def _trim_raw(self) -> None:
        cap = self._raw_cap
        if len(self.count) > cap:
            keep = {k for k, _ in self.count.most_common(cap // 2)}
            self.count = Counter({k: self.count[k] for k in keep})
            self.left = {k: v for k, v in self.left.items() if k in keep}
            self.right = {k: v for k, v in self.right.items() if k in keep}
        if len(self.chunk_counts) > cap:
            self.chunk_counts = Counter(dict(self.chunk_counts.most_common(cap // 2)))

    def observe(self, text: str) -> None:
        text = (text or "").replace("\r\n", "\n")
        if not text.strip():
            return
        self.docs += 1
        self.chars += len(text)
        for m in _CHUNK_RE.finditer(text):
            chunk = m.group(0).lower()
            if not chunk:
                continue
            fam = self._chunk_family(chunk)
            if fam == "numeric":
                continue
            fs = self.family_stats.setdefault(fam, [0, 0])
            fs[0] += 1
            fs[1] += len(chunk)
            if self.is_family_spaced(fam):
                self.chunk_counts[chunk] += 1
            else:
                # Unspaced script: count every bounded substring with its neighbours.
                n = len(chunk)
                if n > 400:
                    chunk = chunk[:400]
                    n = 400
                max_n = self.max_piece
                for i in range(n):
                    upto = min(max_n, n - i)
                    for length in range(1, upto + 1):
                        s = chunk[i:i + length]
                        self.count[s] += 1
                        lc = chunk[i - 1] if i > 0 else "^"
                        rc = chunk[i + length] if i + length < n else "$"
                        left = self.left.get(s)
                        if left is None:
                            self.left[s] = Counter({lc: 1})
                        else:
                            left[lc] += 1
                        right = self.right.get(s)
                        if right is None:
                            self.right[s] = Counter({rc: 1})
                        else:
                            right[rc] += 1
            if len(self.count) + len(self.chunk_counts) > self._raw_cap * 2:
                self._trim_raw()
        self._dirty = True

    def finalize(self) -> dict[str, Any]:
        """Recompute vocabulary, script spacing and affixes from observed data."""
        for fam, (chunks, chars) in self.family_stats.items():
            if fam in ("numeric", "other", "") or chunks < 2:
                continue
            self.script_spaced[fam] = self.is_family_spaced(fam)
        new_vocab: dict[str, int] = dict(self.vocab)
        added = 0

        # 1) Whole chunks of spaced scripts are word candidates.
        for chunk, f in self.chunk_counts.items():
            if self._chunk_family(chunk) in _UNSPACED_FAMILIES:
                continue
            prev = new_vocab.get(chunk, 0)
            if f > prev:
                new_vocab[chunk] = int(f)
                if prev == 0:
                    added += 1

        # 2) Unspaced substrings passing branching-entropy tests, plus every single character.
        for s, f in self.count.items():
            ls = len(s)
            if ls == 1:
                prev = new_vocab.get(s, 0)
                if f > prev:
                    new_vocab[s] = int(f)
                    if prev == 0:
                        added += 1
                continue
            if ls > self.max_piece or f < self.min_freq:
                continue
            if self._chunk_family(s) not in _UNSPACED_FAMILIES:
                continue
            lc = self.left.get(s)
            rc = self.right.get(s)
            if lc is None or rc is None:
                continue
            left_ok = _shannon_entropy(lc) >= self.min_branch
            right_ok = _shannon_entropy(rc) >= self.min_branch
            # Accept when both boundaries are variable, or when repetition is strong and at least one boundary varies.
            if not ((left_ok and right_ok) or (f >= 4 and (left_ok or right_ok))):
                continue
            prev = new_vocab.get(s, 0)
            if f > prev:
                new_vocab[s] = int(f)
                if prev == 0:
                    added += 1

        if len(new_vocab) > self.max_vocab:
            singles = {k: v for k, v in new_vocab.items() if len(k) == 1}
            rest = sorted(((k, v) for k, v in new_vocab.items() if len(k) > 1),
                          key=lambda kv: (-kv[1], kv[0]))
            budget = max(0, self.max_vocab - len(singles))
            kept = dict(singles)
            for k, v in rest[:budget]:
                kept[k] = v
            new_vocab = kept

        self.vocab = new_vocab
        self.total_vocab = int(sum(new_vocab.values())) or 1
        self._segment_cache.clear()
        self.affixes = self._discover_affixes()
        self._dirty = False
        return {
            "vocab": len(self.vocab), "added": added, "total": self.total_vocab,
            "script_spaced": dict(self.script_spaced), "affixes": self.affixes,
        }

    def _discover_affixes(self) -> dict[str, dict[str, int]]:
        """Find productive prefixes/suffixes shared by >= 3 distinct words."""
        words = [w for w in self.vocab if len(w) >= 3 and any(ch.isalpha() for ch in w)]
        pref: dict[str, set[str]] = {}
        suff: dict[str, set[str]] = {}
        for w in words[:8000]:
            for k in (1, 2, 3):
                if len(w) > k + 1:
                    pref.setdefault(w[:k], set()).add(w)
                    suff.setdefault(w[-k:], set()).add(w)

        def top(table: dict[str, set[str]]) -> dict[str, int]:
            items = [(k, len(v)) for k, v in table.items() if len(v) >= 3 and (len(k) > 1 or len(v) >= 4)]
            items.sort(key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
            return {k: n for k, n in items[:36]}

        return {"prefixes": top(pref), "suffixes": top(suff)}

    def analyze_word(self, word: str) -> dict[str, Any]:
        """Split a known word into learned prefix + root + suffix (when present)."""
        w = (word or "").lower()
        prefix = ""
        suffix = ""
        known = w in self.vocab
        if known:
            pref = self.affixes.get("prefixes", {})
            suff = self.affixes.get("suffixes", {})
            for k in (3, 2, 1):
                if len(w) - k >= 2 and w[:k] in pref:
                    prefix = w[:k]
                    break
            for k in (3, 2, 1):
                if len(w) - k - len(prefix) >= 2 and w[-k:] in suff:
                    suffix = w[-k:]
                    break
        end = len(w) - len(suffix) if suffix else len(w)
        root = w[len(prefix): end] if known else w
        return {"word": w, "known": known, "prefix": prefix, "root": root, "suffix": suffix}

    # ------------------------------------------------------------------ segmentation
    def _viterbi(self, chunk: str) -> list[str]:
        n = len(chunk)
        if n <= 1:
            return [chunk] if chunk else []
        vocab = self.vocab
        total = float(self.total_vocab or 1)
        neg_inf = -1e18
        unk = -12.0
        best = [neg_inf] * (n + 1)
        back = [0] * (n + 1)
        best[0] = 0.0
        for i in range(1, n + 1):
            bs = neg_inf
            bj = i - 1
            for length in range(1, min(self.max_piece, i) + 1):
                s = chunk[i - length:i]
                prev = best[i - length]
                if prev <= neg_inf / 2:
                    continue
                f = vocab.get(s)
                if f:
                    sc = prev + math.log(f / total)
                elif length == 1:
                    sc = prev + unk
                else:
                    continue
                if sc > bs:
                    bs = sc
                    bj = i - length
            best[i] = bs
            back[i] = bj
        out: list[str] = []
        i = n
        while i > 0:
            j = back[i]
            out.append(chunk[j:i])
            i = j
        out.reverse()
        return out

    def tokenize(self, text: str) -> list[str]:
        """Segment text into words using the learned vocabulary (works with no spaces)."""
        if not text:
            return []
        text = _DIACRITICS_RE.sub("", text)
        out: list[str] = []
        for m in _CHUNK_RE.finditer(text):
            chunk = m.group(0).lower()
            if not chunk:
                continue
            fam = self._chunk_family(chunk)
            if fam in _UNSPACED_FAMILIES and not self.script_spaced.get(fam, False):
                cached = self._segment_cache.get(chunk)
                if cached is None:
                    cached = self._viterbi(chunk)
                    if len(self._segment_cache) < self._cache_limit:
                        self._segment_cache[chunk] = list(cached)
                out.extend(cached)
            else:
                out.append(chunk)
        return out

    # ------------------------------------------------------------------ io
    def stats(self) -> dict[str, Any]:
        return {
            "docs": self.docs,
            "chars": self.chars,
            "vocab": len(self.vocab),
            "script_spaced": dict(self.script_spaced),
            "affixes": {
                "prefixes": len(self.affixes.get("prefixes", {})),
                "suffixes": len(self.affixes.get("suffixes", {})),
            },
            "families": {k: int(v[0]) for k, v in self.family_stats.items()},
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab": dict(self.vocab),
            "script_spaced": dict(self.script_spaced),
            "affixes": self.affixes,
            "docs": self.docs,
            "chars": self.chars,
            "family_stats": {k: [int(v[0]), int(v[1])] for k, v in self.family_stats.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EntropySegmenter":
        data = data or {}
        seg = cls()
        seg.vocab = {str(k): int(v) for k, v in (data.get("vocab") or {}).items()}
        seg.total_vocab = int(sum(seg.vocab.values())) or 1
        seg.script_spaced = {str(k): bool(v) for k, v in (data.get("script_spaced") or {}).items()}
        aff = data.get("affixes") or {}
        seg.affixes = {
            "prefixes": {str(k): int(v) for k, v in (aff.get("prefixes") or {}).items()},
            "suffixes": {str(k): int(v) for k, v in (aff.get("suffixes") or {}).items()},
        }
        seg.docs = int(data.get("docs", 0))
        seg.chars = int(data.get("chars", 0))
        seg.family_stats = {
            str(k): [int(v[0]), int(v[1])] for k, v in (data.get("family_stats") or {}).items()
        }
        return seg


# --------------------------------------------------------------------------- 2. grammar
_SLOT_TRIM = " \t\r\n.,;:!?؟۔。！？«»\"'()[]{}"


def _clean_slot(text: str) -> str:
    return normalize_space(str(text or "")).strip(_SLOT_TRIM)


def _token_features(token: str, left: list[tuple[str, int]], right: list[tuple[str, int]]) -> np.ndarray:
    """32-dimensional signed-hash distributional features for a word."""
    dim = 32
    v = np.zeros(dim, dtype=np.float64)

    def add(key: str, weight: float) -> None:
        h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) else -1.0
        v[idx] += sign * weight

    for rank, (nb, _cnt) in enumerate(left[:5]):
        add("L:" + nb, 1.0 / (1.0 + rank))
    for rank, (nb, _cnt) in enumerate(right[:5]):
        add("R:" + nb, 1.0 / (1.0 + rank))
    alpha = next((c for c in token if c.isalpha()), "a")
    add("len:" + str(min(10, len(token))), 0.6)
    add("script:" + script_family(alpha), 0.6)
    add("digit:" + str(token.isdigit()), 0.8)
    if token.isalpha() and len(token) >= 3:
        add("pre2:" + token[:2], 0.8)
        add("suf2:" + token[-2:], 0.8)
    norm = float(np.linalg.norm(v))
    if norm > 0:
        v /= norm
    return v


class GrammarModel:
    """Self-learned Markov grammar with distributional word classes.

    Tracks token unigrams, token bigrams (with ``^``/``$`` boundary markers),
    sentence-final punctuation and top neighbour contexts.  A lightweight
    k-means over 32-dimensional distributional features clusters words into
    syntactic classes; the class bigram model smooths unseen word pairs.
    """

    def __init__(self, max_unigram: int = 6000, max_bigram: int = 16000, ctx_keep: int = 4000):
        self.unigram: Counter = Counter()
        self.bigram: Counter = Counter()
        self.row_totals: dict[str, int] = {}
        self.start: Counter = Counter()
        self.end: Counter = Counter()
        self.punct: Counter = Counter()
        self.decl_punct: Counter = Counter()
        self.left_ctx: dict[str, Counter] = {}
        self.right_ctx: dict[str, Counter] = {}
        self.sentences = 0
        self.tokens = 0
        self.class_of: dict[str, int] = {}
        self.n_classes = 0
        self.class_unigram: Counter = Counter()
        self.class_bigram: Counter = Counter()
        self.class_row_totals: dict[int, int] = {}
        self.classes_ready = False
        self._dirty = 0
        self._max_unigram = int(max_unigram)
        self._max_bigram = int(max_bigram)
        self._ctx_keep = int(ctx_keep)

    # ------------------------------------------------------------------ learning
    def observe_sentence(self, tokens: Iterable[str], punct: str = "") -> None:
        toks = [str(t) for t in tokens if t]
        if not toks:
            return
        self.sentences += 1
        self.tokens += len(toks)
        self._dirty += 1
        for t in toks:
            self.unigram[t] += 1
        self.start[toks[0]] += 1
        prev = "^"
        for t in toks:
            self.bigram[(prev, t)] += 1
            self.row_totals[prev] = self.row_totals.get(prev, 0) + 1
            prev = t
        last = toks[-1]
        self.bigram[(last, "$")] += 1
        self.row_totals[last] = self.row_totals.get(last, 0) + 1
        self.end[last] += 1
        n = len(toks)
        for i, t in enumerate(toks):
            if i > 0:
                lc = self.left_ctx.get(t)
                if lc is None:
                    self.left_ctx[t] = Counter({toks[i - 1]: 1})
                else:
                    lc[toks[i - 1]] += 1
            if i + 1 < n:
                rc = self.right_ctx.get(t)
                if rc is None:
                    self.right_ctx[t] = Counter({toks[i + 1]: 1})
                else:
                    rc[toks[i + 1]] += 1
        if punct:
            self.punct[punct] += 1
        self._maybe_trim()

    def note_decl_punct(self, ch: str) -> None:
        if ch and ch in _DECL_PUNCT:
            self.decl_punct[ch] += 1

    def _maybe_trim(self) -> None:
        if len(self.unigram) > self._max_unigram * 2 or len(self.bigram) > self._max_bigram * 2:
            self.unigram = Counter(dict(self.unigram.most_common(self._max_unigram)))
            keep = set(self.unigram)
            big = [(k, v) for k, v in self.bigram.items() if k[0] in keep and k[1] in keep]
            big.sort(key=lambda kv: -kv[1])
            self.bigram = Counter(dict(big[: self._max_bigram]))
            self.row_totals = {}
            for (a, _b), v in self.bigram.items():
                self.row_totals[a] = self.row_totals.get(a, 0) + v
            self.left_ctx = {t: c for t, c in self.left_ctx.items() if t in keep}
            self.right_ctx = {t: c for t, c in self.right_ctx.items() if t in keep}
            self.start = Counter({t: c for t, c in self.start.items() if t in keep})
            self.end = Counter({t: c for t, c in self.end.items() if t in keep})
            self._dirty = 999

    def _cls(self, tok: str) -> int:
        if tok == "^":
            return -1
        if tok == "$":
            return -2
        return int(self.class_of.get(tok, -3))

    def fit_classes(self, force: bool = False) -> bool:
        """Cluster words into distributional classes and fit class bigrams."""
        if self.classes_ready and not force and self._dirty < 25:
            return False
        toks = [t for t, _ in self.unigram.most_common(600)]
        if len(toks) < 4:
            return False
        feats = []
        for t in toks:
            left = self.left_ctx.get(t, Counter()).most_common(5)
            right = self.right_ctx.get(t, Counter()).most_common(5)
            feats.append(_token_features(t, left, right))
        X = np.stack(feats)
        n = len(toks)
        k = min(n, max(2, min(10, int(math.sqrt(n)))))
        rng = np.random.default_rng(20261228)
        centers = [X[int(rng.integers(0, n))]]
        for _ in range(1, k):
            d2 = np.min([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0)
            total = float(d2.sum())
            if total <= 1e-12:
                centers.append(X[int(rng.integers(0, n))])
            else:
                centers.append(X[int(rng.choice(n, p=d2 / total))])
        C = np.stack(centers)
        assign = np.full(n, -1, dtype=np.int64)
        for _ in range(8):
            dists = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            new_assign = np.argmin(dists, axis=1)
            if np.array_equal(new_assign, assign):
                break
            assign = new_assign
            for j in range(k):
                members = X[assign == j]
                if len(members):
                    C[j] = members.mean(axis=0)
        self.class_of = {t: int(c) for t, c in zip(toks, assign)}
        self.n_classes = int(k)
        self._rebuild_class_counts()
        self.classes_ready = True
        self._dirty = 0
        return True

    def _rebuild_class_counts(self) -> None:
        self.class_unigram = Counter()
        for t, f in self.unigram.items():
            c = self.class_of.get(t)
            if c is not None:
                self.class_unigram[c] += f
        self.class_bigram = Counter()
        self.class_row_totals = {}
        for (a, b), f in self.bigram.items():
            ca, cb = self._cls(a), self._cls(b)
            self.class_bigram[(ca, cb)] += f
            self.class_row_totals[ca] = self.class_row_totals.get(ca, 0) + f

    # ------------------------------------------------------------------ scoring
    def score_tokens(self, tokens: list[str]) -> float:
        """Mean log-likelihood of a token sequence under unigram/bigram/class models."""
        toks = [t for t in tokens if t]
        if not toks:
            return -1e9
        V = len(self.unigram) + 1.0
        tok_total = float(self.tokens) + 0.05 * V
        uni_sum = 0.0
        for t in toks:
            uni_sum += math.log((self.unigram.get(t, 0) + 0.05) / tok_total)
        uni = uni_sum / len(toks)
        seq = ["^"] + toks + ["$"]
        bi_sum = 0.0
        for a, b in zip(seq[:-1], seq[1:]):
            denom = float(self.row_totals.get(a, 0)) + 0.1 * (V + 1.0)
            bi_sum += math.log((self.bigram.get((a, b), 0) + 0.1) / denom)
        bigram = bi_sum / max(1, len(seq) - 1)
        if self.classes_ready:
            cseq = [self._cls(t) for t in toks]
            cseq = [-1] + cseq + [-2]
            smooth = 0.05 * (self.n_classes + 3.0)
            cl_sum = 0.0
            for a, b in zip(cseq[:-1], cseq[1:]):
                denom = float(self.class_row_totals.get(a, 0)) + smooth
                cl_sum += math.log((self.class_bigram.get((a, b), 0) + 0.05) / denom)
            class_score = cl_sum / max(1, len(cseq) - 1)
            return 0.55 * bigram + 0.30 * class_score + 0.15 * uni
        return 0.85 * bigram + 0.15 * uni

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        keep_u = dict(self.unigram.most_common(self._max_unigram))
        keep_set = set(keep_u) | {"^", "$"}
        big = [(k, v) for k, v in self.bigram.items() if k[0] in keep_set and k[1] in keep_set]
        big.sort(key=lambda kv: -kv[1])
        big = big[: self._max_bigram]
        ctx_tokens = {t for t, _ in self.unigram.most_common(self._ctx_keep)}
        left = {t: dict(self.left_ctx[t].most_common(4)) for t in ctx_tokens if t in self.left_ctx}
        right = {t: dict(self.right_ctx[t].most_common(4)) for t in ctx_tokens if t in self.right_ctx}
        return {
            "sentences": self.sentences,
            "tokens": self.tokens,
            "unigram": keep_u,
            "bigram": {f"{a}\u0001{b}": int(v) for (a, b), v in big},
            "row_totals": {str(k): int(v) for k, v in self.row_totals.items()},
            "start": dict(self.start.most_common(200)),
            "end": dict(self.end.most_common(200)),
            "punct": dict(self.punct),
            "decl_punct": dict(self.decl_punct),
            "left_ctx": left,
            "right_ctx": right,
            "class_of": dict(self.class_of),
            "n_classes": self.n_classes,
            "classes_ready": self.classes_ready,
            "class_unigram": {str(k): int(v) for k, v in self.class_unigram.items()},
            "class_bigram": {f"{a}|{b}": int(v) for (a, b), v in self.class_bigram.items()},
            "class_row_totals": {str(k): int(v) for k, v in self.class_row_totals.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GrammarModel":
        data = data or {}
        g = cls()
        g.sentences = int(data.get("sentences", 0))
        g.tokens = int(data.get("tokens", 0))
        g.unigram = Counter({str(k): int(v) for k, v in (data.get("unigram") or {}).items()})
        g.bigram = Counter()
        for key, v in (data.get("bigram") or {}).items():
            a, sep, b = str(key).partition("\u0001")
            if sep and b:
                g.bigram[(a, b)] = int(v)
        g.row_totals = {str(k): int(v) for k, v in (data.get("row_totals") or {}).items()}
        g.start = Counter({str(k): int(v) for k, v in (data.get("start") or {}).items()})
        g.end = Counter({str(k): int(v) for k, v in (data.get("end") or {}).items()})
        g.punct = Counter({str(k): int(v) for k, v in (data.get("punct") or {}).items()})
        g.decl_punct = Counter({str(k): int(v) for k, v in (data.get("decl_punct") or {}).items()})
        g.left_ctx = {
            str(t): Counter({str(k): int(v) for k, v in d.items()})
            for t, d in (data.get("left_ctx") or {}).items()
        }
        g.right_ctx = {
            str(t): Counter({str(k): int(v) for k, v in d.items()})
            for t, d in (data.get("right_ctx") or {}).items()
        }
        g.class_of = {str(k): int(v) for k, v in (data.get("class_of") or {}).items()}
        g.n_classes = int(data.get("n_classes", 0))
        g.classes_ready = bool(data.get("classes_ready", False))
        g.class_unigram = Counter({int(k): int(v) for k, v in (data.get("class_unigram") or {}).items()})
        g.class_bigram = Counter()
        for key, v in (data.get("class_bigram") or {}).items():
            a, sep, b = str(key).partition("|")
            if sep:
                try:
                    g.class_bigram[(int(a), int(b))] = int(v)
                except ValueError:
                    pass
        g.class_row_totals = {int(k): int(v) for k, v in (data.get("class_row_totals") or {}).items()}
        return g

    def stats(self) -> dict[str, Any]:
        return {
            "sentences": self.sentences,
            "tokens": self.tokens,
            "unigram": len(self.unigram),
            "bigram": len(self.bigram),
            "classes": self.n_classes if self.classes_ready else 0,
            "decl_punct": dict(self.decl_punct),
        }


def bitnet_byte_score(text: str, bitnet: Any, max_bytes: int = 256) -> float | None:
    """Mean byte log-probability of ``text`` under a trained FractalBitNet.

    Returns ``None`` when the network is untrained (random weights carry no
    linguistic signal and are never allowed to steer composition).
    """
    if bitnet is None or not getattr(bitnet, "training_meta", None):
        return None
    try:
        raw = (text or "").encode("utf-8")
        if not raw:
            return None
        raw = raw[: int(max_bytes)]
        ctx = int(bitnet.config.context)
        n = len(raw)
        padded = np.zeros(n + ctx, dtype=np.int64)
        padded[ctx:] = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
        idx = np.arange(ctx, dtype=np.int64)[None, :] + np.arange(n, dtype=np.int64)[:, None]
        inputs = padded[idx]
        targets = padded[ctx: ctx + n]
        logits = bitnet.forward(inputs, training=False).astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        nll = -log_probs[np.arange(n), targets]
        value = float(-np.mean(nll))
        return value if _isfinite(value) else None
    except Exception:  # noqa: BLE001 - a broken LM must never break composition
        return None


class MarkovBitNetComposer:
    """Graph-guided Markov compositor: orders S/R/O slots into a sentence.

    All 6 slot permutations x optional learned lead/trail connectors are scored
    by the target language's learned grammar (mean log-likelihood), plus an
    empirical order bonus and a bounded byte-LM tie-breaker when a trained
    FractalBitNet is supplied.
    """

    _CONNECTOR_PENALTY = 1.5
    _BITNET_WEIGHT = 0.2
    _DEFAULT_PRIOR = {"SRO": 0.30, "RSO": 0.20, "SOR": 0.12}

    def __init__(self, bitnet_weight: float | None = None):
        if bitnet_weight is not None:
            self._BITNET_WEIGHT = float(bitnet_weight)

    def compose(self, grammar: GrammarModel, subject: str, relation: str, obj: str, *,
                language: str = "en", spaced: bool = True, order_counts: dict | None = None,
                connectors: dict | None = None, relation_surface: str | None = None,
                decl_punct: str | None = None, bitnet: Any = None,
                tokenizer: Any = None, top_k: int = 3) -> dict[str, Any] | None:
        def tok_fn(s: str) -> list[str]:
            if tokenizer is not None:
                return [t for t in tokenizer(s) if t]
            return [t for t in _CHUNK_RE.findall(str(s).lower()) if t]

        subj_s = _clean_slot(subject)
        rel_src = relation_surface if (relation_surface and str(relation_surface).strip()) else str(relation or "").replace("_", " ")
        rel_s = _clean_slot(rel_src)
        obj_s = _clean_slot(obj)
        if not subj_s or not obj_s:
            return None
        slots = {"S": tok_fn(subj_s), "R": tok_fn(rel_s), "O": tok_fn(obj_s)}
        if not slots["S"] or not slots["O"]:
            return None

        order_counts = dict(order_counts or {})
        learned_orders = {
            k: int(v) for k, v in order_counts.items()
            if k in ("SRO", "SOR", "RSO", "ROS", "OSR", "ORS") and int(v) > 0
        }
        connectors = connectors or {}
        lead_raw = connectors.get("lead") or {}
        trail_raw = connectors.get("trail") or {}
        lead_cands: list[str | None] = [None] + [
            str(t) for t, c in Counter(lead_raw).most_common(2) if int(c) >= 2 and str(t).strip()
        ]
        trail_cands: list[str | None] = [None] + [
            str(t) for t, c in Counter(trail_raw).most_common(2) if int(c) >= 2 and str(t).strip()
        ]
        if decl_punct is not None and str(decl_punct) in _DECL_PUNCT:
            punct = str(decl_punct)
        else:
            punct = "." if spaced else "。"
        sep = " " if spaced else ""

        scored: list[dict[str, Any]] = []
        for order in itertools.permutations("SRO"):
            order_key = "".join(order)
            if learned_orders:
                order_bonus = 0.6 * math.log1p(learned_orders.get(order_key, 0))
                if order_key not in learned_orders:
                    order_bonus -= 0.35
            else:
                order_bonus = float(self._DEFAULT_PRIOR.get(order_key, 0.0))
            base_tokens: list[str] = []
            for slot in order:
                base_tokens.extend(slots[slot])
            for lead in lead_cands:
                for trail in trail_cands:
                    toks = list(base_tokens)
                    if lead:
                        toks = (tok_fn(lead) or [lead]) + toks
                    if trail:
                        toks = toks + (tok_fn(trail) or [trail])
                    gscore = float(grammar.score_tokens(toks))
                    text = sep.join(toks) + punct
                    penalty = (self._CONNECTOR_PENALTY if lead else 0.0) + (self._CONNECTOR_PENALTY if trail else 0.0)
                    scored.append({
                        "order": order_key,
                        "tokens": toks,
                        "text": text,
                        "grammar_score": round(gscore, 5),
                        "order_bonus": round(order_bonus, 4),
                        "connector_tokens": [c for c in (lead, trail) if c],
                        "score": float(gscore + order_bonus - penalty),
                    })
        if not scored:
            return None

        scored.sort(key=lambda c: -c["score"])
        shortlist = scored[: max(6, int(top_k) * 2)]
        ranked: list[dict[str, Any]] = []
        for cand in shortlist:
            bn = bitnet_byte_score(cand["text"], bitnet) if bitnet is not None else None
            total = cand["score"] + (self._BITNET_WEIGHT * bn if bn is not None else 0.0)
            entry = dict(cand)
            entry["bitnet_score"] = round(bn, 5) if bn is not None else None
            entry["score"] = round(float(total), 5)
            ranked.append(entry)
        ranked.sort(key=lambda c: -c["score"])
        chosen = ranked[0]
        return {
            "text": chosen["text"],
            "tokens": chosen["tokens"],
            "order": chosen["order"],
            "language": language,
            "grammar_score": float(chosen["grammar_score"]),
            "bitnet_score": chosen.get("bitnet_score"),
            "score": float(chosen["score"]),
            "connector_tokens": chosen.get("connector_tokens", []),
            "candidates": ranked[: max(1, int(top_k))],
        }



def _bundle_many(vecs: list[np.ndarray]) -> np.ndarray:
    """Bundle several uint64 HDC vectors by majority vote (equal weight)."""
    if not vecs:
        raise ValueError("empty bundle")
    if len(vecs) == 1:
        return np.asarray(vecs[0], dtype=np.uint64).copy()
    stack = np.stack([np.asarray(v, dtype=np.uint64) for v in vecs], axis=0)
    bits = np.unpackbits(stack.view(np.uint8), axis=1, bitorder="little")
    scores = bits.sum(axis=0, dtype=np.int32)
    out_bits = (scores * 2) >= len(vecs)
    packed = np.packbits(out_bits.astype(np.uint8), bitorder="little")
    return packed.view(np.uint64).astype(np.uint64, copy=True)

# --------------------------------------------------------------------------- 3. learner
class UniversalLanguageLearner:
    """Learn any language from raw text and align languages by shared context.

    State is purely statistical: no dictionary, no hand-written grammar rules,
    no pre-trained weights.  It composes with :class:`CausalHypergraph` (lexeme
    nodes / equivalent_to edges) and :class:`HebbianMemory` (cross-lingual
    association reinforcement).
    """

    def __init__(self, hdc: HDC | None = None, dim: int = 4096, topic_capacity: int = 48,
                 max_vectors_per_lang: int = 1200, max_links: int = 6000,
                 max_vocab_per_lang: int = 8000):
        self.hdc = hdc or HDC(dim=int(dim))
        self.dim = int(self.hdc.dim)
        self.topic_capacity = int(topic_capacity)
        self.max_vectors_per_lang = int(max_vectors_per_lang)
        self.max_links = int(max_links)
        self.max_vocab_per_lang = int(max_vocab_per_lang)
        self.languages: dict[str, dict[str, Any]] = {}
        self.topic_sigs: dict[tuple[str, str], dict[str, Any]] = {}
        self._topic_order: list[tuple[str, str]] = []
        self.links: dict[tuple[str, str], dict[tuple[str, str], float]] = {}
        self._pair_scores: dict[tuple[str, str, str, str], float] = {}
        self.aligned_pairs = 0
        self.total_docs = 0
        self.updated = utc_now()

    # ------------------------------------------------------------------ language state
    def _entry(self, lang: str) -> dict[str, Any]:
        lang = (lang or "").strip().lower() or "und"
        entry = self.languages.get(lang)
        if entry is not None:
            return entry
        entry = {
            "lang": lang,
            "docs": 0,
            "sentences": 0,
            "tokens": 0,
            "chars": 0,
            "spaced": lang not in _UNSPACED_LANGS,
            "script": "",
            "script_families": Counter(),
            "word_counts": Counter(),
            "word_vectors": {},
            "grammar": GrammarModel(),
            "segmenter": EntropySegmenter(max_vocab=self.max_vocab_per_lang),
            "relation_surfaces": {},   # rel -> Counter(surface)
            "order_counts": Counter(),
            "connectors": {"lead": Counter(), "trail": Counter()},
            "decl_punct": Counter(),
        }
        self.languages[lang] = entry
        return entry

    def _resolve_lang(self, text: str, hint: str | None = None) -> str:
        if hint:
            h = str(hint).strip().lower()
            if h:
                return h
        guess = script_guess_language(text or "")
        if guess and guess in self.languages:
            return guess
        # Coverage-based resolution against known language models.
        raw = [t.lower() for t in _CHUNK_RE.findall(_DIACRITICS_RE.sub("", (text or "").lower())) if t]
        if not raw:
            return guess or ""
        # For unspaced scripts, chunk-level matching is weak; use char n-grams fallback via guess.
        best_lang = ""
        best_cov = 0.0
        for lang, entry in self.languages.items():
            wc: Counter = entry.get("word_counts", Counter())
            vocab = entry.get("segmenter").vocab if entry.get("segmenter") is not None else {}
            if not wc and not vocab:
                continue
            hits = 0
            total = 0
            for t in raw:
                total += 1
                if t in wc or t in vocab:
                    hits += 1
            cov = hits / max(1, total)
            if cov > best_cov:
                best_cov = cov
                best_lang = lang
        if best_cov >= 0.25:
            return best_lang
        return guess or best_lang or ""

    def _dominant_family(self, entry: dict[str, Any]) -> str:
        fams: Counter = entry.get("script_families", Counter())
        if not fams:
            return ""
        return max(fams, key=fams.get)

    def _refresh_spacing(self, entry: dict[str, Any]) -> None:
        fam = self._dominant_family(entry)
        if fam:
            entry["script"] = fam
        seg: EntropySegmenter = entry["segmenter"]
        spaced_map = seg.script_spaced
        if fam and fam in spaced_map:
            entry["spaced"] = bool(spaced_map[fam])
        elif fam:
            entry["spaced"] = fam not in _UNSPACED_FAMILIES
        else:
            entry["spaced"] = entry["lang"] not in _UNSPACED_LANGS

    def _tokenize(self, entry: dict[str, Any], text: str) -> list[str]:
        seg: EntropySegmenter = entry["segmenter"]
        toks = seg.tokenize(text)
        if toks:
            return toks
        return [t.lower() for t in _CHUNK_RE.findall(_DIACRITICS_RE.sub("", (text or "").lower())) if t]

    @staticmethod
    def _is_alignable_word(word: str) -> bool:
        if not word:
            return False
        if word in STOPWORDS:
            return False
        if word.isdigit():
            return False
        letters = [ch for ch in word if ch.isalpha()]
        if not letters:
            return len(word) >= 2
        # Keep CJK single chars, but require length >=2 for alphabetic scripts.
        if any(_CJK_CHAR_RE.match(ch) for ch in letters):
            return True
        return len(word) >= 2

    def _word_vector(self, tokens: list[str], index: int, topic: str | None) -> np.ndarray:
        parts: list[np.ndarray] = []
        weights: list[float] = []
        n = len(tokens)
        center = tokens[index]
        for d in range(-4, 5):
            if d == 0:
                continue
            j = index + d
            if 0 <= j < n:
                parts.append(self.hdc.vector("tok:" + tokens[j]))
                weights.append(1.0 / math.sqrt(abs(d)))
        # Relative position bucket.
        b = min(3, int(4 * index / max(1, n)))
        parts.append(self.hdc.vector(f"rp:{b}"))
        weights.append(0.7)
        if topic:
            parts.append(self.hdc.vector("topic:" + str(topic).lower()))
            weights.append(0.5)
        # A tiny identity anchor stabilizes very short contexts.
        parts.append(self.hdc.vector("id:" + center))
        weights.append(0.15)
        return self.hdc.bundle(parts, weights)

    @staticmethod
    def _merge_vectors(old: np.ndarray, new: np.ndarray, old_weight: float = 1.0, new_weight: float = 1.0) -> np.ndarray:
        # Majority bundle approximated by weighted bundle of two vectors.
        ow = max(1, int(round(old_weight)))
        nw = max(1, int(round(new_weight)))
        if ow == 1 and nw == 1:
            return _bundle_many([old, new])
        vecs = [old] * min(ow, 4) + [new] * min(nw, 4)
        return _bundle_many(vecs)

    def _trim_word_vectors(self, entry: dict[str, Any]) -> None:
        wv: dict[str, np.ndarray] = entry["word_vectors"]
        limit = self.max_vectors_per_lang
        if len(wv) <= limit:
            return
        wc: Counter = entry["word_counts"]
        keep = {w for w, _ in wc.most_common(limit)}
        # preserve any very frequent/short CJK chars if missed
        for w in list(wv.keys()):
            if w in keep:
                continue
            if len(keep) >= limit:
                del wv[w]
        if len(wv) > limit:
            for w in list(wv.keys())[limit:]:
                wv.pop(w, None)

    def _update_topic_sig(self, topic: str, lang: str, word: str, vec: np.ndarray) -> None:
        key = (str(topic).lower(), lang)
        sig = self.topic_sigs.get(key)
        if sig is None:
            sig = {"vectors": {}, "counts": Counter()}
            self.topic_sigs[key] = sig
            self._topic_order.append(key)
            while len(self._topic_order) > self.topic_capacity:
                old = self._topic_order.pop(0)
                if old != key:
                    self.topic_sigs.pop(old, None)
        counts: Counter = sig["counts"]
        vecs: dict[str, np.ndarray] = sig["vectors"]
        if word in vecs:
            vecs[word] = _bundle_many([vecs[word], vec])
            counts[word] += 1
        else:
            if len(vecs) >= 240:
                # drop least frequent
                victim = min(vecs.keys(), key=lambda w: (counts.get(w, 0), len(w), w))
                vecs.pop(victim, None)
                counts.pop(victim, None)
            vecs[word] = vec.copy()
            counts[word] += 1

    # ------------------------------------------------------------------ alignment
    def _alignment_candidates(self, entry: dict[str, Any], limit: int = 350) -> list[str]:
        wc: Counter = entry["word_counts"]
        out: list[str] = []
        for w, _ in wc.most_common(limit * 2):
            if self._is_alignable_word(w):
                out.append(w)
                if len(out) >= limit:
                    break
        if len(out) < limit:
            for w in entry["word_vectors"].keys():
                if w in out:
                    continue
                if self._is_alignable_word(w):
                    out.append(w)
                    if len(out) >= limit:
                        break
        return out

    def _sim_matrix(self, A: list[np.ndarray], B: list[np.ndarray]) -> np.ndarray:
        # A: n x words uint64, B: m x words uint64
        n, m = len(A), len(B)
        if n == 0 or m == 0:
            return np.zeros((n, m), dtype=np.float32)
        a = np.stack(A, axis=0)
        b = np.stack(B, axis=0)
        # XOR then popcount; vectorized over rows of B in chunks to bound memory.
        out = np.empty((n, m), dtype=np.float32)
        dim = float(self.dim)
        for i in range(n):
            x = np.bitwise_xor(a[i:i + 1], b)
            if hasattr(np, "bitwise_count"):
                pc = np.bitwise_count(x).sum(axis=1, dtype=np.uint32)
            else:
                # fallback: unpackbits
                pc = np.unpackbits(x.view(np.uint8), axis=1).sum(axis=1)
            out[i] = 1.0 - 2.0 * pc.astype(np.float32) / dim
        return out

    def _link_score(self, a: tuple[str, str], b: tuple[str, str]) -> float:
        return float(self.links.get(a, {}).get(b, 0.0))

    def _set_link(self, a: tuple[str, str], b: tuple[str, str], score: float) -> bool:
        score = float(score)
        if score <= 0:
            return False
        la = self.links.setdefault(a, {})
        lb = self.links.setdefault(b, {})
        prev = la.get(b, 0.0)
        if score <= prev:
            return False
        la[b] = score
        lb[a] = score
        # prune per-node weak links
        self._prune_node_links(a)
        self._prune_node_links(b)
        self._prune_total_links()
        return True

    def _prune_node_links(self, node: tuple[str, str], keep: int = 24) -> None:
        nbrs = self.links.get(node)
        if not nbrs or len(nbrs) <= keep:
            return
        items = sorted(nbrs.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:keep]
        new = dict(items)
        dropped = [k for k in nbrs.keys() if k not in new]
        self.links[node] = new
        for other in dropped:
            on = self.links.get(other)
            if on:
                on.pop(node, None)
                if not on:
                    self.links.pop(other, None)

    def _prune_total_links(self) -> None:
        # approximate total unique undirected links
        total = sum(len(v) for v in self.links.values()) // 2
        if total <= self.max_links:
            return
        # collect weakest
        seen: set[tuple[tuple[str, str], tuple[str, str]]] = set()
        edges: list[tuple[float, tuple[str, str], tuple[str, str]]] = []
        for a, nbrs in self.links.items():
            for b, sc in nbrs.items():
                key = (a, b) if a <= b else (b, a)
                if key in seen:
                    continue
                seen.add(key)
                edges.append((float(sc), key[0], key[1]))
        edges.sort(key=lambda x: (x[0], x[1], x[2]))
        to_drop = max(0, len(edges) - self.max_links)
        for sc, a, b in edges[:to_drop]:
            na = self.links.get(a)
            if na:
                na.pop(b, None)
                if not na:
                    self.links.pop(a, None)
            nb = self.links.get(b)
            if nb:
                nb.pop(a, None)
                if not nb:
                    self.links.pop(b, None)
            self._pair_scores.pop((a[0], a[1], b[0], b[1]), None)
            self._pair_scores.pop((b[0], b[1], a[0], a[1]), None)

    def _pair_key(self, lang_a: str, wa: str, lang_b: str, wb: str) -> tuple[str, str, str, str]:
        a = (lang_a, wa)
        b = (lang_b, wb)
        if a <= b:
            return (a[0], a[1], b[0], b[1])
        return (b[0], b[1], a[0], a[1])

    def _record_lexeme(self, hg: Any, lang: str, word: str) -> str | None:
        if hg is None or not word:
            return None
        node_id = "lex_" + hashlib.sha1(f"{lang}|{word}".encode("utf-8")).hexdigest()[:16]
        try:
            return hg.add_node("lexeme", word, data={"lang": lang, "word": word}, node_id=node_id, merge=True)
        except Exception:
            return None

    def _record_alignment_edge(self, hg: Any, hebbian: Any, lang_a: str, wa: str, lang_b: str, wb: str, score: float) -> bool:
        key = self._pair_key(lang_a, wa, lang_b, wb)
        prev = float(self._pair_scores.get(key, 0.0))
        improved = score > prev + 1e-6
        if improved:
            self._pair_scores[key] = score
            if prev == 0.0:
                self.aligned_pairs += 1
        # Add/strengthen graph edge when new or meaningfully improved.
        if hg is not None and (prev == 0.0 or score >= prev + 0.02):
            na = self._record_lexeme(hg, key[0], key[1])
            nb = self._record_lexeme(hg, key[2], key[3])
            if na and nb:
                try:
                    hg.add_hyperedge([na], "equivalent_to", [nb], weight=1.0,
                                     confidence=float(min(0.99, max(0.0, score))),
                                     evidence={"source": "alignment", "lang_a": key[0], "word_a": key[1],
                                               "lang_b": key[2], "word_b": key[3], "similarity": round(score, 4)},
                                     merge=True)
                    # also add reverse? equivalent_to is symmetric by storage canonicalization, but
                    # hypergraph edge identity is directional by source/target tuple; keep canonical only.
                except Exception:
                    pass
        if hebbian is not None and (prev == 0.0 or score >= prev + 0.03):
            try:
                hebbian.observe([wa, wb], weight=1.0 + 2.0 * float(score))
            except Exception:
                pass
        return prev == 0.0

    def _observe_sentence(self, entry: dict[str, Any], sent: str, topic: str | None) -> list[str]:
        toks = self._tokenize(entry, sent)
        if not toks:
            return []
        punct = ""
        st = (sent or "").rstrip()
        if st:
            for ch in reversed(st):
                if ch.strip():
                    punct = ch
                    break
        entry["sentences"] += 1
        entry["tokens"] += len(toks)
        entry["word_counts"].update(toks)
        entry["grammar"].observe_sentence(toks, punct=punct)
        if punct in _DECL_PUNCT:
            entry["decl_punct"][punct] += 1
            entry["grammar"].note_decl_punct(punct)
        # Word vectors (context window +/-4, rp bucket, topic).
        wv: dict[str, np.ndarray] = entry["word_vectors"]
        for i, w in enumerate(toks):
            if not self._is_alignable_word(w):
                continue
            vec = self._word_vector(toks, i, topic)
            oldv = wv.get(w)
            if oldv is None:
                wv[w] = vec
            else:
                wv[w] = self._merge_vectors(oldv, vec, 1.0, 1.0)
            if topic:
                self._update_topic_sig(topic, entry["lang"], w, vec)
        return toks

    @staticmethod
    def _find_sublist(seq: list[str], pattern: list[str]) -> int:
        if not pattern or not seq or len(pattern) > len(seq):
            return -1
        # exact match
        first = pattern[0]
        plen = len(pattern)
        for i in range(0, len(seq) - plen + 1):
            if seq[i] == first and seq[i:i + plen] == pattern:
                return i
        return -1

    def _observe_claims_for_lang(self, entry: dict[str, Any], claims: list[dict[str, Any]], sent_tokens: list[tuple[str, list[str]]]) -> None:
        if not claims or not sent_tokens:
            return
        # Build lookup by normalized sentence
        sent_map = []
        for sent, toks in sent_tokens:
            sent_map.append((normalize_space(sent), toks))
        for claim in claims:
            sent = normalize_space(str(claim.get("sentence") or ""))
            if not sent:
                continue
            toks = None
            for s, tks in sent_map:
                if s == sent or (sent and sent in s) or (s and s in sent):
                    toks = tks
                    break
            if toks is None:
                continue
            rel = str(claim.get("relation") or "").strip().lower().replace(" ", "_")
            subj = self._tokenize(entry, str(claim.get("subject") or ""))
            obj = self._tokenize(entry, str(claim.get("object") or ""))
            if not rel or not subj or not obj:
                continue
            si = self._find_sublist(toks, subj)
            oi = self._find_sublist(toks, obj)
            if si < 0 or oi < 0 or si == oi:
                continue
            # relation surface from the gap between subject and object in observed order
            if si < oi:
                gap = toks[si + len(subj): oi]
                entry["order_counts"]["SRO"] += 1
                lead = toks[:si]
                trail = toks[oi + len(obj):]
            else:
                gap = toks[oi + len(obj): si]
                entry["order_counts"]["ORS"] += 1
                lead = toks[:oi]
                trail = toks[si + len(subj):]
            surface = " ".join(gap).strip()
            if 0 < len(surface) <= 40:
                rs = entry["relation_surfaces"].setdefault(rel, Counter())
                rs[surface] += 1
            # connectors from leading/trailing tokens (1..2)
            lead = [t for t in lead if t]
            trail = [t for t in trail if t]
            if 1 <= len(lead) <= 2:
                entry["connectors"]["lead"][" ".join(lead)] += 1
            if 1 <= len(trail) <= 2:
                entry["connectors"]["trail"][" ".join(trail)] += 1
            # declarative punctuation from sentence end
            if sent and sent[-1] in _DECL_PUNCT:
                entry["decl_punct"][sent[-1]] += 1

    def observe_document(self, text: str, *, lang: str | None = None, title: str = "",
                         topic: str | None = None, doc_id: str = "", claims: list[dict[str, Any]] | None = None,
                         pair_with: list[str] | tuple[str, ...] | None = None, weight: float = 1.0,
                         allow_align: bool = True, hg: Any = None, hebbian: Any = None) -> dict[str, Any]:
        """Observe raw text and update per-language statistics/alignment."""
        text = (text or "").strip()
        if not text:
            return {"ok": False, "reason": "empty_text"}
        sentences = split_sentences_ml(text)
        if not sentences:
            sentences = [normalize_space(text)]
        # Group sentences by language.
        groups: dict[str, list[str]] = {}
        if lang:
            groups[str(lang).strip().lower()] = list(sentences)
        else:
            for s in sentences:
                l = self._resolve_lang(s, hint=None) or script_guess_language(s) or "und"
                groups.setdefault(l, []).append(s)
        summary: dict[str, Any] = {
            "ok": True, "doc_id": doc_id, "title": title, "topic": topic,
            "languages": {}, "aligned": 0,
        }
        observed_langs: list[str] = []
        for l, sents in groups.items():
            entry = self._entry(l)
            entry["docs"] += 1
            entry["chars"] += sum(len(s) for s in sents)
            group_text = "\n".join(sents)
            entry["script_families"].update(text_families(group_text))
            entry["segmenter"].observe(group_text)
            entry["segmenter"].finalize()
            self._refresh_spacing(entry)
            sent_tokens: list[tuple[str, list[str]]] = []
            for s in sents:
                toks = self._observe_sentence(entry, s, topic)
                if toks:
                    sent_tokens.append((s, toks))
            # periodic class fitting
            if entry["sentences"] <= 5 or entry["sentences"] % 10 == 0:
                entry["grammar"].fit_classes()
            # claims for this language
            if claims:
                # pass claims whose evidence sentence language matches this lang, or all if explicit lang
                lang_claims = []
                for c in claims:
                    cs = str(c.get("sentence") or "")
                    clang = self._resolve_lang(cs, hint=l if lang else None)
                    if lang or not clang or clang == l or clang == script_guess_language(cs):
                        lang_claims.append(c)
                self._observe_claims_for_lang(entry, lang_claims, sent_tokens)
            self._trim_word_vectors(entry)
            observed_langs.append(l)
            summary["languages"][l] = {
                "lang": l, "spaced": bool(entry["spaced"]),
                "sentences": len(sents), "tokens": int(sum(len(t) for _, t in sent_tokens)),
                "vocab": len(entry["segmenter"].vocab),
                "vectors": len(entry["word_vectors"]),
                "docs": int(entry["docs"]),
            }

        # Alignment
        aligned = 0
        if allow_align:
            pair_with = list(pair_with or [])
            # also pair observed languages with each other when topic is shared
            targets: list[tuple[str, str, dict[str, np.ndarray]]] = []
            for l in observed_langs:
                entry = self.languages.get(l)
                if not entry:
                    continue
                # topic signature vectors preferred
                if topic and (str(topic).lower(), l) in self.topic_sigs:
                    sig_vecs = self.topic_sigs[(str(topic).lower(), l)]["vectors"]
                    targets.append((l, "topic", sig_vecs))
                elif l in pair_with or (pair_with and True):
                    # use full vectors when explicitly paired
                    targets.append((l, "full", entry["word_vectors"]))
                elif topic:
                    # no topic sig but topic given: use full vectors
                    targets.append((l, "full", entry["word_vectors"]))
            # compare each observed language against other known languages
            for l in observed_langs:
                entry = self.languages.get(l)
                if not entry:
                    continue
                for other_lang, other_entry in self.languages.items():
                    if other_lang == l:
                        continue
                    use_sig = bool(topic and (str(topic).lower(), l) in self.topic_sigs and (str(topic).lower(), other_lang) in self.topic_sigs)
                    use_full = other_lang in pair_with or l in pair_with
                    if not (use_sig or use_full):
                        continue
                    if use_sig:
                        a_vecs = self.topic_sigs[(str(topic).lower(), l)]["vectors"]
                        b_vecs = self.topic_sigs[(str(topic).lower(), other_lang)]["vectors"]
                    else:
                        a_vecs = entry["word_vectors"]
                        b_vecs = other_entry["word_vectors"]
                    aligned += self._align_vector_maps(l, a_vecs, other_lang, b_vecs, hg=hg, hebbian=hebbian)
        summary["aligned"] = aligned
        self.total_docs += 1
        self.updated = utc_now()
        # convenience top-level fields when only one language group
        if len(summary["languages"]) == 1:
            only = next(iter(summary["languages"].values()))
            summary.update({k: v for k, v in only.items() if k in ("lang", "spaced", "sentences", "tokens", "vocab", "vectors")})
        return summary

    def _align_vector_maps(self, lang_a: str, a_vecs: dict[str, np.ndarray], lang_b: str, b_vecs: dict[str, np.ndarray],
                           *, hg: Any = None, hebbian: Any = None,
                           min_similarity: float = 0.35, margin: float = 0.04,
                           max_pairs: int = 80, max_side: int = 350) -> int:
        if not a_vecs or not b_vecs:
            return 0
        # candidate words
        shared = set(a_vecs.keys()) & set(b_vecs.keys())
        # Prefer frequent alignable words from each side.
        ea = self.languages.get(lang_a, {})
        eb = self.languages.get(lang_b, {})
        ca = ea.get("word_counts", Counter())
        cb = eb.get("word_counts", Counter())

        def candidates(vecs: dict[str, np.ndarray], counts: Counter) -> list[str]:
            out: list[str] = []
            seen: set[str] = set()
            for w, _ in counts.most_common(max_side * 2):
                if w in vecs and w not in shared and self._is_alignable_word(w):
                    out.append(w); seen.add(w)
                    if len(out) >= max_side:
                        return out
            for w in vecs.keys():
                if w in seen or w in shared or not self._is_alignable_word(w):
                    continue
                out.append(w)
                if len(out) >= max_side:
                    break
            return out

        wa = candidates(a_vecs, ca)
        wb = candidates(b_vecs, cb)
        if not wa or not wb:
            return 0
        A = [a_vecs[w] for w in wa]
        B = [b_vecs[w] for w in wb]
        sim = self._sim_matrix(A, B)  # n x m
        n, m = sim.shape
        # best for each row/col
        best_b_idx = np.argmax(sim, axis=1)
        best_a_idx = np.argmax(sim, axis=0)
        # second best
        if m >= 2:
            part = np.partition(sim, -2, axis=1)
            second_b = part[:, -2]
        else:
            second_b = np.full(n, -1.0, dtype=np.float32)
        if n >= 2:
            parta = np.partition(sim, -2, axis=0)
            second_a = parta[-2, :]
        else:
            second_a = np.full(m, -1.0, dtype=np.float32)
        pairs: list[tuple[float, str, str]] = []
        for i, w1 in enumerate(wa):
            j = int(best_b_idx[i])
            if int(best_a_idx[j]) != i:
                continue
            s = float(sim[i, j])
            if s < min_similarity:
                continue
            if (s - float(second_b[i])) < margin:
                continue
            if (s - float(second_a[j])) < margin:
                continue
            pairs.append((s, w1, wb[j]))
        pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
        new_count = 0
        for s, w1, w2 in pairs[:max_pairs]:
            was_new = self._pair_key(lang_a, w1, lang_b, w2) not in self._pair_scores
            self._set_link((lang_a, w1), (lang_b, w2), s)
            created = self._record_alignment_edge(hg, hebbian, lang_a, w1, lang_b, w2, s)
            if created or was_new:
                new_count += 1
        return new_count

    # ------------------------------------------------------------------ translation / expansion
    def translate_word(self, word: str, lang: str, src_lang: str | None = None, max_hops: int = 2) -> dict[str, Any] | None:
        word = str(word or "").strip().lower()
        lang = str(lang or "").strip().lower()
        if not word or not lang:
            return None
        # direct
        src = str(src_lang or "").strip().lower()
        if src:
            start = (src, word)
            best = None
            # BFS
            frontier = [(start, 1.0, 0)]
            seen = {start}
            while frontier:
                node, score, depth = frontier.pop(0)
                if depth > 0 and node[0] == lang:
                    cand = {"word": node[1], "lang": node[0], "score": round(float(score), 4), "hops": depth}
                    if best is None or cand["score"] > best["score"]:
                        best = cand
                    continue
                if depth >= max_hops:
                    continue
                for nb, w in (self.links.get(node) or {}).items():
                    if nb in seen:
                        continue
                    seen.add(nb)
                    frontier.append((nb, score * 0.92 * float(w), depth + 1))
            return best
        # unknown source: try all langs containing the word
        best = None
        for sl, entry in self.languages.items():
            if sl == lang:
                continue
            wc = entry.get("word_counts", Counter())
            if word in wc or word in entry.get("word_vectors", {}):
                cand = self.translate_word(word, lang, src_lang=sl, max_hops=max_hops)
                if cand and (best is None or cand["score"] > best["score"]):
                    best = cand
        return best

    def expand_query(self, text: str, src_lang: str | None = None, max_depth: int = 2, max_per_lang: int = 24) -> dict[str, dict[str, float]]:
        """Expand query tokens across linked languages (BFS depth <= 2)."""
        text = str(text or "")
        src = str(src_lang or "").strip().lower() or self._resolve_lang(text)
        toks = []
        if src and src in self.languages:
            toks = self._tokenize(self.languages[src], text)
        if not toks:
            toks = [t.lower() for t in _CHUNK_RE.findall(_DIACRITICS_RE.sub("", text.lower())) if t]
        out: dict[str, dict[str, float]] = {}
        if not toks:
            return out
        seen_global: set[tuple[str, str]] = set()
        frontier: list[tuple[str, str, float, int]] = []
        for t in toks:
            if not self._is_alignable_word(t) and not _CJK_CHAR_RE.search(t):
                # keep CJK/numeric tokens that might be meaningful
                pass
            if len(t) < 1:
                continue
            lang0 = src or script_guess_language(t) or "und"
            frontier.append((lang0, t, 1.0, 0))
            seen_global.add((lang0, t))
            out.setdefault(lang0, {})[t] = max(out.setdefault(lang0, {}).get(t, 0.0), 1.0)
        q: list[tuple[str, str, float, int]] = list(frontier)
        while q:
            lang, tok, score, depth = q.pop(0)
            if depth >= max_depth:
                continue
            node = (lang, tok)
            nbrs = self.links.get(node) or {}
            # top branches by link strength
            for nb, w in sorted(nbrs.items(), key=lambda kv: -kv[1])[:12]:
                if nb in seen_global:
                    continue
                seen_global.add(nb)
                ns = score * 0.92 * float(max(0.0, min(1.0, w)))
                if ns < 0.08:
                    continue
                out.setdefault(nb[0], {})[nb[1]] = max(out.setdefault(nb[0], {}).get(nb[1], 0.0), ns)
                q.append((nb[0], nb[1], ns, depth + 1))
        # trim per language
        for l, m in list(out.items()):
            items = sorted(m.items(), key=lambda kv: (-kv[1], kv[0]))[:max_per_lang]
            out[l] = {k: float(v) for k, v in items}
        return out

    def translate_query(self, text: str, lang: str | None = None, src_lang: str | None = None) -> dict[str, Any]:
        src = str(src_lang or "").strip().lower() or self._resolve_lang(text)
        target = str(lang or "").strip().lower()
        if not target:
            # pick most linked other language
            target = next((l for l in self.languages.keys() if l != src), src)
        if src and src in self.languages:
            toks = self._tokenize(self.languages[src], text)
        else:
            toks = [t.lower() for t in _CHUNK_RE.findall(_DIACRITICS_RE.sub("", (text or "").lower())) if t]
        translated: list[str] = []
        for t in toks:
            tr = self.translate_word(t, target, src_lang=src or None, max_hops=2)
            translated.append(tr["word"] if tr else t)
        expansions = self.expand_query(text, src_lang=src or None)
        joined = " ".join(translated)
        return {
            "source_language": src,
            "target_language": target,
            "source_tokens": toks,
            "translated_tokens": translated,
            "translated": joined,
            "expansions": expansions,
        }

    # ------------------------------------------------------------------ composition / answer
    def _best_relation_surface(self, lang: str, relation: str) -> str | None:
        entry = self.languages.get(lang)
        if not entry:
            return None
        rs = entry.get("relation_surfaces", {}).get(relation)
        if isinstance(rs, Counter) and rs:
            return rs.most_common(1)[0][0]
        if isinstance(rs, dict) and rs:
            return max(rs.items(), key=lambda kv: kv[1])[0]
        return None

    def _translate_slot(self, text: str, target_lang: str, src_lang: str | None) -> str:
        text = str(text or "").strip()
        if not text:
            return text
        src = str(src_lang or "").strip().lower() or self._resolve_lang(text)
        if not src or src == target_lang:
            return text
        if src in self.languages:
            toks = self._tokenize(self.languages[src], text)
        else:
            toks = [t.lower() for t in _CHUNK_RE.findall(_DIACRITICS_RE.sub("", text.lower())) if t]
        out: list[str] = []
        for t in toks:
            tr = self.translate_word(t, target_lang, src_lang=src, max_hops=2)
            out.append(tr["word"] if tr and tr.get("word") else t)
        if not out:
            return text
        # preserve spacing style of target
        target_entry = self.languages.get(target_lang)
        spaced = target_entry.get("spaced", True) if target_entry else (target_lang not in _UNSPACED_LANGS)
        return (" " if spaced else "").join(out)

    def compose(self, subject: str, relation: str, obj: str, *, lang: str = "en",
                src_lang: str | None = None, relation_surface: str | None = None,
                bitnet: Any = None, topic: str | None = None) -> dict[str, Any] | None:
        lang = str(lang or "en").strip().lower()
        entry = self.languages.get(lang)
        if entry is None:
            return None
        src = str(src_lang or "").strip().lower() or None
        subj = subject
        robj = obj
        rel_surface = relation_surface
        if src and src != lang:
            subj = self._translate_slot(subject, lang, src)
            robj = self._translate_slot(obj, lang, src)
            if rel_surface:
                rel_surface = self._translate_slot(rel_surface, lang, src)
        if not rel_surface:
            rel_surface = self._best_relation_surface(lang, str(relation or ""))
        if not rel_surface and src and src != lang:
            rel_surface = self._translate_slot(str(relation or "").replace("_", " "), lang, src)
        decl = None
        if entry.get("decl_punct"):
            decl = entry["decl_punct"].most_common(1)[0][0]
        result = MarkovBitNetComposer().compose(
            entry["grammar"], subj, str(relation or ""), robj,
            language=lang, spaced=bool(entry.get("spaced", True)),
            order_counts=dict(entry.get("order_counts", {})),
            connectors=entry.get("connectors"),
            relation_surface=rel_surface,
            decl_punct=decl,
            bitnet=bitnet,
            tokenizer=entry["segmenter"].tokenize,
        )
        if result is None:
            return None
        result["subject"] = subj
        result["relation"] = relation
        result["object"] = robj
        result["source_language"] = src or lang
        return result

    def answer(self, question: str, hg: Any, *, lang: str | None = None, bitnet: Any = None, limit: int = 3) -> dict[str, Any]:
        question = str(question or "").strip()
        qlang = str(lang or "").strip().lower() or self._resolve_lang(question)
        if not qlang:
            # fallback to any language
            qlang = next(iter(self.languages.keys()), "")
        expansions = self.expand_query(question, src_lang=qlang or None)
        # build expanded query
        q_parts: list[str] = []
        seen: set[str] = set()
        # original tokens first
        base_toks = self._tokenize(self.languages[qlang], question) if qlang in self.languages else [t.lower() for t in _CHUNK_RE.findall(_DIACRITICS_RE.sub("", question.lower())) if t]
        for t in base_toks:
            if t not in seen:
                seen.add(t); q_parts.append(t)
        for l, words in sorted(expansions.items(), key=lambda kv: (0 if kv[0] == qlang else 1, kv[0])):
            for w, sc in sorted(words.items(), key=lambda kv: -kv[1])[:12]:
                if w not in seen:
                    seen.add(w); q_parts.append(w)
        expanded_query = " ".join(q_parts[:80]) or question
        claim = None
        if hg is not None:
            claims = []
            try:
                claims = hg.search_claims(expanded_query, limit=max(2, limit * 2))
            except Exception:
                claims = []
            if not claims and expanded_query != question:
                try:
                    claims = hg.search_claims(question, limit=max(2, limit * 2))
                except Exception:
                    claims = []
            if claims:
                claim = claims[0]
        if claim:
            src_lang = self._resolve_lang(str(claim.get("sentence") or ""), hint=None)
            composed = None
            if qlang and qlang in self.languages:
                composed = self.compose(claim.get("subject", ""), claim.get("relation", ""), claim.get("object", ""),
                                        lang=qlang, src_lang=src_lang or None, bitnet=bitnet)
            if composed and composed.get("text"):
                conf = float(claim.get("confidence", 0.5))
                same = 0.10 if (src_lang == qlang) else 0.05
                return {
                    "answer": composed["text"],
                    "mode": "composition",
                    "language": qlang,
                    "question_language": qlang,
                    "claim": claim,
                    "composed": composed,
                    "expanded_query": expanded_query,
                    "expansions": expansions,
                    "confidence": round(min(0.95, 0.30 + 0.45 * conf + same), 4),
                }
            # fallback to sentence
            ans = str(claim.get("sentence") or claim.get("statement") or "")
            return {
                "answer": ans,
                "mode": "claim_sentence",
                "language": qlang,
                "question_language": qlang,
                "claim": claim,
                "composed": composed,
                "expanded_query": expanded_query,
                "expansions": expansions,
                "confidence": round(min(0.9, 0.25 + 0.5 * float(claim.get("confidence", 0.4))), 4),
            }
        # document fallback
        if hg is not None:
            docs = []
            try:
                docs = hg.search_documents(expanded_query, limit=max(1, limit))
            except Exception:
                docs = []
            if docs:
                d = docs[0]
                return {
                    "answer": d.get("snippet", ""),
                    "mode": "document_snippet",
                    "language": qlang,
                    "question_language": qlang,
                    "claim": None,
                    "composed": None,
                    "expanded_query": expanded_query,
                    "expansions": expansions,
                    "confidence": round(min(0.6, 0.15 + 0.05 * float(d.get("score", 0.0))), 4),
                    "document": d,
                }
        if not self.languages:
            mode = "no_language_model"
        else:
            mode = "no_claim"
        return {
            "answer": "",
            "mode": mode,
            "language": qlang,
            "question_language": qlang,
            "claim": None,
            "composed": None,
            "expanded_query": expanded_query,
            "expansions": expansions,
            "confidence": 0.0,
        }

    # ------------------------------------------------------------------ stats / persistence
    def stats(self) -> dict[str, Any]:
        langs = {}
        for lang, entry in self.languages.items():
            langs[lang] = {
                "docs": int(entry.get("docs", 0)),
                "sentences": int(entry.get("sentences", 0)),
                "tokens": int(entry.get("tokens", 0)),
                "vocab": len(entry.get("segmenter").vocab) if entry.get("segmenter") else len(entry.get("word_counts", {})),
                "vectors": len(entry.get("word_vectors", {})),
                "spaced": bool(entry.get("spaced", True)),
                "script": entry.get("script", ""),
                "grammar": entry.get("grammar").stats() if isinstance(entry.get("grammar"), GrammarModel) else {},
            }
        link_count = sum(len(v) for v in self.links.values()) // 2
        return {
            "languages": langs,
            "language_count": len(self.languages),
            "aligned_pairs": int(self.aligned_pairs),
            "links": int(link_count),
            "topic_signatures": len(self.topic_sigs),
            "total_docs": int(self.total_docs),
            "updated": self.updated,
        }

    def dumps(self) -> bytes:
        payload: dict[str, Any] = {
            "format": "omega-language",
            "version": 1,
            "magic": "OMLG1",
            "hdc_dim": self.dim,
            "updated": self.updated,
            "aligned_pairs": int(self.aligned_pairs),
            "total_docs": int(self.total_docs),
            "languages": {},
            "topic_sigs": [],
            "links": [],
            "pair_scores": [],
        }
        for lang, entry in self.languages.items():
            wc = entry.get("word_counts", Counter())
            wv = entry.get("word_vectors", {})
            # keep top vectors by frequency
            keep_words = set(w for w, _ in wc.most_common(self.max_vectors_per_lang))
            if len(keep_words) < len(wv):
                # include existing if within limit
                for w in list(wv.keys()):
                    if len(keep_words) >= self.max_vectors_per_lang:
                        break
                    keep_words.add(w)
            vecs = {w: b64e(self.hdc.pack(v)) for w, v in wv.items() if w in keep_words}
            rs = {k: dict(v.most_common(200)) for k, v in (entry.get("relation_surfaces") or {}).items()}
            payload["languages"][lang] = {
                "lang": lang,
                "docs": int(entry.get("docs", 0)),
                "sentences": int(entry.get("sentences", 0)),
                "tokens": int(entry.get("tokens", 0)),
                "chars": int(entry.get("chars", 0)),
                "spaced": bool(entry.get("spaced", True)),
                "script": entry.get("script", ""),
                "script_families": dict(entry.get("script_families", {})),
                "word_counts": dict(wc.most_common(5000)),
                "word_vectors": vecs,
                "grammar": entry.get("grammar").to_dict() if isinstance(entry.get("grammar"), GrammarModel) else {},
                "segmenter": entry.get("segmenter").to_dict() if isinstance(entry.get("segmenter"), EntropySegmenter) else {},
                "relation_surfaces": rs,
                "order_counts": dict(entry.get("order_counts", Counter())),
                "connectors": {
                    "lead": dict((entry.get("connectors", {}).get("lead", Counter())).most_common(200)),
                    "trail": dict((entry.get("connectors", {}).get("trail", Counter())).most_common(200)),
                },
                "decl_punct": dict(entry.get("decl_punct", Counter())),
            }
        # topic sigs
        for (topic, lang), sig in self.topic_sigs.items():
            vecs = {}
            counts = sig.get("counts", Counter())
            keep = {w for w, _ in counts.most_common(240)}
            for w, v in (sig.get("vectors") or {}).items():
                if w in keep:
                    vecs[w] = b64e(self.hdc.pack(v))
            if vecs:
                payload["topic_sigs"].append({
                    "topic": topic, "lang": lang,
                    "counts": dict(counts.most_common(240)),
                    "vectors": vecs,
                })
        # links / pair scores (canonical)
        seen = set()
        for a, nbrs in self.links.items():
            for b, sc in nbrs.items():
                key = (a, b) if a <= b else (b, a)
                if key in seen:
                    continue
                seen.add(key)
                payload["links"].append({"a": [key[0][0], key[0][1]], "b": [key[1][0], key[1][1]], "score": round(float(sc), 6)})
        for (la, wa, lb, wb), sc in self._pair_scores.items():
            payload["pair_scores"].append({"a": [la, wa], "b": [lb, wb], "score": round(float(sc), 6)})
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return MAGIC + zstd_compress(raw, level=10)

    @classmethod
    def loads(cls, blob: bytes, *, hdc: HDC | None = None) -> "UniversalLanguageLearner":
        if not blob.startswith(MAGIC):
            raise ValueError("bad language blob magic")
        payload = json.loads(zstd_decompress(blob[len(MAGIC):]).decode("utf-8"))
        hdc_dim = int(payload.get("hdc_dim", 4096))
        if hdc is None:
            hdc = HDC(dim=hdc_dim)
        elif hdc.dim != hdc_dim:
            raise ValueError(f"HDC dim mismatch: blob has {hdc_dim}, runtime has {hdc.dim}")
        self = cls(hdc=hdc, dim=hdc_dim)
        self.updated = str(payload.get("updated") or utc_now())
        self.aligned_pairs = int(payload.get("aligned_pairs", 0))
        self.total_docs = int(payload.get("total_docs", 0))
        for lang, data in (payload.get("languages") or {}).items():
            entry = self._entry(str(lang))
            entry["docs"] = int(data.get("docs", 0))
            entry["sentences"] = int(data.get("sentences", 0))
            entry["tokens"] = int(data.get("tokens", 0))
            entry["chars"] = int(data.get("chars", 0))
            entry["spaced"] = bool(data.get("spaced", entry["spaced"]))
            entry["script"] = str(data.get("script", ""))
            entry["script_families"] = Counter({str(k): int(v) for k, v in (data.get("script_families") or {}).items()})
            entry["word_counts"] = Counter({str(k): int(v) for k, v in (data.get("word_counts") or {}).items()})
            vecs = {}
            for w, b64 in (data.get("word_vectors") or {}).items():
                try:
                    vecs[str(w)] = hdc.unpack(b64d(str(b64)))
                except Exception:
                    continue
            entry["word_vectors"] = vecs
            entry["grammar"] = GrammarModel.from_dict(data.get("grammar") or {})
            entry["segmenter"] = EntropySegmenter.from_dict(data.get("segmenter") or {})
            rs = {}
            for rel, m in (data.get("relation_surfaces") or {}).items():
                rs[str(rel)] = Counter({str(k): int(v) for k, v in (m or {}).items()})
            entry["relation_surfaces"] = rs
            entry["order_counts"] = Counter({str(k): int(v) for k, v in (data.get("order_counts") or {}).items()})
            conn = data.get("connectors") or {}
            entry["connectors"] = {
                "lead": Counter({str(k): int(v) for k, v in (conn.get("lead") or {}).items()}),
                "trail": Counter({str(k): int(v) for k, v in (conn.get("trail") or {}).items()}),
            }
            entry["decl_punct"] = Counter({str(k): int(v) for k, v in (data.get("decl_punct") or {}).items()})
            self._refresh_spacing(entry)
        # topic sigs
        for item in (payload.get("topic_sigs") or []):
            topic = str(item.get("topic") or "")
            lang = str(item.get("lang") or "")
            if not topic or not lang:
                continue
            vecs = {}
            for w, b64 in (item.get("vectors") or {}).items():
                try:
                    vecs[str(w)] = hdc.unpack(b64d(str(b64)))
                except Exception:
                    continue
            counts = Counter({str(k): int(v) for k, v in (item.get("counts") or {}).items()})
            self.topic_sigs[(topic, lang)] = {"vectors": vecs, "counts": counts}
            self._topic_order.append((topic, lang))
        # links
        for item in (payload.get("links") or []):
            try:
                a = (str(item["a"][0]), str(item["a"][1]))
                b = (str(item["b"][0]), str(item["b"][1]))
                sc = float(item.get("score", 0.0))
            except Exception:
                continue
            if sc > 0:
                self.links.setdefault(a, {})[b] = sc
                self.links.setdefault(b, {})[a] = sc
        for item in (payload.get("pair_scores") or []):
            try:
                a = item["a"]; b = item["b"]
                key = (str(a[0]), str(a[1]), str(b[0]), str(b[1]))
                self._pair_scores[key] = float(item.get("score", 0.0))
            except Exception:
                continue
        return self

    def save(self, path: str | Path) -> int:
        blob = self.dumps()
        atomic_write_bytes(path, blob)
        return len(blob)

    @classmethod
    def load(cls, path: str | Path, *, hdc: HDC | None = None) -> "UniversalLanguageLearner | None":
        p = Path(path)
        if not p.exists():
            return None
        return cls.loads(p.read_bytes(), hdc=hdc)
