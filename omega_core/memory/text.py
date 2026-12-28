"""Language-agnostic text utilities and lightweight causal claim extraction.

The extractor is deliberately transparent: surface patterns produce typed claims
with confidence, and every claim keeps its evidence sentence.  Learned claims are
later refined by Hebbian co-occurrence and verified skills.
"""

from __future__ import annotations

import re
import unicodedata

TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?؟۔])\s+|\n+")
_SPACE_RE = re.compile(r"\s+")
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")

STOPWORDS = {
    # English
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for", "with", "as", "by",
    "at", "from", "is", "are", "was", "were", "be", "been", "being", "this", "that", "these",
    "those", "it", "its", "can", "could", "may", "might", "will", "would", "should", "do",
    "does", "did", "has", "have", "had", "not", "no", "if", "then", "than", "so", "such",
    "into", "about", "over", "under", "also", "very", "more", "most", "which", "who", "whom",
    "what", "when", "where", "why", "how", "there", "here", "their", "they", "them", "we",
    "you", "your", "our", "i", "he", "she", "his", "her", "all", "any", "each", "both",
    # Arabic
    "في", "من", "على", "إلى", "الى", "عن", "مع", "هو", "هي", "هم", "هن", "هذا", "هذه", "ذلك",
    "تلك", "التي", "الذي", "الذين", "ما", "ماذا", "لماذا", "كيف", "متى", "أين", "اين", "هل",
    "و", "أو", "او", "ثم", "أن", "ان", "إن", "كان", "كانت", "يكون", "تكون", "قد", "لقد",
    "لا", "لم", "لن", "كل", "بعض", "أي", "اي", "بين", "بعد", "قبل", "عند", "حيث", "كما",
    "من", "إلى", "عبر", "حول", "دون", "فيه", "فيها", "منه", "منها", "عليه", "عليها",
}

# Common question words that should not dominate retrieval.
QUESTION_WORDS = {
    "what", "why", "how", "when", "where", "which", "who", "explain", "define", "describe",
    "does", "do", "is", "are", "the", "a", "an", "ما", "لماذا", "كيف", "متى", "أين", "هل",
    "اشرح", "فسر", "عرف", "ما هو", "ما هي",
}

_CAUSAL_RELATIONS = {
    "causes", "increases", "decreases", "prevents", "inhibits", "enables", "requires",
    "depends_on", "affects", "improves", "accelerates", "slows", "supports", "implies",
}


def normalize_space(text: str) -> str:
    return _SPACE_RE.sub(" ", text or "").strip()


_ARABIC_NORM_MAP = str.maketrans({
    "\u0623": "\u0627",  # ? -> ?
    "\u0625": "\u0627",  # ? -> ?
    "\u0622": "\u0627",  # ? -> ?
    "\u0671": "\u0627",  # ? -> ?
    "\u0649": "\u064a",  # ? -> ?
    "\u0629": "\u0647",  # ? -> ?
    "\u0624": "\u0648",  # ? -> ?
    "\u0626": "\u064a",  # ? -> ?
    "\u0640": "",        # tatweel
})


def normalize_arabic_light(text: str) -> str:
    """Diacritics/tatweel cleanup only (safe for claim extraction)."""
    text = _DIACRITICS_RE.sub("", text or "")
    text = text.replace("\u0640", "")
    return normalize_space(text)


def normalize_arabic(text: str) -> str:
    """Arabic normalization for indexing/query matching (bounded)."""
    text = _DIACRITICS_RE.sub("", text or "")
    text = text.translate(_ARABIC_NORM_MAP)
    return normalize_space(text)


def tokenize(text: str, lowercase: bool = True) -> list[str]:
    """Unicode-aware word tokenizer (works for Arabic, Latin, CJK, code identifiers)."""
    tokens = TOKEN_RE.findall(text or "")
    if lowercase:
        tokens = [t.lower() for t in tokens]
    return tokens


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


def detect_scripts(text: str) -> dict[str, int]:
    """Count letters by Unicode script family. Used for automatic language mapping."""
    counts: dict[str, int] = {}

    def bump(name: str, n: int = 1) -> None:
        counts[name] = counts.get(name, 0) + n

    for ch in text or "":
        cp = ord(ch)
        if not ch.isalpha():
            continue
        if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF:
            bump("arabic")
        elif 0x0590 <= cp <= 0x05FF:
            bump("hebrew")
        elif 0x0370 <= cp <= 0x03FF:
            bump("greek")
        elif 0x0400 <= cp <= 0x04FF:
            bump("cyrillic")
        elif 0x0900 <= cp <= 0x097F:
            bump("devanagari")
        elif 0x0980 <= cp <= 0x09FF:
            bump("bengali")
        elif 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
            bump("hangul")
        elif 0x3040 <= cp <= 0x30FF:
            bump("japanese_kana")
        elif 0x4E00 <= cp <= 0x9FFF:
            bump("cjk")
        elif 0x0E00 <= cp <= 0x0E7F:
            bump("thai")
        elif (0x0041 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
            bump("latin")
        else:
            name = unicodedata.name(ch, "OTHER").split(" ")[0].lower()
            bump(name)
    return counts


def split_sentences(text: str, max_sentences: int = 4000) -> list[str]:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    raw = _SENT_SPLIT_RE.split(text)
    out: list[str] = []
    for sentence in raw:
        s = normalize_space(sentence)
        if 12 <= len(s) <= 600:
            out.append(s)
        if len(out) >= max_sentences:
            break
    return out


# --------------------------------------------------------------------------- claim patterns
_EN_RELATIONS = [
    (r"is caused by|are caused by", "caused_by", 0.80),
    (r"leads? to", "causes", 0.82),
    (r"results? in", "causes", 0.82),
    (r"gives? rise to", "causes", 0.78),
    (r"contributes? to", "causes", 0.72),
    (r"triggers?", "causes", 0.78),
    (r"induces?", "causes", 0.76),
    (r"produces?", "causes", 0.72),
    (r"causes?", "causes", 0.88),
    (r"increases?", "increases", 0.76),
    (r"decreases?", "decreases", 0.76),
    (r"reduces?", "decreases", 0.76),
    (r"prevents?", "prevents", 0.74),
    (r"inhibits?", "inhibits", 0.74),
    (r"enables?", "enables", 0.70),
    (r"requires?", "requires", 0.72),
    (r"depends? on", "depends_on", 0.72),
    (r"improves?", "improves", 0.70),
    (r"accelerates?", "accelerates", 0.70),
    (r"slows?", "slows", 0.68),
    (r"affects?", "affects", 0.66),
    (r"supports?", "supports", 0.64),
    (r"contains?", "contains", 0.66),
    (r"includes?", "includes", 0.64),
    (r"is part of", "part_of", 0.72),
    (r"is a kind of", "is_a", 0.72),
    (r"is a type of", "is_a", 0.72),
    (r"is an?", "is_a", 0.60),
]

_AR_RELATIONS = [
    (r"يُ?سبب|تسبب|يُ?ؤدي إلى|تؤدي إلى|يُ?ؤدي الى|تؤدي الى|يُ?ؤدي|تؤدي", "causes", 0.82),
    (r"ينتج عن|تنتج عن", "caused_by", 0.72),
    (r"يزيد|تزيد|يزيد من|تزيد من", "increases", 0.74),
    (r"يقلل|تقلل|يقلل من|تقلل من|يخفض|تخفض", "decreases", 0.74),
    (r"يمنع|تمنع", "prevents", 0.72),
    (r"يعتمد على|تعتمد على", "depends_on", 0.72),
    (r"يتطلب|تتطلب", "requires", 0.70),
    (r"يشمل|تشمل|يتضمن|تتضمن", "includes", 0.64),
    (r"يدعم|تدعم", "supports", 0.64),
    (r"يحسن|تحسن|يعزز|تعزز", "improves", 0.68),
    (r"يؤثر على|تؤثر على", "affects", 0.64),
    (r"هو|هي", "is_a", 0.54),
]

_BAD_SUBJECTS = {
    "it", "this", "that", "they", "these", "those", "there", "here", "which", "he", "she",
    "we", "you", "i", "one", "some", "many", "most", "such", "what", "who", "هو", "هي",
    "هذا", "هذه", "ذلك", "تلك", "هناك", "هؤلاء", "التي", "الذي", "ما", "من",
}

_CLEAN_EDGE_RE = re.compile(r"^[\s\-•*#>:;,.()\[\]\"'«»“”]+|[\s\-–—:;,()\[\]\"'«»“”]+$")


def _clean_piece(piece: str) -> str:
    piece = normalize_space(piece)
    piece = _CLEAN_EDGE_RE.sub("", piece)
    # Drop markdown links leaving their label.
    piece = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", piece)
    piece = re.sub(r"[*_`]{1,3}", "", piece)
    return normalize_space(piece).strip(" .")


def _valid_piece(piece: str, max_words: int) -> bool:
    if not piece or len(piece) < 2 or len(piece) > 140:
        return False
    words = piece.split()
    if not (1 <= len(words) <= max_words):
        return False
    if piece.lower() in _BAD_SUBJECTS:
        return False
    if piece.lower().strip(".,;:") in _BAD_SUBJECTS:
        return False
    # Reject fragments that are mostly punctuation/digits.
    letters = sum(ch.isalpha() for ch in piece)
    return letters >= 2


def _compile_relations(relations: list[tuple[str, str, float]], arabic: bool = False
                       ) -> list[tuple[re.Pattern[str], str, float]]:
    compiled: list[tuple[re.Pattern[str], str, float]] = []
    # Longest verbal patterns first to avoid partial matches ("is a" vs "is an").
    for pattern, relation, conf in sorted(relations, key=lambda r: -len(r[0])):
        prefix = "[وف]?" if arabic else ""
        wrapped = rf"(?<![\w])(?:{prefix}(?:{pattern}))(?![\w])"
        compiled.append((re.compile(wrapped, re.IGNORECASE), relation, conf))
    return compiled


_EN_REL_COMPILED = _compile_relations(_EN_RELATIONS, arabic=False)
_AR_REL_COMPILED = _compile_relations(_AR_RELATIONS, arabic=True)

_CLAUSE_SPLIT_RE = re.compile(
    r";\s+|,?\s+and\s+(?=(?:the\s+|a\s+|an\s+)?[^,;]{2,70}?\s+"
    r"(?:leads?\s+to|causes?|results?\s+in|triggers?|produces?|increases?|decreases?|"
    r"reduces?|prevents?|requires?|depends?\s+on|improves?|affects?|enables?|inhibits?|"
    r"is\s+(?:caused\s+by|a|an|part\s+of)))",
    re.IGNORECASE,
)


def _split_clauses(sentence: str) -> list[str]:
    """Split compound sentences so each causal clause yields its own triple."""
    if re.search(r"[\u0600-\u06FF]", sentence):
        parts = [p for p in re.split(r"[؛;]\s+", sentence) if p.strip()]
    else:
        parts = [p for p in _CLAUSE_SPLIT_RE.split(sentence) if p and p.strip()]
    return parts or [sentence]


def extract_claims(text: str, max_claims: int = 64) -> list[dict]:
    """Extract simple causal / taxonomic claims with sentence evidence.

    Returns a list of dicts: subject, relation, object, confidence, sentence.
    This is a high-recall surface extractor, not a factual oracle: claims carry
    confidence and provenance and are subject to later verification.
    """
    if not text:
        return []
    claims: list[dict] = []
    seen: set[tuple[str, str, str]] = set()

    for sentence in split_sentences(text):
        # Conditional: if X, then Y.
        st = _clean_piece(sentence)
        m = re.match(r"^(?:if|when)\s+(.{3,120}?)(?:,|\s)+then\s+(.{3,160}?)[.!?]?$", st, re.IGNORECASE)
        if m:
            a, b = _clean_piece(m.group(1)), _clean_piece(m.group(2))
            if _valid_piece(a, 14) and _valid_piece(b, 22):
                _push(claims, seen, a, "implies", b, 0.78, sentence)
                continue
        ar_st = normalize_arabic_light(st)
        m = re.match(r"^إذا\s+(.{3,120}?)\s*(?:،|,)?\s*فإن\s+(.{3,160}?)[.!؟?]?$", ar_st)
        if m:
            a, b = _clean_piece(m.group(1)), _clean_piece(m.group(2))
            if _valid_piece(a, 14) and _valid_piece(b, 22):
                _push(claims, seen, a, "implies", b, 0.78, sentence)
                continue

        for clause in _split_clauses(ar_st):
            if len(claims) >= max_claims:
                break
            # Arabic clauses are matched on a diacritic-normalized copy.
            has_arabic = bool(re.search(r"[\u0600-\u06FF]", clause))
            body = normalize_arabic_light(clause).rstrip(".!?؟۔ ")
            # Remove a leading discourse marker so anchoring works better.
            body = re.sub(r"^(?:ومن المعروف أن|من المعروف أن|بشكل عام،?|كما أن|إن\s+|أن\s+)", "", body)
            if not body:
                continue
            matched = False

            if has_arabic:
                for rx, rel, conf in _AR_REL_COMPILED:
                    mm = rx.search(body)
                    if not mm:
                        continue
                    subj = _clean_piece(body[: mm.start()])
                    obj = _clean_piece(body[mm.end():])
                    # "X هو Y" and similar copulas are weak and noisy; require compact clauses.
                    if rel == "is_a" and (len(subj.split()) > 7 or len(obj.split()) > 9):
                        continue
                    if rel == "caused_by":
                        subj, obj, rel = obj, subj, "causes"
                    if not (_valid_piece(subj, 14) and _valid_piece(obj, 20)):
                        continue
                    _push_claim(claims, seen, subj, rel, obj, conf, sentence)
                    matched = True
                    break
            if matched:
                continue

            for rx, rel, conf in _EN_REL_COMPILED:
                mm = rx.search(body)
                if not mm:
                    continue
                subj = _clean_piece(body[: mm.start()])
                obj = _clean_piece(body[mm.end():])
                if rel == "caused_by":
                    subj, obj, rel = obj, subj, "causes"
                # Guard against matching verbs inside overly long, complex clause dumps.
                if len(subj.split()) > 14 or len(obj.split()) > 22:
                    continue
                if not (_valid_piece(subj, 14) and _valid_piece(obj, 22)):
                    continue
                _push_claim(claims, seen, subj, rel, obj, conf, sentence)
                break
        if len(claims) >= max_claims:
            break
    return claims[:max_claims]


def _push(claims: list[dict], seen: set[tuple[str, str, str]], subject: str, relation: str,
          obj: str, confidence: float, sentence: str) -> None:
    _push_claim(claims, seen, subject, relation, obj, confidence, sentence)


def _push_claim(claims: list[dict], seen: set[tuple[str, str, str]], subject: str, relation: str,
                obj: str, confidence: float, sentence: str) -> None:
    key = (subject.lower(), relation, obj.lower())
    if key in seen:
        return
    seen.add(key)
    claims.append({
        "subject": subject,
        "relation": relation,
        "object": obj,
        "confidence": float(confidence),
        "sentence": sentence,
    })


def is_causal_relation(relation: str) -> bool:
    return relation in _CAUSAL_RELATIONS


def relation_display(relation: str) -> str:
    return relation.replace("_", " ")
