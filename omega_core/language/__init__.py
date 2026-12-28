"""Universal language acquisition: zero-hardcoded-grammar learner.

Three cooperating, statistics-only mechanisms learn any human or programming
language from raw text without a dictionary or a hand-written grammar:

1. :class:`EntropySegmenter` -- information-theoretic morphological
   segmentation.  Word boundaries in scripts without spaces are discovered by
   unigram word discovery over substrings that pass *branching entropy* tests
   on both sides; affixes/roots in spaced languages are discovered by
   prefix/suffix branching over the vocabulary.
2. Cross-lingual alignment -- every word receives a 4096-bit HDC context
   signature (bundled context tokens plus learned structural codes).  Pages
   paired by topic/interlanguage metadata are aligned by mutual-best HDC
   similarity, linked as ``equivalent_to`` lexeme edges inside the causal
   hypergraph, and reinforced with Hebbian co-occurrence.
3. :class:`MarkovBitNetComposer` -- a self-learned Markov/word-class grammar
   per language guides a beam search that orders semantic graph payload
   (subject, relation, object) into a grammatical sentence; an optional
   byte-level FractalBitNet provides a bounded tie-breaking score.
"""

from .discourse_engine import DiscourseEngine
from .universal_learner import (
    EntropySegmenter,
    GrammarModel,
    MarkovBitNetComposer,
    UniversalLanguageLearner,
    split_sentences_ml,
)

__all__ = [
    "EntropySegmenter",
    "GrammarModel",
    "MarkovBitNetComposer",
    "UniversalLanguageLearner",
    "split_sentences_ml",
]
