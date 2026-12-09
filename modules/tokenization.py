"""
tokenization.py
---------------
NLP concepts implemented here:
  * Tokenization      (split a sentence into words)
  * Stopword Removal  (remove words like "is", "the", "what")
"""

from functools import lru_cache
from typing import List

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

import config


def tokenize(text: str) -> List[str]:
    """
    TOKENIZATION
    Uses NLTK's word_tokenize.
      "What is deep learning?" -> ["What", "is", "deep", "learning", "?"]
    Punctuation marks become separate tokens (they are removed later).

    Hyphenated words are split so that "k-means" and "k means" give the same
    tokens: "k-means" -> ["k", "means"]. Technical names such as "scikit-learn"
    (listed in config.TECH_ENTITIES) are kept as ONE token.
    """
    tokens = []
    for token in word_tokenize(text):
        if "-" in token and token.lower() not in config.TECH_ENTITIES:
            parts = [p for p in token.split("-") if p]
            tokens.extend(parts if parts else [token])
        else:
            tokens.append(token)
    return tokens


@lru_cache(maxsize=1)
def get_stopwords() -> frozenset:
    """
    Builds the stopword list once:
      NLTK English stopwords
      - words we want to KEEP (negations like "not", "between")
      + extra useless words for a Q&A bot ("please", "explain", ...)
    """
    base = set(stopwords.words("english"))
    final = (base - config.KEEP_WORDS) | config.EXTRA_STOPWORDS
    return frozenset(final)


def is_stopword(token: str) -> bool:
    """True if the (already lowercase) token is a stopword."""
    return token.lower() in get_stopwords()


def remove_stopwords(tokens: List[str]) -> List[str]:
    """STOPWORD REMOVAL: keeps only the tokens that are not stopwords."""
    return [t for t in tokens if not is_stopword(t)]
