"""
vectorization.py
----------------
NLP concept implemented here: TF-IDF Vectorization.

TF-IDF = Term Frequency x Inverse Document Frequency
  * TF  : how often a word appears in a question
  * IDF : how RARE the word is in the whole dataset
          (rare words such as "tensorflow" are more important than common
           words such as "learning")
A question becomes a list of numbers (a vector), so the computer can compare
questions mathematically.
"""

from typing import List

from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer

import config


def feature_analyzer(text: str) -> List[str]:
    """
    Turns our feature text into TF-IDF terms: single words (+ entity markers)
    and word PAIRS (bigrams). Entity markers ("ent_python") are never part of a
    bigram. The text is already tokenized + lowercased, so we only split on spaces.
    """
    tokens = text.split()
    plain = [t for t in tokens if not t.startswith(config.ENTITY_PREFIX)]
    terms = list(tokens)
    if config.TFIDF_NGRAM_RANGE[1] >= 2:
        terms += [f"{a} {b}" for a, b in zip(plain, plain[1:])]
    return terms


class TfidfEncoder:
    """Small wrapper around scikit-learn's TfidfVectorizer."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            analyzer=feature_analyzer,                                   
            sublinear_tf=True,                                                            
        )
        self.matrix = None

    def fit(self, texts: List[str]) -> spmatrix:
        """Learn the vocabulary + IDF weights from the dataset questions."""
        self.matrix = self.vectorizer.fit_transform(texts)
        return self.matrix

    def transform(self, texts: List[str]) -> spmatrix:
        """Convert new text (the user's question) into TF-IDF vectors."""
        return self.vectorizer.transform(texts)

    @property
    def vocabulary_size(self) -> int:
        return len(self.vectorizer.vocabulary_)
