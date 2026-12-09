"""
similarity.py
-------------
NLP concepts implemented here:
  * Cosine Similarity
  * Question Similarity Matching (+ stem keyword overlap)
  * Confidence Score

Cosine similarity measures the ANGLE between two vectors:
    cos(A, B) = (A . B) / (|A| x |B|)
  1.0 -> identical direction (same words), 0.0 -> nothing in common.
Length of the question does not matter, only the direction does.
"""

from typing import List, Set

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

import config


def cosine_scores(query_vector, dataset_matrix) -> np.ndarray:
    """Cosine similarity between ONE query vector and ALL dataset questions."""
    return cosine_similarity(query_vector, dataset_matrix).ravel()


def stem_overlap(query_stems: Set[str], question_stems: Set[str]) -> float:
    """
    Fallback keyword score (uses STEMS) - the Dice coefficient:
        2 * |common stems| / (|query stems| + |question stems|)
    Example: "classify" and "classification" have the same stem, so they still
    count as a match even if their lemmas are different.
    """
    if not query_stems or not question_stems:
        return 0.0
    common = len(query_stems & question_stems)
    return 2.0 * common / (len(query_stems) + len(question_stems))


def stem_overlap_scores(query_stems: List[str], all_question_stems: List[Set[str]]) -> np.ndarray:
    """Stem overlap between the query and every dataset question."""
    q = set(query_stems)
    return np.array([stem_overlap(q, s) for s in all_question_stems])


def lexical_similarity(cosine: np.ndarray, answer_cosine: np.ndarray,
                       answer_weight: float = config.ANSWER_WEIGHT) -> np.ndarray:
    """
    Combines the two cosine scores with a "soft OR":
        lexical = 1 - (1 - cos_question) * (1 - answer_weight * cos_answer)
    * a perfect question match (cos_question = 1) always gives 1.0
    * the answer text can only ADD evidence when the wording of the question differs
    """
    return 1.0 - (1.0 - cosine) * (1.0 - answer_weight * answer_cosine)


def combine_scores(cosine: np.ndarray, answer_cosine: np.ndarray,
                   intent_prob: np.ndarray, stem: np.ndarray,
                   weights: tuple = (config.W_COSINE, config.W_INTENT, config.W_STEM),
                   answer_weight: float = config.ANSWER_WEIGHT) -> np.ndarray:
    """
    CONFIDENCE SCORE (0 .. 1)
        confidence = w1 * lexical + w2 * intent_prob + w3 * stem
    lexical     : cosine similarity (question, plus answer text as extra evidence)
    intent_prob : how sure the classifier is that the user's question belongs to
                  the same topic (intent) as the matched dataset question
    stem        : keyword overlap using stems
    """
    w_cosine, w_intent, w_stem = weights
    lexical = lexical_similarity(cosine, answer_cosine, answer_weight)
    return w_cosine * lexical + w_intent * intent_prob + w_stem * stem
