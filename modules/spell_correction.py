"""
spell_correction.py
-------------------
Small, practical typo handling for the user's question.

If a word of the question is NOT in the dataset vocabulary, we look for the
most similar vocabulary word (difflib similarity). "lerning" -> "learning",
"machin" -> "machine". Two safety rules prevent wrong corrections:
  * a word that exists in WordNet is a REAL English word -> never changed
    ("turning" must not become "turing")
  * words without a close match are left unchanged, so real unknown words
    ("cake", "java") are NOT forced into a wrong topic.
"""

import difflib
from typing import Dict, Iterable, List, Set, Tuple

from nltk.corpus import wordnet

import config


def correct_tokens(tokens: List[str], vocabulary: Set[str]) -> Tuple[List[str], Dict[str, str]]:
    """Return (corrected tokens, {wrong word: corrected word})."""
    vocab_list = sorted(vocabulary)
    corrected, changes = [], {}
    for token in tokens:
        if (token in vocabulary or len(token) < config.SPELL_MIN_LENGTH
                or not token.isalpha() or wordnet.synsets(token)):
            corrected.append(token)
            continue
        match = difflib.get_close_matches(token, vocab_list, n=1,
                                          cutoff=config.SPELL_CUTOFF)
        if match:
            changes[token] = match[0]
            corrected.append(match[0])
        else:
            corrected.append(token)
    return corrected, changes


def vocabulary_coverage(tokens: Iterable[str], vocabulary: Set[str]) -> float:
    """Share (0..1) of the unique question words that exist in the dataset vocabulary."""
    unique = set(tokens)
    if not unique:
        return 0.0
    return len(unique & vocabulary) / len(unique)
