"""
pos_tagging.py
--------------
NLP concept implemented here: Part-of-Speech (POS) Tagging.

Role in the chatbot (not just a demo!):
  1. POS tags make LEMMATIZATION correct.
        "learning" as a NOUN  -> "learning"
        "learning" as a VERB  -> "learn"
  2. POS tags are used to drop useless word types
     (determiners, prepositions, pronouns, auxiliaries ...).
"""

from typing import List, Tuple

from spacy.tokens import Doc

import config


def get_pos_tags(doc: Doc) -> List[Tuple[str, str]]:
    """Return [(token, POS), ...] from a processed spaCy Doc."""
    return [(token.text, token.pos_) for token in doc]


def is_content_pos(pos: str) -> bool:
    """True if this POS carries meaning (noun, verb, adjective, number ...)."""
    return pos not in config.USELESS_POS


def to_wordnet_pos(pos: str) -> str:
    """Convert spaCy POS tag -> WordNet POS letter (needed by the lemmatizer)."""
    mapping = {"NOUN": "n", "PROPN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}
    return mapping.get(pos, "n")
