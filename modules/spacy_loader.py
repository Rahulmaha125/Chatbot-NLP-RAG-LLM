"""
spacy_loader.py
---------------
Loads the spaCy model ONE time and shares it with the POS-tagging and NER
modules. Loading a spaCy model is slow, so we cache it.

Two small tricks used here:
  1. We feed spaCy the tokens that NLTK already created (Doc(words=...)),
     so every token stays aligned with the rest of our pipeline.
  2. We add an EntityRuler (rule-based NER) in front of spaCy's statistical NER,
     so technical words like "TensorFlow" or "scikit-learn" are recognised.
"""

from functools import lru_cache
from typing import List

import spacy
from spacy.tokens import Doc

import config


@lru_cache(maxsize=1)
def get_nlp():
    """Load 'en_core_web_sm' (parser is disabled because we do not need it)."""
    try:
        nlp = spacy.load("en_core_web_sm", disable=["parser"])
    except OSError as error:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' is not installed.\n"
            "Run:  python -m spacy download en_core_web_sm"
        ) from error

                                                                    
    ruler = nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})
    patterns = [{"label": "TECH", "pattern": [{"LOWER": term}]}
                for term in config.TECH_ENTITIES]
    ruler.add_patterns(patterns)
    return nlp


def make_doc(tokens: List[str]) -> Doc:
    """Run the spaCy pipeline on an already tokenized sentence."""
    nlp = get_nlp()
    return nlp(Doc(nlp.vocab, words=tokens))
