"""
ner.py
------
NLP concept implemented here: Named Entity Recognition (NER).

Role in the chatbot (not just a demo!):
  Entities such as "Python", "TensorFlow", "BERT" or "Google" are the most
  important words of a technical question. Every entity token is repeated
  (ENTITY_BOOST) before TF-IDF so it gets a HIGHER weight.
  That is why "What is Python?" and "What is Java?" are not confused.

Two sources of entities:
  * spaCy's statistical model   -> ORG, PERSON, GPE, DATE ...
  * Our rule-based EntityRuler  -> TECH (technical terms from config.TECH_ENTITIES)
"""

from typing import List, Tuple

from spacy.tokens import Doc


def get_entities(doc: Doc) -> List[Tuple[str, str]]:
    """Return [(entity text, label), ...] e.g. [('Python', 'TECH')]."""
    return [(ent.text, ent.label_) for ent in doc.ents]


def get_entity_token_indexes(doc: Doc) -> set:
    """Index of every token that belongs to an entity."""
    indexes = set()
    for ent in doc.ents:
        indexes.update(range(ent.start, ent.end))
    return indexes
