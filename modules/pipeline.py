"""
pipeline.py
-----------
Connects all text-processing modules in the correct order.
The same pipeline is used for BOTH the dataset questions (training) and the
user question (at run time) - this consistency is very important in NLP.

Order of steps:
  raw text
   -> clean_text                (keeps original case)
   -> normalize_text            (contractions, abbreviations)
   -> tokenize                  (NLTK)
   -> POS tagging + NER         (spaCy; needs original case!)
   -> lowercasing
   -> punctuation removal       (token level)
   -> stopword removal + useless-POS removal
   -> lemmatization (POS-aware) + entity markers   -> "features"
   -> stemming                                      -> "stems"

NOTE: Lowercasing is done AFTER POS/NER on purpose. "Python" (capital P) is
easy to recognise as an entity, "python" is not.
"""

from dataclasses import dataclass, field
from typing import List, Tuple

import config
from modules import preprocessing as prep
from modules import tokenization as tok
from modules import lemmatization as lem
from modules import pos_tagging, ner
from modules.spacy_loader import make_doc


@dataclass
class ProcessedText:
    """Everything the pipeline produces for one sentence (useful for debugging)."""
    original: str = ""
    cleaned: str = ""
    normalized: str = ""
    tokens: List[str] = field(default_factory=list)
    pos_tags: List[Tuple[str, str]] = field(default_factory=list)
    entities: List[Tuple[str, str]] = field(default_factory=list)
    lowercased: List[str] = field(default_factory=list)
    filtered: List[str] = field(default_factory=list)                                     
    lemmas: List[str] = field(default_factory=list)
    stems: List[str] = field(default_factory=list)
    features: List[str] = field(default_factory=list)                                
    used_fallback: bool = False                                                           
    corrections: dict = field(default_factory=dict)                                   

    @property
    def feature_text(self) -> str:
        """String given to the TF-IDF vectorizer."""
        return " ".join(self.features)

    @property
    def is_empty(self) -> bool:
        return len(self.features) == 0


def process_text(text: str) -> ProcessedText:
    """Run the complete pre-processing pipeline on one sentence."""
    result = ProcessedText(original=str(text))

                                   
    result.cleaned = prep.clean_text(text)
    result.normalized = prep.normalize_text(result.cleaned)

                     
    result.tokens = tok.tokenize(result.normalized)
    if not result.tokens:
        return result

                                                         
    doc = make_doc(result.tokens)
    result.pos_tags = pos_tagging.get_pos_tags(doc)
    result.entities = ner.get_entities(doc)
    entity_idx = ner.get_entity_token_indexes(doc)

                                                                  
    kept_tokens, kept_pos, kept_is_entity = [], [], []
    for i, (token, (_, pos)) in enumerate(zip(result.tokens, result.pos_tags)):
        lower = prep.to_lowercase(token)
        result.lowercased.append(lower)

        if prep.is_punctuation_token(lower):
            continue                                                       
        lower = prep.remove_punctuation(lower).replace(" ", "")
        if not lower:
            continue
        is_entity = i in entity_idx
        if not is_entity:                                                  
            if tok.is_stopword(lower):
                continue
                                                                           
            if lower not in config.KEEP_WORDS and not pos_tagging.is_content_pos(pos):
                continue
        kept_tokens.append(lower)
        kept_pos.append(pos)
        kept_is_entity.append(is_entity)

                                                                              
                                                                                 
    if not kept_tokens:
        for i, (token, (_, pos)) in enumerate(zip(result.tokens, result.pos_tags)):
            lower = prep.remove_punctuation(prep.to_lowercase(token)).replace(" ", "")
            if lower and not prep.is_punctuation_token(lower):
                kept_tokens.append(lower)
                kept_pos.append(pos)
                kept_is_entity.append(i in entity_idx)
        result.used_fallback = bool(kept_tokens)

    result.filtered = kept_tokens

                                  
    result.lemmas = lem.lemmatize_tokens(kept_tokens, kept_pos, skip=kept_is_entity)

                                                       
    result.stems = lem.stem_tokens(result.lemmas)

                                                                                     
    features = list(result.lemmas)
    for lemma, is_entity in zip(result.lemmas, kept_is_entity):
        if is_entity:
            features.append(config.ENTITY_PREFIX + lemma)
    result.features = features
    return result
