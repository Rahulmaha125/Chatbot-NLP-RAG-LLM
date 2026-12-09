"""
lemmatization.py
----------------
NLP concepts implemented here:
  * Lemmatization (WordNet, POS-aware)   -> MAIN normalization of word forms
  * Stemming      (Snowball / Porter2)   -> FALLBACK keyword matching

Difference (good to explain to your professor):
  Lemmatization returns a real dictionary word  : "studies" -> "study"
  Stemming just chops the end of the word        : "studies" -> "studi"
  Lemmas are used for TF-IDF; stems are used for the keyword-overlap score
  that rescues matches when the lemma forms differ ("classify" / "classification").
"""

from functools import lru_cache
from typing import List

from nltk.stem import SnowballStemmer, WordNetLemmatizer

from modules.pos_tagging import to_wordnet_pos


@lru_cache(maxsize=1)
def _lemmatizer() -> WordNetLemmatizer:
    return WordNetLemmatizer()


@lru_cache(maxsize=1)
def _stemmer() -> SnowballStemmer:
    return SnowballStemmer("english")


def lemmatize_token(token: str, spacy_pos: str = "NOUN") -> str:
    """Lemmatize ONE token using its spaCy POS tag ('models' -> 'model')."""
    return _lemmatizer().lemmatize(token, pos=to_wordnet_pos(spacy_pos))


def fix_gerund_pos(token: str, pos: str, next_pos: str = "") -> str:
    """
    Small rule that fixes a well-known tagger weakness.
    Words ending in -ing ("learning", "stemming", "processing") are tagged
    NOUN in one sentence and VERB in another, so the same word could get two
    different lemmas ("stemming" / "stem") and the questions would not match.
    To be CONSISTENT we always lemmatize such words as verbs:
        learning -> learn,  stemming -> stem,  processing -> process
    The same rule is applied to the dataset and to the user's question, so
    "machine learning" and "how do machines learn" give the same lemmas.
    """
    if token.endswith("ing") and len(token) > 4 and pos in ("VERB", "NOUN", "ADJ"):
        return "VERB"
    return pos


def lemmatize_tokens(tokens: List[str], pos_tags: List[str],
                     skip: List[bool] = None) -> List[str]:
    """
    Lemmatize a list of tokens; pos_tags[i] is the spaCy POS of tokens[i].
    skip[i] = True means "keep this token as it is" (used for named entities,
    otherwise 'pandas' would become 'panda').
    """
    skip = skip or [False] * len(tokens)
    lemmas = []
    for i, token in enumerate(tokens):
        if skip[i]:
            lemmas.append(token)
            continue
        next_pos = pos_tags[i + 1] if i + 1 < len(tokens) else ""
        pos = fix_gerund_pos(token, pos_tags[i], next_pos)
        lemmas.append(lemmatize_token(token, pos))
    return lemmas


def stem_token(token: str) -> str:
    """STEMMING of ONE token ('classification' -> 'classif')."""
    return _stemmer().stem(token)


def stem_tokens(tokens: List[str]) -> List[str]:
    """STEMMING of a list of tokens."""
    return [stem_token(t) for t in tokens]
