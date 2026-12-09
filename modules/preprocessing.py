"""
preprocessing.py
----------------
NLP concepts implemented here:
  1. Text Cleaning
  2. Text Normalization (contractions + abbreviations)
  3. Lowercasing
  4. Punctuation Removal

Every function takes a string (or token) and returns a string (or token),
so they are easy to test and reuse.
"""

import re
import string

import config

                                                                             
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
                                                                        
                                                                          
_ALLOWED_RE = re.compile(r"[^a-zA-Z0-9\s\-'/.,?!+]")
_SPACES_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """
    TEXT CLEANING
    Removes noise from the raw user input:
      * URLs and e-mail addresses
      * emojis / special symbols such as @ # $ % ^ & * ( ) [ ] { } < > | ~
      * repeated spaces, tabs and new lines
    The ORIGINAL CASE is kept on purpose, because POS tagging and NER work
    better when "Python" and "TensorFlow" still start with a capital letter.
    """
    text = str(text).replace("’", "'").replace("‘", "'")                             
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _ALLOWED_RE.sub(" ", text)
    text = _SPACES_RE.sub(" ", text)
    return text.strip()


def normalize_text(text: str) -> str:
    """
    TEXT NORMALIZATION
    Brings different spellings of the same thing to one standard form:
      * curly quotes -> straight quotes  (what’s -> what's)
      * contractions   what's -> what is,  don't -> do not
      * abbreviations  ML -> machine learning,  NLP -> natural language processing
      * phrases        "tf idf" / "tfidf" -> "tf-idf"
    Words are matched case-insensitively but the case of other words is kept.
    """
    text = text.replace("’", "'").replace("‘", "'")

                                                                       
    for pattern, replacement in config.PHRASE_NORMALIZATION.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    words = []
    for word in text.split():
                                                                              
        core = word.strip(string.punctuation.replace("/", ""))
        key = core.lower()

        if key in config.CONTRACTIONS:
            replacement = config.CONTRACTIONS[key]
        elif key in config.ABBREVIATIONS:
            replacement = config.ABBREVIATIONS[key]
        elif key.endswith("s") and len(key) > 3 and key[:-1] in config.ABBREVIATIONS:
            replacement = config.ABBREVIATIONS[key[:-1]]                              
        else:
            words.append(word)
            continue

                                                                         
        start = word.find(core) if core else 0
        prefix, suffix = word[:start], word[start + len(core):]
        words.append(prefix + replacement + suffix)

    return " ".join(words)


def to_lowercase(text: str) -> str:
    """LOWERCASING: 'AI', 'Ai' and 'ai' all become 'ai'."""
    return text.lower()


def remove_punctuation(text: str) -> str:
    """
    PUNCTUATION REMOVAL (for a whole string).
    Hyphens and apostrophes INSIDE a word are kept ("scikit-learn", "k-nearest"),
    all other punctuation is replaced by a space.
    """
    text = re.sub(r"(?<![A-Za-z0-9])[-'/]|[-'/](?![A-Za-z0-9])", " ", text)
    text = re.sub(r"[^\w\s\-'/+]", " ", text)
    return _SPACES_RE.sub(" ", text).strip()


def is_punctuation_token(token: str) -> bool:
    """True when a token consists only of punctuation characters (e.g. '?', '...')."""
    return all(ch in string.punctuation or ch.isspace() for ch in token)
