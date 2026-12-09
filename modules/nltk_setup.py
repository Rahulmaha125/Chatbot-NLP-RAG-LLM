"""
nltk_setup.py
-------------
Downloads the NLTK data packages the first time the chatbot runs
(only when they are missing). Needs an internet connection ONE time.
"""

import nltk

                                                                    
_PACKAGES = [
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("punkt", "tokenizers/punkt"),
    ("stopwords", "corpora/stopwords"),
    ("wordnet", "corpora/wordnet"),
    ("omw-1.4", "corpora/omw-1.4"),
]


def ensure_nltk_data() -> None:
    for package, path in _PACKAGES:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


if __name__ == "__main__":
    ensure_nltk_data()
    print("NLTK data is ready.")
