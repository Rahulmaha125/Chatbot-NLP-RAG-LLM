"""
intent_classifier.py
--------------------
NLP/ML concept implemented here: Intent Classification.

Intent = the TOPIC / category of a question
         (ai_basics, machine_learning, deep_learning, nlp, python,
          data_science, greeting, about_bot ...)

How it is used in the chatbot:
  The classifier (TF-IDF + Logistic Regression) is trained on the dataset
  questions and their `intent` column. For a new question it returns the
  probability of every intent. A dataset question whose intent has a HIGH
  probability gets a bonus in the final confidence score, so answers from the
  wrong topic are pushed down (e.g. "What is a tree?" in ML vs. Python).
"""

from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from modules.vectorization import feature_analyzer


class IntentClassifier:
    def __init__(self):
        self.model = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer=feature_analyzer, sublinear_tf=True)),
            ("clf", LogisticRegression(C=config.INTENT_C, max_iter=2000,
                                       random_state=config.RANDOM_STATE)),
        ])
        self.classes_: List[str] = []

    def fit(self, feature_texts: List[str], intents: List[str]) -> "IntentClassifier":
        """Train on (processed question, intent) pairs."""
        self.model.fit(feature_texts, intents)
        self.classes_ = list(self.model.classes_)
        return self

    def predict_proba(self, feature_text: str) -> Dict[str, float]:
        """Probability of every intent for one processed question."""
        probs = self.model.predict_proba([feature_text])[0]
        return dict(zip(self.classes_, probs))

    def predict(self, feature_text: str) -> Tuple[str, float]:
        """Most likely intent and its probability."""
        proba = self.predict_proba(feature_text)
        intent = max(proba, key=proba.get)
        return intent, proba[intent]

    def probability_for(self, feature_text: str, candidate_intents: List[str]) -> np.ndarray:
        """
        For EVERY dataset question return the probability of ITS intent.
        Used by the confidence formula.
        """
        proba = self.predict_proba(feature_text)
        return np.array([proba.get(i, 0.0) for i in candidate_intents])
