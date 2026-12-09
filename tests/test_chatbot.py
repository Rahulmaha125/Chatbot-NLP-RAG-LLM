"""
test_chatbot.py
---------------
Automatic tests for the chatbot.  Run from the project folder:

    python -m unittest discover -s tests -v

Groups of tests
  1. NLP modules      (cleaning, normalization, tokenization, lemmatization ...)
  2. Dataset          (size, columns, intents)
  3. Question variations (same meaning, different words -> same answer)
  4. Unknown questions   (bot must say "Sorry ...")
  5. Edge cases          (empty input, symbols, very long input ...)
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

import config
from chatbot import QAChatbot
from main import is_exit_command
from modules import lemmatization as lem
from modules import ner, pos_tagging
from modules import preprocessing as prep
from modules import tokenization as tok
from modules.pipeline import process_text
from modules.spacy_loader import make_doc


                                                                              
class TestNLPModules(unittest.TestCase):
    def test_clean_text_removes_noise(self):
        cleaned = prep.clean_text("What   is   AI??  https://example.com  @@@ ###")
        self.assertNotIn("http", cleaned)
        self.assertNotIn("@", cleaned)
        self.assertNotIn("  ", cleaned)

    def test_normalization_expands_contractions_and_abbreviations(self):
        self.assertEqual(prep.normalize_text("What's ML?"), "what is machine learning?")
        self.assertIn("natural language processing", prep.normalize_text("define NLP"))
        self.assertIn("tf-idf", prep.normalize_text("what is tf idf"))

    def test_lowercasing_and_punctuation_removal(self):
        self.assertEqual(prep.to_lowercase("PyThon"), "python")
        self.assertEqual(prep.remove_punctuation("Hello, world!!"), "Hello world")
        self.assertIn("scikit-learn", prep.remove_punctuation("scikit-learn?"))

    def test_tokenization(self):
        self.assertEqual(tok.tokenize("What is NLP?"), ["What", "is", "NLP", "?"])
                                                              
        self.assertEqual(tok.tokenize("k-means"), ["k", "means"])
        self.assertEqual(tok.tokenize("scikit-learn"), ["scikit-learn"])

    def test_stopword_removal(self):
        tokens = ["what", "is", "the", "difference", "between", "stemming"]
        result = tok.remove_stopwords(tokens)
        self.assertNotIn("what", result)
        self.assertNotIn("the", result)
        self.assertIn("stemming", result)
        self.assertIn("between", result)                                        

    def test_lemmatization_and_stemming(self):
        self.assertEqual(lem.lemmatize_token("models", "NOUN"), "model")
        self.assertEqual(lem.lemmatize_token("studies", "VERB"), "study")
        self.assertEqual(lem.stem_token("classification"), "classif")
                                             
        self.assertEqual(process_text("What is machine learning?").lemmas[-1], "learn")
        self.assertEqual(process_text("How do machines learn?").lemmas[-1], "learn")

    def test_pos_tagging(self):
        doc = make_doc(tok.tokenize("Python is a popular language"))
        tags = dict(pos_tagging.get_pos_tags(doc))
        self.assertEqual(tags["Python"], "PROPN")
        self.assertEqual(tags["language"], "NOUN")

    def test_ner_finds_technical_and_general_entities(self):
        doc = make_doc(tok.tokenize("Who made TensorFlow at Google ?"))
        entities = dict(ner.get_entities(doc))
        self.assertEqual(entities.get("TensorFlow"), "TECH")
        self.assertEqual(entities.get("Google"), "ORG")

    def test_entities_are_not_lemmatized(self):
        self.assertIn("pandas", process_text("How do I use Pandas?").lemmas)

    def test_pipeline_output_fields(self):
        p = process_text("What's the difference between stemming and lemmatization?")
        self.assertTrue(p.tokens and p.pos_tags and p.lemmas and p.stems)
        self.assertEqual(p.features, ["difference", "between", "stem", "lemmatization"])
        self.assertFalse(p.is_empty)


                                                                              
class TestDataset(unittest.TestCase):
    def test_dataset_structure(self):
        df = pd.read_csv(config.DATASET_PATH)
        self.assertEqual(list(df.columns), ["question", "answer", "intent"])
        self.assertGreaterEqual(len(df), 100)
        self.assertGreaterEqual(df["answer"].nunique(), 100)
        self.assertFalse(df.isnull().any().any())
                                                      
        self.assertGreaterEqual(df.groupby("answer").size().min(), 3)


                                                                              
class ChatbotTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = QAChatbot()

    def answer_of(self, question):
        """Answer of a question that is stored in the dataset."""
        data = self.bot.store.data
        return data.loc[data["question"] == question, "answer"].iloc[0]

    def assert_answers(self, user_question, dataset_question):
        r = self.bot.get_response(user_question)
        self.assertEqual(r.status, "answer", f"'{user_question}' was rejected ({r.confidence:.2f})")
        self.assertEqual(r.message, self.answer_of(dataset_question), user_question)


class TestQuestionVariations(ChatbotTestCase):
    def test_exact_question(self):
        r = self.bot.get_response("What is machine learning?")
        self.assertEqual(r.status, "answer")
        self.assertGreater(r.confidence, 0.9)

    def test_different_phrasings_give_same_answer(self):
        phrasings = [
            "what is machine learning",
            "WHAT IS MACHINE LEARNING???",
            "What's ML?",
            "tell me what ML is",
            "Can you please explain machine learning to me?",
            "machine learning meaning",
        ]
        for question in phrasings:
            self.assert_answers(question, "What is machine learning?")

    def test_abbreviations_and_plurals(self):
        self.assert_answers("explain CNN", "What is a convolutional neural network?")
        self.assert_answers("what is the idea behind SVMs", "What is a support vector machine?")

    def test_hyphen_and_space_variants(self):
        self.assert_answers("how does k means clustering work", "What is k-means clustering?")
        self.assert_answers("how does tf idf work", "What is TF-IDF?")

    def test_difference_questions(self):
        self.assert_answers("how are stemming and lemmatization different",
                            "What is the difference between stemming and lemmatization?")
        self.assert_answers("tuple vs list in python",
                            "What is the difference between a list and a tuple in Python?")

    def test_entity_keeps_similar_questions_apart(self):
        self.assert_answers("Who developed PyTorch?", "What is PyTorch?")
        self.assert_answers("Who developed TensorFlow?", "What is TensorFlow?")

    def test_spelling_mistakes(self):
        self.assert_answers("what is machin lerning", "What is machine learning?")

    def test_greetings_and_small_talk(self):
        self.assert_answers("hello", "Hello")
        self.assert_answers("thanks", "Thank you")
        self.assert_answers("who are you", "Who are you?")

    def test_response_has_confidence_and_intent(self):
        r = self.bot.get_response("What is overfitting?")
        self.assertEqual(r.intent, "machine_learning")
        self.assertTrue(0.0 <= r.confidence <= 1.0)
        self.assertIsNotNone(r.matched_question)


class TestUnknownQuestions(ChatbotTestCase):
    def test_unknown_questions_are_rejected(self):
        unknown = [
            "What is the capital of France?",
            "Who won the cricket world cup?",
            "How do I bake a chocolate cake?",
            "What is Java?",
            "Tell me a joke",
            "What is the weather today?",
            "How do I cook pasta using Python?",
        ]
        for question in unknown:
            r = self.bot.get_response(question)
            self.assertEqual(r.status, "low_confidence", question)
            self.assertEqual(r.message, config.NO_ANSWER_MESSAGE)

    def test_threshold_is_configurable(self):
        strict = QAChatbot(threshold=0.99)
        r = strict.get_response("how do i make a virtual env")
        self.assertEqual(r.status, "low_confidence")


class TestEdgeCases(ChatbotTestCase):
    def test_empty_and_blank_input(self):
        for text in ["", "   ", "\n\t", None]:
            self.assertEqual(self.bot.get_response(text).status, "invalid", repr(text))

    def test_only_symbols_or_numbers(self):
        for text in ["???", "!!!!", "@#$%^&*", "12345", "...", "😀😀😀"]:
            self.assertEqual(self.bot.get_response(text).status, "invalid", repr(text))

    def test_very_long_input_does_not_crash(self):
        r = self.bot.get_response("What is machine learning? " * 500)
        self.assertIn(r.status, ("answer", "low_confidence"))

    def test_special_characters_and_code_like_input(self):
        for text in ["SELECT * FROM users; DROP TABLE x;", "<script>alert(1)</script> what is AI?",
                     "what is AI?\n\n\nplease", "wHaT iS dEeP lEaRnInG"]:
            r = self.bot.get_response(text)
            self.assertIn(r.status, ("answer", "low_confidence", "invalid"))

    def test_stopword_only_input(self):
        r = self.bot.get_response("what is the")
        self.assertIn(r.status, ("low_confidence", "invalid"))

    def test_non_english_input(self):
        r = self.bot.get_response("मशीन लर्निंग म्हणजे काय")
        self.assertIn(r.status, ("low_confidence", "invalid"))

    def test_exit_commands(self):
        for text in ["exit", "quit", "bye", "Bye!", "  QUIT ", "goodbye"]:
            self.assertTrue(is_exit_command(text), text)
        self.assertFalse(is_exit_command("what is exit code"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
