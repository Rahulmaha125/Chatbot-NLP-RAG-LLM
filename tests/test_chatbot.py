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

import tempfile
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

import config
from chatbot import QAChatbot
from main import is_exit_command
from modules.answer_generator import GroqAnswerGenerator
from modules import lemmatization as lem
from modules import ner, pos_tagging
from modules import preprocessing as prep
from modules import tokenization as tok
from modules.pipeline import process_text
from modules.retriever import AnswerRetriever, RetrievedAnswer
from modules.spacy_loader import make_doc


class StubEmbeddingModel:
    def __init__(self):
        self.calls = 0

    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
        self.calls += 1
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "machine learning" in lowered:
                vectors.append([1.0, 0.0])
            elif "artificial intelligence" in lowered:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.5, 0.5])
        return np.asarray(vectors, dtype=np.float32)


class TestAnswerRetriever(unittest.TestCase):
    def test_retrieves_the_semantically_closest_dataset_row(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            retriever = AnswerRetriever(
                questions=["What is machine learning?", "What is artificial intelligence?"],
                answers=["Learns patterns from data.", "Machines perform intelligent tasks."],
                intents=["machine_learning", "ai_basics"],
                model_name="stub",
                index_path=Path(temp_dir) / "index.npz",
                model=StubEmbeddingModel(),
            )

            results = retriever.retrieve("Explain machine learning", top_k=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].intent, "machine_learning")
        self.assertAlmostEqual(results[0].score, 1.0)

    def test_rebuilds_cached_vectors_when_dataset_changes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = Path(temp_dir) / "index.npz"
            model = StubEmbeddingModel()
            common = {
                "answers": ["Learns patterns from data."],
                "intents": ["machine_learning"],
                "model_name": "stub",
                "index_path": index_path,
                "model": model,
            }
            AnswerRetriever(questions=["What is machine learning?"], **common)
            calls_after_first_build = model.calls
            AnswerRetriever(questions=["What is machine learning?"], **common)
            self.assertEqual(model.calls, calls_after_first_build)

            retriever = AnswerRetriever(
                questions=["What is machine learning with data?"],
                **common,
            )

        self.assertGreater(model.calls, calls_after_first_build)
        self.assertEqual(len(retriever.embeddings), 1)


class TestGroqAnswerGenerator(unittest.TestCase):
    def test_sends_retrieved_context_and_returns_generated_answer(self):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ML learns patterns from data.")
                )
            ]
        )
        generator = GroqAnswerGenerator(model_name="test-model", client=client)
        context = [
            RetrievedAnswer(
                index=2,
                question="What is machine learning?",
                answer="It learns patterns from data.",
                intent="machine_learning",
                score=0.91,
            )
        ]

        answer = generator.generate("Explain ML", context)

        self.assertEqual(answer, "ML learns patterns from data.")
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "test-model")
        self.assertIn("It learns patterns from data.", request["messages"][1]["content"])

    def test_rejects_empty_retrieved_context(self):
        generator = GroqAnswerGenerator(client=Mock())
        with self.assertRaises(ValueError):
            generator.generate("What is ML?", [])

    def test_requires_api_key_without_an_injected_client(self):
        with patch.dict("os.environ", {"GROQ_API_KEY": ""}):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                GroqAnswerGenerator()

    @patch("modules.answer_generator.Groq")
    def test_reads_api_key_from_environment(self, groq_client):
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}):
            generator = GroqAnswerGenerator()

        groq_client.assert_called_once_with(api_key="test-key")
        self.assertIs(generator.client, groq_client.return_value)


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
        cls.bot = QAChatbot(use_llm=False)

    def answer_of(self, question):
        """Answer of a question that is stored in the dataset."""
        data = self.bot.store.data
        return data.loc[data["question"] == question, "answer"].iloc[0]

    def assert_answers(self, user_question, dataset_question):
        r = self.bot.get_response(user_question)
        self.assertEqual(r.status, "answer", f"'{user_question}' was rejected ({r.confidence:.2f})")
        self.assertEqual(r.message, self.answer_of(dataset_question), user_question)


class TestQuestionVariations(ChatbotTestCase):
    def test_generated_response_uses_retrieved_context(self):
        generator = Mock()
        generator.generate.return_value = "A grounded generated answer."

        with patch.object(self.bot, "answer_generator", generator):
            response = self.bot.get_response("What is machine learning?")

        self.assertEqual(response.message, "A grounded generated answer.")
        generator.generate.assert_called_once()
        _, retrieved_context = generator.generate.call_args.args
        self.assertEqual(
            retrieved_context[0].answer,
            self.answer_of("What is machine learning?"),
        )

    def test_exact_question(self):
        r = self.bot.get_response("What is machine learning?")
        self.assertEqual(r.status, "answer")
        self.assertGreaterEqual(r.confidence, self.bot.threshold)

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
        strict = QAChatbot(threshold=0.99, use_llm=False)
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
