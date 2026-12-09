"""
chatbot.py
----------
The QAChatbot class connects every module:

  User input -> text pipeline (clean, normalize, tokenize, POS, NER,
  stopwords, lemmas, stems) -> intent classification -> TF-IDF vector ->
  cosine similarity with every dataset question -> confidence score ->
  threshold check -> answer retrieval.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

import config
from modules.answer_retrieval import AnswerStore
from modules.intent_classifier import IntentClassifier
from modules.nltk_setup import ensure_nltk_data
from modules.pipeline import ProcessedText, process_text
from modules.lemmatization import stem_tokens
from modules.similarity import combine_scores, cosine_scores, stem_overlap_scores
from modules.spell_correction import correct_tokens, vocabulary_coverage
from modules.vectorization import TfidfEncoder


@dataclass
class Response:
    """Everything the chatbot knows about one reply (the terminal prints it)."""
    status: str                                                                    
    message: str                                                  
    confidence: float = 0.0
    cosine: float = 0.0                                                
    answer_cosine: float = 0.0                                            
    coverage: float = 1.0                                                               
    intent: Optional[str] = None                                                    
    intent_prob: float = 0.0
    matched_question: Optional[str] = None
    matched_index: Optional[int] = None
    top_matches: List[tuple] = field(default_factory=list)                                  
    processed: Optional[ProcessedText] = None


class QAChatbot:
    def __init__(self, dataset_path=config.DATASET_PATH,
                 threshold: float = config.CONFIDENCE_THRESHOLD,
                 weights: tuple = (config.W_COSINE, config.W_INTENT, config.W_STEM),
                 answer_weight: float = config.ANSWER_WEIGHT,
                 coverage_power: float = config.COVERAGE_POWER,
                 verbose: bool = False):
        ensure_nltk_data()
        self.threshold = threshold
        self.weights = weights
        self.answer_weight = answer_weight
        self.coverage_power = coverage_power

                         
        self.store = AnswerStore(dataset_path)
        self.questions = self.store.questions
        self.intents = self.store.intents

                                                                 
        self.processed_questions = [process_text(q) for q in self.questions]
        feature_texts = [p.feature_text for p in self.processed_questions]
        self.question_stems = [set(p.stems) for p in self.processed_questions]

                                                                               
                                                            
        unique_answers = list(dict.fromkeys(self.store.data["answer"]))
        answer_index = {a: i for i, a in enumerate(unique_answers)}
        self.row_to_answer = np.array([answer_index[a] for a in self.store.data["answer"]])
        processed_answers = [process_text(a) for a in unique_answers]
        self.answer_encoder = TfidfEncoder()
        self.answer_matrix = self.answer_encoder.fit([p.feature_text for p in processed_answers])

                                                                            
        self.vocabulary = {w for p in self.processed_questions + processed_answers
                           for w in p.lemmas}

                                        
        self.intent_classifier = IntentClassifier().fit(feature_texts, self.intents)

                                                   
        self.encoder = TfidfEncoder()
        self.matrix = self.encoder.fit(feature_texts)

        if verbose:
            print(f"[info] {len(self.store)} questions | "
                  f"{len(set(self.intents))} intents | "
                  f"{self.encoder.vocabulary_size} TF-IDF features")

                                                                        
    def get_response(self, user_input: str) -> Response:
        """Main function: user text in, Response out."""

                                                                        
        if user_input is None or not str(user_input).strip():
            return Response("invalid", "Please type a question. Your input was empty.")

        text = str(user_input).strip()[:config.MAX_INPUT_LENGTH]
        if not any(ch.isalpha() for ch in text):
            return Response("invalid", "I could not find any words in your input. "
                                       "Please ask a question using words.")

                                                                         
        processed = process_text(text)
        if processed.is_empty:
            return Response("invalid", "Your question is too general for me. "
                                       "Please add a topic, e.g. 'What is machine learning?'",
                            processed=processed)

                                                                             
        self._correct_spelling(processed)

                                                                          
        feature_text = processed.feature_text
        intent, intent_prob = self.intent_classifier.predict(feature_text)
        candidate_intent_prob = self.intent_classifier.probability_for(feature_text, self.intents)

                                                                           
        query_vector = self.encoder.transform([feature_text])
        cosine = cosine_scores(query_vector, self.matrix)
        answer_cosine = cosine_scores(self.answer_encoder.transform([feature_text]),
                                      self.answer_matrix)[self.row_to_answer]

                                                                            
        stem = stem_overlap_scores(processed.stems, self.question_stems)
        confidence = combine_scores(cosine, answer_cosine, candidate_intent_prob, stem,
                                    self.weights, self.answer_weight)

                                                               
        coverage = vocabulary_coverage(processed.lemmas, self.vocabulary)
        confidence = confidence * (coverage ** self.coverage_power)

                                                                            
        best = int(np.argmax(confidence))
        best_conf, best_cos = float(confidence[best]), float(cosine[best])
        best_ans_cos = float(answer_cosine[best])
        order = np.argsort(confidence)[::-1]
        top = []
        seen_answers = set()
        for i in order:                                                       
            ans = self.store.get_answer(int(i))
            if ans in seen_answers:
                continue
            seen_answers.add(ans)
            top.append((self.questions[int(i)], float(confidence[i])))
            if len(top) == 3:
                break

        base = dict(confidence=best_conf, cosine=best_cos, answer_cosine=best_ans_cos,
                    coverage=coverage, intent=intent,
                    intent_prob=float(intent_prob), matched_question=self.questions[best],
                    matched_index=best, top_matches=top, processed=processed)

                                                                             
        if max(best_cos, best_ans_cos) < config.MIN_COSINE or best_conf < self.threshold:
            return Response("low_confidence", config.NO_ANSWER_MESSAGE, **base)

                                                                             
        return Response("answer", self.store.get_answer(best), **base)

                                                                        
    def _correct_spelling(self, processed: ProcessedText) -> None:
        """Replace misspelled words (in place) by the closest dataset word."""
        lemmas, changes = correct_tokens(processed.lemmas, self.vocabulary)
        if not changes:
            return
        processed.corrections = changes
        processed.lemmas = lemmas
        processed.stems = stem_tokens(lemmas)
        processed.features = [changes.get(f, f) for f in processed.features]
