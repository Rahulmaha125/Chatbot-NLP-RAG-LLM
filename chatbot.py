"""
chatbot.py
----------
The QAChatbot class connects every module:

  User input -> text pipeline -> typo correction -> sentence embedding ->
  dense retrieval over cached Q&A vectors -> threshold check -> CSV answer.
"""

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional

import config
from modules.answer_retrieval import AnswerStore
from modules.answer_generator import GroqAnswerGenerator
from modules.lemmatization import stem_tokens
from modules.nltk_setup import ensure_nltk_data
from modules import preprocessing as prep
from modules.pipeline import ProcessedText, process_text
from modules.retriever import AnswerRetriever, RetrievedAnswer
from modules.spell_correction import correct_tokens


def _question_key(text: str) -> str:
    normalized = prep.normalize_text(prep.clean_text(text))
    return " ".join(prep.remove_punctuation(prep.to_lowercase(normalized)).split())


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
                 verbose: bool = False, use_llm: bool = True,
                 answer_generator: Optional[GroqAnswerGenerator] = None):
        if answer_generator is not None and not use_llm:
            raise ValueError("An answer generator cannot be set when use_llm is False.")
        self.answer_generator = answer_generator
        if use_llm and self.answer_generator is None:
            self.answer_generator = GroqAnswerGenerator()

        ensure_nltk_data()
        self.threshold = threshold
        self.store = AnswerStore(dataset_path)
        self.questions = self.store.questions
        self.intents = self.store.intents
        self.exact_question_indices: Dict[str, int] = {}
        for index, question in enumerate(self.questions):
            self.exact_question_indices.setdefault(_question_key(question), index)

        processed_texts = [process_text(q) for q in self.questions]
        processed_texts.extend(
            process_text(answer)
            for answer in dict.fromkeys(self.store.data["answer"])
        )
        self.vocabulary = {
            word for processed in processed_texts for word in processed.lemmas
        }
        self.retriever = AnswerRetriever(
            questions=self.questions,
            answers=self.store.data["answer"].tolist(),
            intents=self.intents,
            model_name=config.EMBEDDING_MODEL,
            index_path=config.VECTOR_INDEX_PATH,
        )

        if verbose:
            print(f"[info] {len(self.store)} questions | "
                  f"{len(set(self.intents))} intents | "
                  f"retrieval model: {config.EMBEDDING_MODEL} | "
                  f"answer model: {config.GROQ_MODEL if use_llm else 'disabled'}")

                                                                        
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

        exact_index = self.exact_question_indices.get(_question_key(text))
        if exact_index is not None:
            matches = [
                RetrievedAnswer(
                    index=exact_index,
                    question=self.questions[exact_index],
                    answer=self.store.get_answer(exact_index),
                    intent=self.intents[exact_index],
                    score=1.0,
                )
            ]
        else:
            query_text = self._correct_spelling(processed, processed.normalized)
            matches = self.retriever.retrieve(
                query_text,
                top_k=config.RETRIEVAL_TOP_K,
            )

        best = matches[0]
        top = []
        context = []
        seen_answers = set()
        for match in matches:
            if match.answer in seen_answers:
                continue
            seen_answers.add(match.answer)
            context.append(match)
            top.append((match.question, match.score))

        base = dict(confidence=best.score, cosine=best.score, answer_cosine=0.0,
                    coverage=1.0, intent=best.intent, intent_prob=0.0,
                    matched_question=best.question, matched_index=best.index,
                    top_matches=top, processed=processed)

        if best.score < self.threshold:
            return Response("low_confidence", config.NO_ANSWER_MESSAGE, **base)

        answer = best.answer
        if self.answer_generator is not None:
            answer = self.answer_generator.generate(text, context)
        return Response("answer", answer, **base)

    def _correct_spelling(self, processed: ProcessedText, query: str) -> str:
        """Correct known typos and return the text used for semantic retrieval."""
        original_lemmas = list(processed.lemmas)
        lemmas, changes = correct_tokens(processed.lemmas, self.vocabulary)
        if not changes:
            return query

        for token, lemma in zip(processed.filtered, original_lemmas):
            replacement = changes.get(lemma)
            if replacement:
                query = re.sub(
                    rf"\b{re.escape(token)}\b",
                    replacement,
                    query,
                    flags=re.IGNORECASE,
                )
        processed.corrections = changes
        processed.lemmas = lemmas
        processed.stems = stem_tokens(lemmas)
        processed.features = [changes.get(f, f) for f in processed.features]
        return query
