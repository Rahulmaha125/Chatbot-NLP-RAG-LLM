"""
Evaluate dense answer retrieval on unseen paraphrases and out-of-scope queries.

Run from the project folder:
    python evaluation/evaluate.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import config
from chatbot import QAChatbot

REJECT = "<REJECTED>"
OUT_OF_SCOPE = "out_of_scope"
lines = []


def out(text: str = "") -> None:
    print(text)
    lines.append(text)


def load_test_set(bot: QAChatbot) -> pd.DataFrame:
    df = pd.read_csv(config.TEST_SET_PATH).fillna("")
    question_to_answer = dict(zip(bot.store.data["question"], bot.store.data["answer"]))
    df["expected_answer"] = df["expected_question"].map(question_to_answer).fillna(REJECT)
    return df


def raw_predictions(bot: QAChatbot, queries) -> list:
    results = []
    for query in queries:
        response = bot.get_response(query)
        answer = (
            bot.store.get_answer(response.matched_index)
            if response.matched_index is not None
            else REJECT
        )
        results.append((answer, response.confidence, response.matched_question))
    return results


def apply_threshold(raw, threshold: float) -> list:
    return [
        answer if score >= threshold else REJECT
        for answer, score, _ in raw
    ]


def evaluate_retrieval(bot: QAChatbot, test: pd.DataFrame) -> None:
    expected = test["expected_answer"].tolist()
    raw = raw_predictions(bot, test["query"])
    predicted = apply_threshold(raw, bot.threshold)

    in_domain = [i for i, answer in enumerate(expected) if answer != REJECT]
    out_of_scope = [i for i, answer in enumerate(expected) if answer == REJECT]
    top1 = np.mean([raw[i][0] == expected[i] for i in in_domain])
    correct = np.mean([predicted[i] == expected[i] for i in in_domain])
    wrong = np.mean([
        predicted[i] not in (expected[i], REJECT) for i in in_domain
    ])
    false_reject = np.mean([predicted[i] == REJECT for i in in_domain])
    correctly_rejected = np.mean([predicted[i] == REJECT for i in out_of_scope])

    out("=" * 68)
    out(f"DENSE RETRIEVAL EVALUATION (threshold = {bot.threshold:.2f})")
    out("=" * 68)
    out(f"Top-1 retrieval accuracy (in-domain, no threshold): {top1:.1%}")
    out(f"Correct answers returned:                         {correct:.1%}")
    out(f"Wrong answers returned:                           {wrong:.1%}")
    out(f"In-domain questions rejected:                     {false_reject:.1%}")
    out(f"Out-of-scope questions correctly rejected:        {correctly_rejected:.1%}")
    out(f"Overall accuracy:                                  {accuracy_score(expected, predicted):.1%}")

    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, predicted, average="weighted", zero_division=0
    )
    out(f"Weighted precision / recall / F1:                 {precision:.3f} / {recall:.3f} / {f1:.3f}")

    out()
    out("Threshold sweep:")
    out(f"{'Threshold':>9} {'Accuracy':>10} {'Correct in-domain':>19} {'OOD rejected':>14}")
    for threshold in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        trial = apply_threshold(raw, threshold)
        trial_correct = np.mean([trial[i] == expected[i] for i in in_domain])
        trial_rejected = np.mean([trial[i] == REJECT for i in out_of_scope])
        marker = "  <-- configured" if abs(threshold - bot.threshold) < 1e-9 else ""
        out(
            f"{threshold:9.2f} {accuracy_score(expected, trial):10.1%} "
            f"{trial_correct:19.1%} {trial_rejected:14.1%}{marker}"
        )

    out()
    out("First 15 mismatches:")
    shown = 0
    for i, query in enumerate(test["query"]):
        if predicted[i] != expected[i]:
            expected_question = test["expected_question"].iloc[i] or "(should be rejected)"
            matched_question = raw[i][2] or "(no match)"
            out(
                f"- {query!r} | expected: {expected_question} | "
                f"matched: {matched_question} | score={raw[i][1]:.3f}"
            )
            shown += 1
            if shown == 15:
                break


def main() -> None:
    out("Loading chatbot and local embedding index ...")
    bot = QAChatbot(use_llm=False)
    test = load_test_set(bot)
    in_domain_count = (test["expected_intent"] != OUT_OF_SCOPE).sum()
    out(
        f"Dataset: {len(bot.store)} Q&A rows | "
        f"test set: {len(test)} ({in_domain_count} in-domain, "
        f"{len(test) - in_domain_count} out-of-scope)"
    )
    out()
    evaluate_retrieval(bot, test)
    config.REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport saved to: {config.REPORT_PATH}")


if __name__ == "__main__":
    main()
