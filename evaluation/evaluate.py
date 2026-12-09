"""
evaluate.py
-----------
Measures how good the chatbot is, using standard ML metrics.

Run from the project folder:
    python evaluation/evaluate.py

What is measured
  1. Intent classifier        : 5-fold cross-validation on the dataset
                                + accuracy on the independent test questions
  2. Answer retrieval         : accuracy / precision / recall / F1 on the test set
                                (unseen paraphrases + out-of-scope questions)
  3. Rejection quality        : can the bot say "Sorry" for unknown questions?
  4. Ablation study           : what does each NLP component add?
  5. Threshold sweep          : how the confidence threshold changes the result

The test set (evaluation/test_questions.csv) is SEPARATE from the training
dataset: every test question is a new phrasing that does not appear in the dataset.
"""

import sys
from pathlib import Path

                                                               
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import config
from chatbot import QAChatbot
from modules.intent_classifier import IntentClassifier

REJECT = "<REJECTED>"
OUT_OF_SCOPE = "out_of_scope"
lines = []                                                                      


def out(text: str = "") -> None:
    print(text)
    lines.append(text)


                                                                              
def load_test_set(bot: QAChatbot) -> pd.DataFrame:
    """Test queries + the ANSWER that is expected for each one."""
    df = pd.read_csv(config.TEST_SET_PATH).fillna("")
    question_to_answer = dict(zip(bot.store.data["question"], bot.store.data["answer"]))
    df["expected_answer"] = df["expected_question"].map(question_to_answer).fillna(REJECT)
    return df


def raw_predictions(bot: QAChatbot, queries) -> list:
    """Best match + confidence for each query, BEFORE the threshold is applied."""
    results = []
    for q in queries:
        r = bot.get_response(q)
        answer = bot.store.get_answer(r.matched_index) if r.matched_index is not None else REJECT
        results.append((answer, r.confidence, max(r.cosine, r.answer_cosine), r.intent))
    return results


def apply_threshold(raw, threshold: float) -> list:
    """Final answer of the bot for a given threshold (REJECT if confidence is low)."""
    return [a if (c >= threshold and cos >= config.MIN_COSINE) else REJECT
            for a, c, cos, _ in raw]


def overall_accuracy(expected, predicted) -> float:
    return accuracy_score(expected, predicted)


                                                                              
def evaluate_intent_classifier(bot: QAChatbot, test: pd.DataFrame) -> None:
    out("=" * 70)
    out("1. INTENT CLASSIFIER")
    out("=" * 70)

                                                         
    X = [p.feature_text for p in bot.processed_questions]
    y = bot.intents
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    pred = cross_val_predict(IntentClassifier().model, X, y, cv=cv)
    out(f"(a) 5-fold cross-validation on {len(y)} dataset questions")
    out(f"    accuracy = {accuracy_score(y, pred):.3f}")
    out("    NOTE: variants of the same answer can land in train AND test folds,")
    out("    so this number is optimistic. See (b) for an honest estimate.")
    out()

                                    
    in_domain = test[test["expected_intent"] != OUT_OF_SCOPE]
    pred_b = [bot.intent_classifier.predict(
        bot.get_response(q).processed.feature_text)[0] for q in in_domain["query"]]
    out(f"(b) independent test questions ({len(in_domain)} unseen paraphrases)")
    out(f"    accuracy = {accuracy_score(in_domain['expected_intent'], pred_b):.3f}")
    out()
    out(classification_report(in_domain["expected_intent"], pred_b, zero_division=0))


def evaluate_retrieval(bot: QAChatbot, test: pd.DataFrame) -> None:
    out("=" * 70)
    out(f"2. ANSWER RETRIEVAL  (threshold = {bot.threshold})")
    out("=" * 70)
    raw = raw_predictions(bot, test["query"])
    expected = test["expected_answer"].tolist()
    predicted = apply_threshold(raw, bot.threshold)

    in_idx = [i for i, e in enumerate(expected) if e != REJECT]
    ood_idx = [i for i, e in enumerate(expected) if e == REJECT]

                                                     
    top1 = np.mean([raw[i][0] == expected[i] for i in in_idx])
                                                                  
    correct = np.mean([predicted[i] == expected[i] for i in in_idx])
    wrong = np.mean([predicted[i] not in (expected[i], REJECT) for i in in_idx])
    false_reject = np.mean([predicted[i] == REJECT for i in in_idx])
                                               
    rejected = np.mean([predicted[i] == REJECT for i in ood_idx])

    out(f"In-domain test questions   : {len(in_idx)}")
    out(f"  Top-1 retrieval accuracy (no threshold) : {top1:.1%}")
    out(f"  Correct answer returned                 : {correct:.1%}")
    out(f"  Wrong answer returned                   : {wrong:.1%}")
    out(f"  Wrongly rejected (said Sorry)           : {false_reject:.1%}")
    out(f"Out-of-scope test questions: {len(ood_idx)}")
    out(f"  Correctly rejected (said Sorry)         : {rejected:.1%}")
    out(f"  Wrongly answered                        : {1 - rejected:.1%}")
    out()

                                                                        
    labels = sorted(set(expected) | set(predicted))
    p, r, f, _ = precision_recall_fscore_support(
        expected, predicted, labels=labels, average="weighted", zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(
        expected, predicted, labels=labels, average="macro", zero_division=0)
    out("Overall metrics (each answer = one class, rejection = one class)")
    out(f"  Accuracy            : {overall_accuracy(expected, predicted):.3f}")
    out(f"  Precision (weighted): {p:.3f}   Recall (weighted): {r:.3f}   F1 (weighted): {f:.3f}")
    out(f"  Precision (macro)   : {pm:.3f}   Recall (macro)   : {rm:.3f}   F1 (macro)   : {fm:.3f}")
    out()

                                                                                 
    y_true = [e != REJECT for e in expected]
    y_pred = [p_ != REJECT for p_ in predicted]
    bp, br, bf, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    out("Answer-or-reject decision (positive class = 'question is answerable')")
    out(f"  Precision: {bp:.3f}   Recall: {br:.3f}   F1: {bf:.3f}")
    out()

                                                      
    out("Mistakes (first 15):")
    shown = 0
    for i, q in enumerate(test["query"]):
        if predicted[i] != expected[i]:
            exp_q = test["expected_question"][i] or "(should be rejected)"
            got = bot.questions[bot.store.data.index[bot.store.data["answer"] == predicted[i]][0]] \
                if predicted[i] != REJECT else "(rejected)"
            out(f"  - '{q}'  expected: {exp_q}  | got: {got}  | conf={raw[i][1]:.2f}")
            shown += 1
            if shown == 15:
                break
    out()


def ablation_and_sweep(bot: QAChatbot, test: pd.DataFrame) -> None:
    out("=" * 70)
    out("3. ABLATION STUDY  (what does each component add?)")
    out("=" * 70)
    expected = test["expected_answer"].tolist()
    in_idx = [i for i, e in enumerate(expected) if e != REJECT]

    final_w = (config.W_COSINE, config.W_INTENT, config.W_STEM)
                                                    
    configs = [
        ("A. TF-IDF + cosine only",                 (1.0, 0.0, 0.0), 0.0, 0.0),
        ("B. A + intent classification",            (0.8, 0.2, 0.0), 0.0, 0.0),
        ("C. B + stem keyword overlap",             final_w,         0.0, 0.0),
        ("D. C + answer-text matching",             final_w,         config.ANSWER_WEIGHT, 0.0),
        ("E. D + vocabulary coverage (FINAL BOT)",  final_w,         config.ANSWER_WEIGHT,
         config.COVERAGE_POWER),
    ]
    out(f"{'Configuration':42} {'Top-1':>7} {'Best thr':>9} {'Accuracy@best':>14} {'Acc@config':>11}")
    saved = (bot.weights, bot.answer_weight, bot.coverage_power)
    for name, weights, aw, cp in configs:
        bot.weights, bot.answer_weight, bot.coverage_power = weights, aw, cp
        raw = raw_predictions(bot, test["query"])
        top1 = np.mean([raw[i][0] == expected[i] for i in in_idx])
        best_thr, best_acc = 0, -1
        for thr in np.arange(0.05, 0.96, 0.01):
            acc = accuracy_score(expected, apply_threshold(raw, thr))
            if acc > best_acc:
                best_thr, best_acc = thr, acc
        at_config = accuracy_score(expected, apply_threshold(raw, bot.threshold))
        out(f"{name:42} {top1:7.1%} {best_thr:9.2f} {best_acc:14.1%} {at_config:11.1%}")
    bot.weights, bot.answer_weight, bot.coverage_power = saved
    out()

    out("=" * 70)
    out("4. THRESHOLD SWEEP (final bot)")
    out("=" * 70)
    raw = raw_predictions(bot, test["query"])
    ood_idx = [i for i, e in enumerate(expected) if e == REJECT]
    out("(The threshold was chosen on this small test set, so the numbers are a bit")
    out(" optimistic. Add more test questions to evaluation/test_questions.csv for a")
    out(" more reliable estimate.)")
    out(f"{'Threshold':>9} {'Correct answers':>16} {'Wrong answers':>14} {'False rejects':>14} {'OOD rejected':>13} {'Accuracy':>9}")
    for thr in [0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]:
        pred = apply_threshold(raw, thr)
        c = np.mean([pred[i] == expected[i] for i in in_idx])
        w = np.mean([pred[i] not in (expected[i], REJECT) for i in in_idx])
        fr = np.mean([pred[i] == REJECT for i in in_idx])
        rj = np.mean([pred[i] == REJECT for i in ood_idx])
        acc = accuracy_score(expected, pred)
        mark = "  <-- config" if abs(thr - bot.threshold) < 1e-9 else ""
        out(f"{thr:9.2f} {c:16.1%} {w:14.1%} {fr:14.1%} {rj:13.1%} {acc:9.1%}{mark}")
    out()


def main() -> None:
    print("Loading chatbot ...")
    bot = QAChatbot()
    test = load_test_set(bot)
    out(f"Dataset : {len(bot.store)} questions, {bot.store.data['answer'].nunique()} unique answers, "
        f"{len(set(bot.intents))} intents")
    out(f"Test set: {len(test)} questions "
        f"({(test['expected_intent'] != OUT_OF_SCOPE).sum()} in-domain paraphrases, "
        f"{(test['expected_intent'] == OUT_OF_SCOPE).sum()} out-of-scope)")
    out()
    evaluate_intent_classifier(bot, test)
    evaluate_retrieval(bot, test)
    ablation_and_sweep(bot, test)

    config.REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved to: {config.REPORT_PATH}")


if __name__ == "__main__":
    main()
