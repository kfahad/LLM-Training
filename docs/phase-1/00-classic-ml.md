# 1.1 — Classic ML Intuition

Before neural nets, learn the vocabulary that applies to *every* model — including
LLMs. These ideas are how you tell "it learned" from "it cheated."

---

## The core setup: train / validation / test split
You split your data into three buckets:
- **Train** (~80%) — the model learns from this.
- **Validation** (~10%) — you tune choices (learning rate, model size) against this.
- **Test** (~10%) — touched **once**, at the very end, to report honest performance.

**Why:** a model that sees the test data is like a student who saw the exam — the
score is meaningless. The test set simulates "new data it has never seen."

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

---

## Overfitting vs underfitting (the central tension)
- **Underfitting** — model too simple, fails even on training data. (High bias.)
- **Overfitting** — model **memorizes** training data, including its noise, and
  fails on new data. (High variance.)

The tell-tale sign:
```
train accuracy 99%  /  test accuracy 70%   → OVERFITTING (big gap)
train accuracy 72%  /  test accuracy 70%   → healthy (small gap)
```
You want the smallest gap at the highest test score.

### Regularization = anti-overfitting tools
Techniques that stop a model from memorizing:
- **L1/L2 (weight decay)** — penalize large weights so the model stays "simple."
- **Dropout** — randomly zero out neurons during training (neural nets).
- **Early stopping** — quit when validation loss stops improving.
- **More data** — the most reliable fix of all.

---

## Loss functions — "how wrong are we?"
A single number the model tries to **minimize** (see
[Phase 0.3c gradients](../phase-0/04-calculus-and-gradients.md)).
- **Regression** (predict a number): **Mean Squared Error** `mean((pred − true)²)`.
- **Classification** (predict a class): **Cross-entropy** (from
  [Phase 0.3b](../phase-0/03-probability.md)) — the same loss that trains LLMs.

---

## Metrics — "how good is it, really?"
Loss is for *training*; metrics are for *humans* to judge quality. For
classification, start from the **confusion matrix**:

```
                 predicted +     predicted −
actual +     True Positive    False Negative
actual −     False Positive   True Negative
```

| Metric | Formula | Answers… |
|---|---|---|
| **Accuracy** | (TP+TN) / all | "What fraction did I get right?" |
| **Precision** | TP / (TP+FP) | "When I say +, how often am I right?" |
| **Recall** | TP / (TP+FN) | "Of all real +, how many did I catch?" |
| **F1** | harmonic mean of P & R | balance of precision & recall |

### Why accuracy alone lies
If 99% of emails are not-spam, a model that says "not spam" every time is **99%
accurate** and **useless** (0% recall on spam). For imbalanced data, look at
precision/recall/F1, never accuracy alone.

**Precision vs recall trade-off:** a spam filter favors *precision* (don't trash
real mail); a cancer screen favors *recall* (don't miss a sick patient). You pick
based on which error is worse.

## Why it matters for LLMs/RAG
- The **train/test discipline** reappears as held-out eval for fine-tuning (Phase 4)
  and golden Q&A sets for RAG (Phase 6).
- **Overfitting** is exactly what "catastrophic forgetting" and over-fine-tuning
  are.
- **Precision/recall** become **context precision/recall** in RAG evaluation —
  same idea, applied to retrieved chunks.

## Common mistakes
- **Leaking test data** into training or tuning → inflated, fake scores.
- **Reporting accuracy on imbalanced data** → hides total failure on the rare class.
- **Tuning on the test set** → it stops being a fair measure; tune on validation.

---

## 🛠️ Practice Activity
**Goal:** Compute classification metrics by hand and feel exactly why accuracy lies on imbalanced data.

**Build it yourself:** Hard-code a confusion matrix as four numbers (`TP, FP, FN, TN`) and, using only arithmetic (no sklearn), compute and print accuracy, precision, recall, and F1. Then build a deliberately imbalanced second case — e.g. 990 actual-negatives and 10 actual-positives where the model predicts "negative" for everything — and print its accuracy alongside its recall on the positive class. Output both metric sets side by side so the gap is obvious.

**Where:** `practice/phase-1/classification_metrics.py` (do NOT create the file — the learner will).

**Done when:** Your printed accuracy/precision/recall/F1 match what you compute on paper from the same four numbers, the imbalanced case shows ~99% accuracy but ~0% recall, and a comment explains in one sentence why that "99%" is useless.

**Stretch (optional):** Sweep a decision threshold over a small list of probability scores and print how precision and recall trade off as the threshold moves.

> Implement it yourself before looking at any reference — the struggle is the point.
