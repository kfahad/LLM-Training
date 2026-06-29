r"""Compute classification metrics by hand and feel exactly why accuracy lies on imbalanced data.

Practice for: ../../docs/phase-1/00-classic-ml.md  (1.1 — Classic ML Intuition)
Read that doc's Practice Activity section, then implement below.

TASK
----
Hard-code a confusion matrix as four numbers (`TP, FP, FN, TN`) and, using only arithmetic (no sklearn), compute and print accuracy, precision, recall, and F1. Then build a deliberately imbalanced second case — e.g. 990 actual-negatives and 10 actual-positives where the model predicts "negative" for everything — and print its accuracy alongside its recall on the positive class. Output both metric sets side by side so the gap is obvious.

DONE WHEN
---------
Your printed accuracy/precision/recall/F1 match what you compute on paper from the same four numbers, the imbalanced case shows ~99% accuracy but ~0% recall, and a comment explains in one sentence why that "99%" is useless.

STRETCH (optional)
------------------
Sweep a decision threshold over a small list of probability scores and print how precision and recall trade off as the threshold moves.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
