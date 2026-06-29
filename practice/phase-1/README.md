# Phase 1 — ML & Deep Learning — Practice

One exercise per sub-topic. Read the linked doc, then implement the stub. Run with the project venv, e.g. `\.venv\Scripts\python.exe practice/phase-1/classification_metrics.py`.

| Exercise | Goal | Done when |
|---|---|---|
| [`classification_metrics.py`](classification_metrics.py) · [doc](../../docs/phase-1/00-classic-ml.md) | Compute classification metrics by hand and feel exactly why accuracy lies on imbalanced data. | Your printed accuracy/precision/recall/F1 match what you compute on paper from the same four numbers, the imbalanced case shows ~99% accuracy but ~0% recall, and a comment explains in one sentence why that "99%" is useless. |
| [`single_neuron.py`](single_neuron.py) · [doc](../../docs/phase-1/01-neural-nets-from-scratch.md) | Do one full forward + manual-backprop + gradient-descent step for a single neuron, with zero autograd. | The loss after your single update is strictly less than the loss before it, and a comment states the chain-rule terms you multiplied to get ∂loss/∂w. |
| [`xor_mlp.py`](xor_mlp.py) · [doc](../../docs/phase-1/02-pytorch.md) | Build and train a real 2-layer MLP in PyTorch that learns XOR — the classic "needs a hidden layer" problem. | All 4 predictions, rounded to 0/1, match the XOR truth table, and your loss curve visibly decreases toward zero. (Hint: a hidden width of ~4–8 and `lr` around 0.1 with enough epochs is plenty; if it gets stuck at loss ≈ 0.25, re-run — it landed in a bad init.) |
