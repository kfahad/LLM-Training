r"""Build and train a real 2-layer MLP in PyTorch that learns XOR — the classic "needs a hidden layer" problem.

Practice for: ../../docs/phase-1/02-pytorch.md  (1.3 — PyTorch)
Read that doc's Practice Activity section, then implement below.

TASK
----
Requires `pip install torch` (plus matplotlib). Put the 4 XOR points in tensors (`X = [[0,0],[0,1],[1,0],[1,1]]`, `y = [0,1,1,0]`). Define an `nn.Module` with `nn.Linear(2, hidden)` → a non-linear activation → `nn.Linear(hidden, 1)`. Train with the canonical loop (`zero_grad → forward → loss → backward → step`) for a few thousand epochs, appending each epoch's loss to a list. Finally plot the loss curve with matplotlib and print the model's prediction for all 4 inputs next to the true labels.

DONE WHEN
---------
All 4 predictions, rounded to 0/1, match the XOR truth table, and your loss curve visibly decreases toward zero. (Hint: a hidden width of ~4–8 and `lr` around 0.1 with enough epochs is plenty; if it gets stuck at loss ≈ 0.25, re-run — it landed in a bad init.)

STRETCH (optional)
------------------
Delete the activation between the two layers and confirm it can no longer solve XOR — proof that non-linearity is what makes the hidden layer matter.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
