r"""Implement scaled dot-product attention in numpy and prove the causal mask works.

Practice for: ../../docs/phase-2/02-transformer-and-attention.md  (2.3 — The Transformer & Self-Attention)
Read that doc's Practice Activity section, then implement below.

TASK
----
Make random `Q`, `K`, `V` matrices for a toy sequence of 4 positions with dimension `d` (e.g. `d=8`). Compute the scores `Q @ Kᵀ`, scale by `1/√d`, apply a row-wise softmax, and multiply by `V` to get the outputs. Then add a causal mask: before softmax, set every "future" score (upper triangle) to `-inf` so each position only attends to itself and earlier positions. Print the weight matrix in both the unmasked and masked cases.

DONE WHEN
---------
Every row of the weight matrix sums to 1 (within floating-point tolerance), and in the masked version the weights are lower-triangular — all future positions are exactly 0.

STRETCH (optional)
------------------
Extend it to multi-head attention by splitting `d` across 2 heads and concatenating the outputs.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
