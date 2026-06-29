r"""Implement greedy, temperature, top-k, and top-p sampling and watch the chosen-token distribution change.

Practice for: ../../docs/phase-2/04-decoding-strategies.md  (2.5 — Decoding Strategies)
Read that doc's Practice Activity section, then implement below.

TASK
----
Start from one fixed logits vector over a small vocabulary (say 10 tokens). Write four separate functions: `greedy` (argmax), `temperature` (softmax of `logits/T` then sample), `top_k` (keep the `k` highest logits, renormalize, sample), and `top_p` (sort, keep the smallest set whose cumulative probability reaches `p`, renormalize, sample). Run each function many times (e.g. 1000 draws) and print a histogram / counts of which tokens were chosen.

DONE WHEN
---------
Greedy always returns the same token; raising temperature visibly widens the spread of chosen tokens; and top-k / top-p only ever pick tokens inside the allowed candidate set (everything else has zero count).

STRETCH (optional)
------------------
Add a repetition penalty that down-weights a token's logit each time it is chosen, and confirm runaway repeats shrink.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
