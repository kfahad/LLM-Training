r"""See for yourself that softmax + sampling really produces the distribution it claims — and watch temperature reshape it.

Practice for: ../../docs/phase-0/03-probability.md  (0.3b — Probability (for LLMs))
Read that doc's Practice Activity section, then implement below.

TASK
----
Implement the numerically-stable `softmax(x)` (with the `- max(x)` trick). For a fixed logit vector like `[2.0, 1.0, 0.1, -1.0]`, draw 10,000 samples from its softmax distribution (hint: `np.random.choice(len(p), size=10000, p=p)`) and plot the empirical frequencies next to the theoretical softmax probabilities. Add a temperature parameter so you compute `softmax(logits / T)`, and plot the distribution at `T=0.5` vs `T=2` to compare.

DONE WHEN
---------
Empirical frequencies match the theoretical probabilities within ~0.01, and your plots clearly show `T=0.5` is sharper (more peaked) than `T=2` (flatter).

STRETCH (optional)
------------------
Plot how the probability of the single highest-logit token changes as `T` sweeps from 0.1 to 5.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
