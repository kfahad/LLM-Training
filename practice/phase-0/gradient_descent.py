r"""Run gradient descent by hand on a function you can check, and feel what the learning rate does.

Practice for: ../../docs/phase-0/04-calculus-and-gradients.md  (0.3c — Calculus & Gradients (just the intuition))
Read that doc's Practice Activity section, then implement below.

TASK
----
Write a numerical gradient using finite differences — `grad(f, x) ≈ (f(x+h) - f(x-h)) / (2h)` with a tiny `h` like `1e-5` — for `f(x) = x**2`. Starting from `x = 10`, loop the update `x = x - lr * grad(f, x)`, printing `x` and the loss `f(x)` each step. Collect the losses and plot the loss curve.

DONE WHEN
---------
With a sensible learning rate (e.g. 0.1) `x` converges near 0 and the loss curve decays toward 0 — and you can show that a too-large rate (e.g. 1.1) makes `x` blow up / the loss diverge.

STRETCH (optional)
------------------
Run three learning rates (too small, just right, too large) and plot all three loss curves on one chart.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
