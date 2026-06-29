r"""Do one full forward + manual-backprop + gradient-descent step for a single neuron, with zero autograd.

Practice for: ../../docs/phase-1/01-neural-nets-from-scratch.md  (1.2 — Neural Networks From Scratch (micrograd))
Read that doc's Practice Activity section, then implement below.

TASK
----
In pure numpy, define a 2-input neuron with weights `w`, bias `b`, and a fixed input `x` and target `y`. Forward: compute `z = w·x + b` then `pred = sigmoid(z)`, and a squared-error loss `(pred − y)²`. Then derive and code the gradients ∂loss/∂w and ∂loss/∂b **by hand** using the chain rule (remember `sigmoid'(z) = sigmoid(z)·(1 − sigmoid(z))`). Take one step `w -= lr * grad_w` (and the same for `b`), recompute the loss, and print loss-before and loss-after.

DONE WHEN
---------
The loss after your single update is strictly less than the loss before it, and a comment states the chain-rule terms you multiplied to get ∂loss/∂w.

STRETCH (optional)
------------------
Loop the step 100 times and print the loss every 10 iterations — watch it march toward zero.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
