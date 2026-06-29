r"""Rebuild the core linear-algebra operations from scratch so you truly know what numpy is doing.

Practice for: ../../docs/phase-0/02-linear-algebra.md  (0.3a — Linear Algebra (the parts you actually need))
Read that doc's Practice Activity section, then implement below.

TASK
----
Using only plain Python loops (no `np.dot`, no `@`, no `np.linalg`), write three functions: `dot(a, b)` (multiply matching entries, sum), `l2_norm(v)` (sqrt of sum of squares), and `matmul2x2(A, B)` (a 2x2-by-2x2 matrix product as nested lists). Then verify each against numpy's built-ins with `assert` and a small tolerance (hint: compare with `abs(mine - theirs) < 1e-9` for the scalars).

DONE WHEN
---------
All asserts pass for at least two different input pairs, including a non-symmetric matrix so a transpose bug in `matmul2x2` would be caught.

STRETCH (optional)
------------------
Generalize `matmul2x2` into `matmul(A, B)` for any compatible shapes, raising a clear error when the inner dimensions don't match.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
