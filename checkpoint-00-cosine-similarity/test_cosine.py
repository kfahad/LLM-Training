r"""Self-check for your cosine_similarity implementation.

Run AFTER you fill in the TODOs:
  .\.venv\Scripts\python.exe checkpoint-00-cosine-similarity\test_cosine.py

No pytest needed — plain asserts. If it prints "ALL PASSED", you're done.
"""
import numpy as np

from cosine_similarity import cosine_similarity


def approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) < tol


def run() -> None:
    # Identical direction -> 1.0
    assert approx(cosine_similarity(np.array([1, 0]), np.array([1, 0])), 1.0)
    # Same direction, different magnitude -> still 1.0
    assert approx(cosine_similarity(np.array([1, 1]), np.array([2, 2])), 1.0)
    # Orthogonal -> 0.0
    assert approx(cosine_similarity(np.array([1, 0]), np.array([0, 1])), 0.0)
    # Known value: [1,1] vs [1,0] -> 1/sqrt(2)
    assert approx(cosine_similarity(np.array([1, 1]), np.array([1, 0])), 1 / np.sqrt(2))
    # Zero vector -> 0.0 (no divide-by-zero blow-up)
    assert approx(cosine_similarity(np.array([0, 0]), np.array([1, 1])), 0.0)
    # Symmetry: cos(a,b) == cos(b,a)
    a, b = np.array([3, 1, 2]), np.array([0, 4, 1])
    assert approx(cosine_similarity(a, b), cosine_similarity(b, a))

    print("ALL PASSED ✅  Your cosine_similarity is correct.")


if __name__ == "__main__":
    run()
