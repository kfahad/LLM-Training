r"""Checkpoint Project 0 — Cosine similarity from scratch.

Goal:
  1. Implement cosine similarity in pure numpy (no sklearn).
  2. Turn 5 sentences into vectors (simple bag-of-words is fine).
  3. Find the most similar pair.
  4. Plot the 5x5 similarity matrix.

Fill in every block marked  # TODO  yourself — that's the whole point.
Run:  .\.venv\Scripts\python.exe checkpoint-00-cosine-similarity\cosine_similarity.py
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


# 5 hard-coded sentences. Tweak these once it works — try to make some clearly
# similar (shared words) and some unrelated, and see if the numbers agree.
SENTENCES = [
    "the cat sat on the mat",
    "a cat is sitting on the mat",
    "dogs are loyal and friendly animals",
    "the stock market fell sharply today",
    "shares dropped sharply on the market today",
]


def build_vocabulary(sentences: list[str]) -> list[str]:
    """Return the sorted list of unique words across all sentences."""
    vocab = set()
    for s in sentences:
        vocab.update(s.lower().split())
    return sorted(vocab)


def bag_of_words(sentence: str, vocab: list[str]) -> np.ndarray:
    """Turn one sentence into a count vector aligned to `vocab`.

    Example: vocab=["cat","dog"], sentence="cat cat dog" -> [2, 1]
    """
    index = {word: i for i, word in enumerate(vocab)}
    vec = np.zeros(len(vocab))
    for word in sentence.lower().split():
        vec[index[word]] += 1
    return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors, from scratch.

    Definition:   cos(a, b) = (a . b) / (||a|| * ||b||)
      - a . b      is the dot product            -> np.dot(a, b)
      - ||a||      is the L2 norm (length) of a  -> np.sqrt(np.sum(a**2))  or np.linalg.norm(a)
    Return a float in roughly [0, 1] for non-negative bag-of-words vectors.
    Guard against divide-by-zero (a zero vector) by returning 0.0.
    """
    # TODO: implement this. Delete the line below once you do.
    raise NotImplementedError("Implement cosine_similarity yourself.")


def similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Return an (n x n) matrix where entry [i, j] = cosine_similarity(v_i, v_j)."""
    n = len(vectors)
    matrix = np.zeros((n, n))
    # TODO: fill `matrix` using two nested loops and cosine_similarity().
    return matrix


def most_similar_pair(matrix: np.ndarray) -> tuple[int, int, float]:
    """Find indices (i, j) of the most similar DISTINCT pair, and their score."""
    n = len(matrix)
    best = (-1, -1, -1.0)
    for i in range(n):
        for j in range(i + 1, n):  # i < j skips the diagonal and duplicates
            if matrix[i, j] > best[2]:
                best = (i, j, matrix[i, j])
    return best


def plot_matrix(matrix: np.ndarray, labels: list[str]) -> None:
    """Heatmap of the similarity matrix. Provided for you — study how it works."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    short = [f"S{i}" for i in range(len(labels))]
    ax.set_xticks(range(len(labels)), short)
    ax.set_yticks(range(len(labels)), short)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    color="white" if matrix[i, j] < 0.6 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="cosine similarity")
    ax.set_title("Sentence similarity (bag-of-words + cosine)")
    fig.tight_layout()
    out = "checkpoint-00-cosine-similarity/similarity_matrix.png"
    fig.savefig(out, dpi=120)
    print(f"\nSaved heatmap -> {out}")
    plt.show()


def main() -> None:
    vocab = build_vocabulary(SENTENCES)
    print(f"Vocabulary ({len(vocab)} words): {vocab}\n")

    vectors = np.array([bag_of_words(s, vocab) for s in SENTENCES])

    matrix = similarity_matrix(vectors)

    print("Similarity matrix:")
    print(np.round(matrix, 2))

    i, j, score = most_similar_pair(matrix)
    print(f"\nMost similar pair: S{i} & S{j}  (score={score:.3f})")
    print(f"  S{i}: {SENTENCES[i]!r}")
    print(f"  S{j}: {SENTENCES[j]!r}")

    plot_matrix(matrix, SENTENCES)


if __name__ == "__main__":
    main()
