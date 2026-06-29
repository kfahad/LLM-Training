r"""Build embeddings from scratch with a co-occurrence matrix and find a word's nearest neighbors.

Practice for: ../../docs/phase-2/01-embeddings.md  (2.2 — Embeddings)
Read that doc's Practice Activity section, then implement below.

TASK
----
Take a small corpus (a handful of sentences about a couple of topics, e.g. animals and money). Build a vocabulary, then fill a `word × word` co-occurrence matrix by counting how often each pair appears within a small sliding window (say ±2 words). Treat each word's row as its embedding vector, reuse your Phase 0 cosine similarity to score a query word against all others, and print the top-5 nearest neighbors.

DONE WHEN
---------
For a query like `dog`, semantically related words (`cat`, `animal`) rank above unrelated ones (`bank`, `money`), confirming geometry captures meaning.

STRETCH (optional)
------------------
Reduce the matrix to 2 dimensions (e.g. via numpy SVD) and eyeball whether topic clusters separate.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
