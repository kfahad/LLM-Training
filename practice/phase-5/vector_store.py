r"""Index a handful of documents in a vector store and run a ranked top-k similarity query.

Practice for: ../../docs/phase-5/02-embeddings-and-vector-stores.md  (5.3 — Embeddings & Vector Stores)
Read that doc's Practice Activity section, then implement below.

TASK
----
Take ~5 short documents on related-but-distinct topics. Index them in Chroma (or FAISS) using a real embedding model, then query with one question and print the top-k results, each with its similarity score, ranked best-first. (`pip install chromadb sentence-transformers`, or `pip install faiss-cpu sentence-transformers`.) Offline fallback: if you can't install, build a tiny in-memory store — a list of `(text, vector)` from a bag-of-words embedding — and write a `top_k(query, k)` that scores every vector with cosine and returns the k highest.

DONE WHEN
---------
For a query clearly about one document's topic, that document ranks **first** in the printed results, and each result shows a score that decreases down the ranking. (Hint: remember to embed query and documents with the *same* function.)

STRETCH (optional)
------------------
Add metadata to each doc and a filtered query ("nearest chunks *where* `source = X`"), then confirm the filter changes which results come back.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
