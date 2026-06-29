r"""Prove that fusing keyword and vector search beats either one alone.

Practice for: ../../docs/phase-6/00-hybrid-search-and-reranking.md  (6.1 — Hybrid Search & Re-ranking)
Read that doc's Practice Activity section, then implement below.

TASK
----
Take ~6 short docs (reuse your Phase 5 mini-RAG corpus, and make sure at least one doc hides an exact token like an error code `E-4021` or a SKU). Run keyword search (BM25 via `rank_bm25`, or a hand-rolled TF-IDF) and vector search (reuse your Phase 0 cosine over your embeddings) over the *same* docs, each returning a ranked list of doc ids. Fuse the two lists with the RRF function from this doc, then print the top-3 of keyword-only, vector-only, and hybrid side by side for a query that mixes meaning and an exact token (e.g. `how to reset error E-4021`).

DONE WHEN
---------
Your printout shows the hybrid top-3 surfacing at least one doc that pure vector OR pure keyword ranked outside its own top-3 — and you can point to the RRF math that floated it up.

STRETCH (optional)
------------------
Add a cross-encoder re-rank pass over the fused top-N (or mock it with a keyword-overlap score) and show the order change.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
