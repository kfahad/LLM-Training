# 6.1 — Hybrid Search & Re-ranking

Your first RAG retriever is usually pure vector search. It works for a demo, then quietly fails on names, codes, and exact phrases. This doc is about the two upgrades that fix most of that: **hybrid search** (combine keyword + vector) and **re-ranking** (re-score the top results with a slower, smarter model).

> Move from "demo that works" to "system that's actually accurate." Retrieval quality is the ceiling on everything downstream — the LLM can only answer from what you hand it.

## Two ways to retrieve: dense vs sparse

Retrieval means: given a query, find the most relevant chunks. There are two classic families, and they fail in *opposite* ways.

**Dense (vector) retrieval** embeds the query and each chunk into vectors, then ranks by [cosine similarity](../phase-0/05-cosine-similarity.md). It matches **meaning**, not words — see [embeddings & vector stores](../phase-5/02-embeddings-and-vector-stores.md).

**Sparse (keyword) retrieval** — classically **BM25** — ranks by exact term overlap, weighted so that rare words count more and very common words ("the") count less. It matches **literal tokens**.

| | Dense / vector | Sparse / BM25 |
|---|---|---|
| Matches on | Meaning / paraphrase | Exact words |
| "car" finds "automobile"? | Yes | No |
| Error code `E-4021`, SKU, name? | Often misses | Nails it |
| New jargon never seen in training | Weak | Fine (it's just a token) |
| Needs an embedding model | Yes | No |
| Tunable / explainable | Harder | Easy |

The key insight: **they cover each other's weaknesses.** Dense search shrugs at a paraphrase but fumbles a part number; BM25 finds the part number but can't tell "fast" relates to "quick." So don't choose — run both.

## Hybrid search: run both, fuse the lists

Hybrid search queries the dense index *and* the sparse index, then merges the two ranked lists into one. The merge problem is that BM25 scores (say, 8.3) and cosine scores (say, 0.74) live on totally different scales — you can't just add them.

The robust fix is **Reciprocal Rank Fusion (RRF)**, which ignores raw scores and uses only **rank position**:

```text
RRF_score(doc) = sum over each retriever of  1 / (k + rank_in_that_list)
                 (k is a small constant, commonly 60; rank starts at 1)
```

A document ranked #1 by either retriever gets a big contribution; appearing high in *both* lists adds up. Because it only uses ranks, it sidesteps the scale-mismatch problem entirely.

```python
def reciprocal_rank_fusion(ranked_lists, k=60):
    scores = {}
    for ranked in ranked_lists:                 # e.g. [dense_ids, bm25_ids]
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

fused = reciprocal_rank_fusion([dense_results, bm25_results])
```

Worked example — query `reset error E-4021`:

```text
dense ranks:  [chunk_A, chunk_C, chunk_F]   (semantically "reset" docs)
bm25 ranks:   [chunk_F, chunk_B, chunk_A]   (literal "E-4021" docs)

chunk_F: 1/(60+3) + 1/(60+1) = 0.0159 + 0.0164 = 0.0323  ← top
chunk_A: 1/(60+1) + 1/(60+3) = 0.0323                    ← tied/top
```

`chunk_F` had the exact error code *and* was semantically close, so fusion floats it to the top — neither retriever alone ranked it first.

## Re-ranking: cheap retrieve, expensive re-score

Even good retrieval returns a *roughly* sorted list. The ordering near the top is often wrong, and the LLM weighs the first chunks most. Re-ranking fixes the order of the top results using a more accurate (but slower) model.

To see why this is a two-stage job, you need the bi-encoder vs cross-encoder distinction:

| | Bi-encoder (retriever) | Cross-encoder (re-ranker) |
|---|---|---|
| How | Embeds query and doc **separately**, compares vectors | Feeds `[query, doc]` **together** through the model |
| Sees query–doc interaction? | No | Yes — full attention across both |
| Cost | Embed docs **once**, offline; query is one lookup | One model pass **per (query, doc) pair**, at query time |
| Accuracy | Good | Better |
| Scales to millions of docs? | Yes | No |

A bi-encoder must compress a whole chunk into one vector *before it ever sees your query*, so it can't reason about how the two relate. A cross-encoder reads the query and the chunk side by side and can judge "does this passage actually answer this?" — but that means a fresh forward pass for every pair, so you can't run it over a million chunks.

The pattern that uses both: let the cheap bi-encoder narrow a million chunks down to ~50, then let the expensive cross-encoder carefully re-score just those 50.

## The pipeline: retrieve top-50 → rerank → keep top-5

```text
query
  │
  ├─ dense (bi-encoder)  ─┐
  ├─ sparse (BM25)        ├─► RRF fuse ─► top 50 candidates
  │                       ┘
  ▼
cross-encoder re-ranker scores all 50  ─►  sort  ─►  keep top 5
  │
  ▼
top-5 chunks → prompt → LLM
```

```python
candidates = reciprocal_rank_fusion([dense_results, bm25_results])[:50]

pairs  = [(query, doc.text) for doc in candidates]
scores = cross_encoder.predict(pairs)        # one pass per pair
reranked = [doc for _, doc in sorted(zip(scores, candidates), reverse=True)]

context = reranked[:5]                        # send only the best 5 to the LLM
```

Why these numbers: 50 is wide enough that the right chunk is almost certainly *somewhere* in the candidate set (high recall), and cheap to re-score. 5 is narrow enough to keep the prompt focused and cheap, and to avoid burying the answer in noise. You can tune both — but tune them by *measuring* (see [RAG evaluation](03-rag-evaluation.md)), never by vibes.

## Tools you'll actually use

- **BM25** — `rank_bm25` (in-process), or built into search engines like Elasticsearch / OpenSearch. Many vector DBs (Weaviate, Qdrant, Milvus) offer hybrid search with built-in RRF.
- **Cross-encoder re-rankers** — `bge-reranker` (BAAI, open-weights, runs locally), `mxbai-rerank`, or the hosted **Cohere Rerank** API. All take `(query, passages)` and return relevance scores.
- A re-ranker is the single highest-leverage add to a basic RAG pipeline. It's a few lines of code and routinely the biggest quality jump per hour spent.

## Why it matters for LLMs/RAG

- The LLM can only be as good as the chunks you retrieve. Garbage (or merely *mis-ordered*) context produces confident, wrong answers no prompt can save.
- Hybrid search buys you robustness on the queries pure-vector quietly flunks: IDs, error codes, names, exact quotes, rare jargon.
- Re-ranking directly raises **context precision** — fewer junk chunks in the prompt means less for the model to get distracted by, and lower token cost.
- This is the standard "advanced RAG" retrieval stack. If your accuracy is stuck, fixing retrieval beats fancier prompting almost every time.

## Common mistakes

- **Adding raw BM25 and cosine scores together.** Different scales — the bigger-numbered one dominates. Fuse by rank (RRF) or normalize first.
- **Re-ranking the whole corpus.** Cross-encoders are per-pair; only re-rank a small candidate set (e.g. top-50), never the full index.
- **Retrieving too few candidates before re-ranking.** If the right chunk isn't in your top-50, the re-ranker can't rescue it — it only reorders what it's given.
- **Stuffing all 50 re-ranked chunks into the prompt.** Re-ranking's payoff is *keeping the best few*. Sending everything wastes tokens and dilutes the answer.
- **Skipping the re-ranker because "vector search is fine."** It's the cheapest big win in RAG. Add it, then [measure the before/after](03-rag-evaluation.md).

---

## 🛠️ Practice Activity
**Goal:** Prove that fusing keyword and vector search beats either one alone.

**Build it yourself:** Take ~6 short docs (reuse your Phase 5 mini-RAG corpus, and make sure at least one doc hides an exact token like an error code `E-4021` or a SKU). Run keyword search (BM25 via `rank_bm25`, or a hand-rolled TF-IDF) and vector search (reuse your Phase 0 cosine over your embeddings) over the *same* docs, each returning a ranked list of doc ids. Fuse the two lists with the RRF function from this doc, then print the top-3 of keyword-only, vector-only, and hybrid side by side for a query that mixes meaning and an exact token (e.g. `how to reset error E-4021`).

**Where:** `practice/phase-6/hybrid_rrf.py` (do NOT create the file — the learner will).

**Done when:** Your printout shows the hybrid top-3 surfacing at least one doc that pure vector OR pure keyword ranked outside its own top-3 — and you can point to the RRF math that floated it up.

**Stretch (optional):** Add a cross-encoder re-rank pass over the fused top-N (or mock it with a keyword-overlap score) and show the order change.

> Implement it yourself before looking at any reference — the struggle is the point.
