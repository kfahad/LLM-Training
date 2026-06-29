# 5.3 — Embeddings & Vector Stores

> An embedding turns text into a vector — a point in space where "close together" means "similar in meaning." A vector store is the database that holds millions of those points and finds the nearest ones fast.

This doc covers the **embed → store → retrieve** middle of the [core loop](00-why-rag-and-the-loop.md). For the math of "how close is close," see [cosine similarity](../phase-0/05-cosine-similarity.md); for what embeddings *are*, see [embeddings](../phase-2/01-embeddings.md).

## Embedding models for retrieval

An embedding model reads a chunk of text and outputs a fixed-length vector (e.g. 384, 768, or 1536 numbers). Texts about the same topic land near each other; unrelated texts land far apart. That geometry is what makes search work.

Not every embedding model is built for retrieval. Retrieval models are trained so a *question* and its *answer passage* end up close, even though they're worded differently. Common choices:

| Family | Type | Notes |
|---|---|---|
| **bge** (BAAI) | Open, local | Strong general-purpose retrieval; small to large sizes |
| **e5** (Microsoft) | Open, local | Often expects `query:` / `passage:` prefixes — read the model card |
| **gte** (Alibaba) | Open, local | Good quality-for-size trade-off |
| **API embeddings** (hosted) | Closed, API | No GPU to manage; you pay per token and send data out |

Trade-offs to weigh:

- **Open/local** — free to run, private (data never leaves your machine), but you manage hardware and updates.
- **API** — dead simple, consistently strong, but ongoing cost and your text leaves your network.
- **Dimensions** — bigger vectors can capture more nuance but cost more storage and slightly slower search. More dimensions is not automatically "better."
- **Same model on both sides** — whatever you pick, embed your chunks *and* your queries with it. Mixing models breaks the shared space.

> Watch the model card for required prefixes. Some e5/bge models want `"query: ..."` for questions and `"passage: ..."` for documents. Forgetting this quietly tanks retrieval quality.

## What a vector database does

A vector store has one core job: given a query vector, return the **k most similar** stored vectors — fast, even with millions of them. Around that core it also:

- stores the original chunk text alongside each vector (so you can put it in the prompt),
- stores metadata (source, page) for citations and filtering,
- supports add / update / delete so the index stays fresh,
- often filters by metadata *and* similarity at once (e.g. "nearest chunks **where** `source = 'handbook.pdf'`").

Think of it as a regular database whose primary index is "meaning" instead of an exact column value.

## Similarity search: cosine and dot-product

Two vectors are "close" if the angle between them is small. **Cosine similarity** measures exactly that — it ignores vector length and looks only at direction, which is why it's the standard for text retrieval. See [cosine similarity](../phase-0/05-cosine-similarity.md) for the full breakdown.

```text
cosine(a, b) = (a · b) / (|a| * |b|)   ->  1.0 = identical direction, 0 = unrelated
```

**Dot-product** is the same idea without dividing by length. If your vectors are *normalized* (length 1), cosine and dot-product give identical rankings — which is why many models recommend normalizing and using dot-product for speed. Pick the metric your model's card recommends.

## Why exact search doesn't scale: ANN and HNSW

The obvious way to find the nearest chunks is to compare the query against *every* stored vector and sort. That's **exact** search — and it's `O(N)` per query. With 10 million chunks, that's 10 million distance calculations for every question. Too slow.

The fix is **Approximate Nearest Neighbor (ANN)** search: give up a tiny bit of accuracy to get massive speed. You might get 99% of the true nearest neighbors in a fraction of the time — a great trade for RAG.

The most popular ANN method is **HNSW** (Hierarchical Navigable Small World). Intuitively, it builds a multi-layer graph of vectors: sparse "express lanes" at the top for big jumps across the space, dense connections at the bottom for fine-grained hops. A search greedily walks the graph toward the query, descending layers until it homes in on the neighborhood — without ever touching most of the data.

```text
Exact:  compare query to ALL N vectors            -> slow, 100% recall
HNSW:   navigate a graph, touch ~log(N) vectors   -> fast, ~99% recall
```

You rarely implement this yourself — the vector store does. But knowing it's *approximate* explains why two runs can occasionally differ and why there are accuracy/speed tuning knobs.

## Local dev: FAISS and Chroma

For learning and prototyping, run everything on your laptop:

- **FAISS** (Meta) — a battle-tested similarity-search *library*. Extremely fast, supports exact and ANN indexes. It's lower-level: you manage the vectors and keep the text/metadata yourself.
- **Chroma** — a developer-friendly vector *database*. Stores vectors, text, and metadata together, can call an embedding function for you, and persists to disk with almost no setup. Great first vector DB.

## Cloud / production options

When you outgrow a single machine:

| Option | Shape | Why pick it |
|---|---|---|
| **Qdrant** | Open-source DB, self-host or cloud | Rich metadata filtering, easy API |
| **Weaviate** | Open-source DB | Hybrid (keyword + vector) search built in |
| **Pinecone** | Fully managed service | Zero ops, scales transparently |
| **pgvector** | Postgres extension | Keep vectors *in your existing database* next to relational data |

The interface is similar across all of them — embed, add, query top-k — so prototype locally and swap later.

## Top-k retrieval

At query time you ask for the **top-k** nearest chunks (k is small — often 3 to 8). Those become the context in your prompt.

- **Too small a k** — you might miss the chunk that holds the answer.
- **Too large a k** — you flood the prompt with marginal chunks, raising cost and burying the signal (and risking the context window). See [tokenization/context window](../phase-2/00-tokenization.md).

Start around k=4 and tune with a real eval set, exactly like [chunk size](01-chunking.md).

## A short code sketch (Chroma)

```python
import chromadb
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="./rag_db")
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-en-v1.5"   # same model for add AND query
)
collection = client.get_or_create_collection("handbook", embedding_function=embed_fn)

# ---- add (Chroma embeds the text for you) ----
collection.add(
    ids=["handbook-0042", "handbook-0043"],
    documents=[
        "Employees accrue 1.5 vacation days per month.",
        "Unused vacation rolls over up to a cap of 10 days.",
    ],
    metadatas=[
        {"source": "handbook.pdf", "page": 12},
        {"source": "handbook.pdf", "page": 12},
    ],
)

# ---- query: embed question, get top-k nearest chunks ----
results = collection.query(query_texts=["How much vacation do I earn?"], n_results=4)
for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
    print(f"[{meta['source']} p.{meta['page']}] {doc}")
```

The same flow in raw FAISS, conceptually: `vectors = model.encode(chunks)` → `index.add(vectors)` → `index.search(model.encode([query]), k=4)`, with you holding a parallel list mapping vector positions back to text and metadata.

## Why it matters for LLMs/RAG

Embeddings + a vector store are the *retrieval engine* of RAG — the part that decides which passages the LLM ever gets to see. A good embedding model puts questions near their answers; a good vector store finds them in milliseconds across millions of chunks via ANN. Get this layer right and the LLM has the facts it needs to ground and cite an answer; get it wrong and even the best model is guessing. This is also where local prototyping (Chroma/FAISS) graduates cleanly to production (Qdrant/pgvector/Pinecone) without changing the loop.

## Common mistakes

- **Different embedding models for documents and queries.** Their spaces don't align, so "nearest" is noise. One model, both sides.
- **Ignoring required prefixes.** Some e5/bge models need `query:` / `passage:` prefixes; skipping them silently degrades results.
- **Assuming exact search scales.** Comparing against every vector is `O(N)` and dies at scale — use an ANN index (HNSW).
- **Wrong similarity metric.** Use what the model card recommends (usually cosine, or dot-product on normalized vectors); mismatched metrics rank badly.
- **k too large or too small.** Too small misses the answer; too large floods the prompt with noise and burns context. Tune k on an eval set.
- **Storing vectors without text or metadata.** Then you can't build the prompt or cite sources — keep text and `source`/`page` next to every vector.
- **Over-indexing on vector dimensions.** Bigger isn't automatically better; it costs storage and speed for often-marginal gains.

---

## 🛠️ Practice Activity
**Goal:** Index a handful of documents in a vector store and run a ranked top-k similarity query.

**Build it yourself:** Take ~5 short documents on related-but-distinct topics. Index them in Chroma (or FAISS) using a real embedding model, then query with one question and print the top-k results, each with its similarity score, ranked best-first. (`pip install chromadb sentence-transformers`, or `pip install faiss-cpu sentence-transformers`.) Offline fallback: if you can't install, build a tiny in-memory store — a list of `(text, vector)` from a bag-of-words embedding — and write a `top_k(query, k)` that scores every vector with cosine and returns the k highest.

**Where:** `practice/phase-5/vector_store.py` (do NOT create the file — the learner will).

**Done when:** For a query clearly about one document's topic, that document ranks **first** in the printed results, and each result shows a score that decreases down the ranking. (Hint: remember to embed query and documents with the *same* function.)

**Stretch (optional):** Add metadata to each doc and a filtered query ("nearest chunks *where* `source = X`"), then confirm the filter changes which results come back.

> Implement it yourself before looking at any reference — the struggle is the point.
