# 2.2 — Embeddings

[Tokenization](00-tokenization.md) turned text into integer IDs. But an integer like `9246` carries no meaning — `9246` isn't "bigger" or "closer" to anything. Embeddings fix that by turning each ID into a **dense vector** whose geometry encodes meaning.

> An embedding is a learned point in space. Words that mean similar things end up near each other, and "near" is something we can measure.

## From token IDs to dense vectors

The core object is the **embedding matrix** `E`: a table with one row per vocabulary token and one column per dimension.

```text
E shape = (vocab_size, d_model)      e.g. (50000, 768)
```

To embed a token, you don't do any fancy math — you just **look up its row**:

```python
import torch
import torch.nn as nn

emb = nn.Embedding(num_embeddings=50000, embedding_dim=768)
ids = torch.tensor([40, 1842, 22779])   # "I love RAG"
vectors = emb(ids)                       # shape (3, 768)
```

`nn.Embedding` is literally a lookup table. Row `40` is the vector for token `40`. These rows start random and are **learned by gradient descent** alongside the rest of the model, so training nudges similar tokens toward similar vectors.

## Why learned embeddings beat one-hot

The naive way to feed a token to a network is a **one-hot vector**: a length-50000 vector of zeros with a single `1` at the token's index.

```text
"RAG" -> [0, 0, ..., 1, ..., 0]   (50000-dim, almost all zeros)
```

One-hot vectors have two fatal flaws:

1. **No notion of similarity.** Every pair of distinct one-hot vectors is equally far apart. `cat` and `dog` are exactly as unrelated as `cat` and `democracy`. Their [dot product](../phase-0/02-linear-algebra.md) is always 0.
2. **Wastefully huge and sparse.** 50000 dimensions to represent one token.

An embedding is just `one_hot @ E` — but instead of hard-coding `E`, we **learn** it. The result is a compact (say 768-dim) **dense** vector where distance means something. Multiplying a one-hot by `E` selects a row, which is exactly the lookup above; learned embeddings give us that row *plus* useful geometry for free.

## Semantic geometry

Because embeddings are trained on how words are actually used, semantically similar tokens cluster together. We measure closeness with [cosine similarity](../phase-0/05-cosine-similarity.md), which compares **direction**, ignoring vector length.

The famous illustration is vector arithmetic:

```text
vec("king") - vec("man") + vec("woman")  ≈  vec("queen")
```

The intuition: the *direction* from `man` to `woman` roughly captures "gender," and adding it to `king` lands you near `queen`. It's a genuinely cool sign that structure emerges from raw text.

**Caveat — be honest about this.** The `king − man + woman` result is **approximate**, cherry-picked, and depends on excluding the input words from the answer. Real embedding spaces are messy and high-dimensional; treat analogies as a helpful mental model, not a law.

## Token vs sentence/document embeddings

There are embeddings at different granularities, and mixing them up causes bugs.

| Kind | Represents | Typical use |
| --- | --- | --- |
| Token embedding | A single subword token | Input to a transformer |
| Sentence embedding | A whole sentence/passage | Semantic search, RAG retrieval |
| Document embedding | A larger chunk/doc | Clustering, coarse retrieval |

A sentence embedding is **not** just the sum of its token embeddings. Sentence-embedding models (e.g. Sentence-Transformers) are trained specifically so that one fixed-size vector captures the meaning of the whole passage — often via mean-pooling over contextual token vectors plus a training objective that pulls paraphrases together.

## Context-independent vs contextual embeddings

This is the single biggest conceptual leap.

**Context-independent (word2vec / GloVe-style):** each word has exactly **one** vector, no matter the sentence. The word `bank` gets a single embedding that blurs together "river bank" and "savings bank."

```text
word2vec:  "bank" -> [0.2, -0.5, ...]   (always the same)
```

**Contextual (transformer-style):** the embedding depends on the surrounding words. The transformer's [self-attention](02-transformer-and-attention.md) lets each token absorb context, so `bank` near `river` ends up in a different region than `bank` near `money`.

```text
transformer:  "...river bank..."  -> one vector
              "...savings bank..." -> a different vector
```

Modern LLM and RAG embedding models are contextual — that's why they handle polysemy and nuance so much better than word2vec.

## Why it matters for LLMs/RAG

Embeddings are the **heart of retrieval**. The standard RAG recipe:

1. Embed every document chunk offline; store the vectors in a vector database.
2. At query time, embed the user's question into the same space.
3. Retrieve the chunks whose vectors are most similar (usually [cosine similarity](../phase-0/05-cosine-similarity.md)) to the question vector.
4. Stuff those chunks into the LLM's prompt as context.

```python
# Retrieval, conceptually
q = embed("How do I reset my password?")
hits = sorted(chunks, key=lambda c: cosine(q, c.vector), reverse=True)[:5]
```

This only works because semantically related text lands nearby in embedding space — even when it shares **no exact words** with the query ("reset password" can match "recover login credentials"). That's the superpower keyword search lacks. Inside the LLM itself, the same idea powers everything: tokens become vectors, and attention reasons over their geometry.

## Common mistakes

- **Embedding queries and documents with different models.** They must share one vector space, or distances are meaningless.
- **Comparing with raw dot product when you meant cosine.** If vectors aren't normalized, magnitude can dominate direction — see [cosine similarity](../phase-0/05-cosine-similarity.md).
- **Treating word2vec analogies as exact.** `king − man + woman` is a nice demo, not a guarantee.
- **Averaging token embeddings and calling it a sentence embedding.** Use a model trained for sentence embeddings instead.
- **Using a context-independent model for tasks that need disambiguation.** One vector per word can't tell `bank` from `bank`.
- **Forgetting to normalize** before storing in a vector DB that assumes unit vectors.

---

## 🛠️ Practice Activity
**Goal:** Build embeddings from scratch with a co-occurrence matrix and find a word's nearest neighbors.

**Build it yourself:** Take a small corpus (a handful of sentences about a couple of topics, e.g. animals and money). Build a vocabulary, then fill a `word × word` co-occurrence matrix by counting how often each pair appears within a small sliding window (say ±2 words). Treat each word's row as its embedding vector, reuse your Phase 0 cosine similarity to score a query word against all others, and print the top-5 nearest neighbors.

**Where:** `practice/phase-2/cooccurrence.py` (do NOT create the file — the learner will).

**Done when:** For a query like `dog`, semantically related words (`cat`, `animal`) rank above unrelated ones (`bank`, `money`), confirming geometry captures meaning.

**Stretch (optional):** Reduce the matrix to 2 dimensions (e.g. via numpy SVD) and eyeball whether topic clusters separate.

> Implement it yourself before looking at any reference — the struggle is the point.
