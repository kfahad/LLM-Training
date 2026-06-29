# CP0 — Cosine Similarity (the Checkpoint 0 concept)

This is the concept behind `checkpoint-00-cosine-similarity/`. Read this, then go
fill in the TODOs.

---

## What it is
Cosine similarity measures **how similar the *direction* of two vectors is**,
ignoring their length. It's literally the cosine of the angle between them.

| Vectors point… | Angle | Cosine |
|---|---|---|
| the same way | 0° | **1.0** (identical) |
| perpendicular | 90° | **0.0** (unrelated) |
| opposite ways | 180° | **−1.0** (opposite) |

For bag-of-words / most embeddings the values are non-negative, so in practice
you'll see **[0, 1]**.

---

## The formula
```
cos(a, b) = (a · b) / (‖a‖ · ‖b‖)
```
Three pieces, all from [02-linear-algebra.md](02-linear-algebra.md):
1. **Dot product** `a · b` — multiply matching elements, sum. Big when vectors
   share large values in the same positions. → `np.dot(a, b)`
2. **Norm** `‖a‖` — the length, `√(a₁²+a₂²+…)`. → `np.linalg.norm(a)`
3. **Divide** the dot product by *both* norms.

---

## Why divide by the norms? (the key insight)
The dot product alone rewards **long** vectors — "the the the the the" would score
huge just by repetition. Dividing by the lengths **cancels magnitude**, leaving
only direction:
```
"cat sat"          → A
"cat sat cat sat"  → B   (same words, twice as long)
```
A and B point the **same direction** → cosine = **1.0**. A document said twice
isn't a different topic. This is why cosine beats raw Euclidean distance for text.

---

## Worked example
Vocabulary = `["cat", "dog", "mat"]`, bag-of-words = word counts:

| Sentence | cat | dog | mat | vector |
|---|---|---|---|---|
| "cat mat" | 1 | 0 | 1 | `[1,0,1]` |
| "cat cat mat" | 2 | 0 | 1 | `[2,0,1]` |
| "dog dog" | 0 | 2 | 0 | `[0,2,0]` |

**Sentence 1 vs 2** (both cat+mat):
```
dot = 1·2 + 0·0 + 1·1 = 3
‖a‖ = √(1+0+1) = √2 ≈ 1.414
‖b‖ = √(4+0+1) = √5 ≈ 2.236
cos = 3 / (1.414 · 2.236) ≈ 0.95   ← very similar ✅
```
**Sentence 1 vs 3** (cat/mat vs dog):
```
dot = 1·0 + 0·2 + 1·0 = 0
cos = 0 / (…) = 0.0   ← no shared words, unrelated ✅
```
The **zero dot product** (no shared words) drives the score to 0; the norms only
scale it.

---

## In code (the shape of your TODO)
```python
def cosine_similarity(a, b):
    dot = np.dot(a, b)
    na  = np.linalg.norm(a)
    nb  = np.linalg.norm(b)
    if na == 0 or nb == 0:      # zero-vector guard — avoid divide-by-zero
        return 0.0
    return float(dot / (na * nb))
```
*(That's the answer — but type it yourself and make sure each line maps to the
formula. The muscle memory is the point.)*

---

## Why it matters for LLMs/RAG
This one operation is the engine behind:
- **Semantic search** — "find the sentence closest in meaning."
- **RAG retrieval** (Phase 5) — embed the question, cosine-compare against every
  document chunk, feed the top matches to the LLM.
- **Attention** (Phase 2) — attention scores are scaled dot products of query/key
  vectors, the same machinery.

## Common mistakes
- **Forgetting to divide by norms** → you get the dot product, and `[1,1]` vs
  `[2,2]` won't return 1.0. (Your `test_cosine.py` checks exactly this.)
- **No zero-vector guard** → divide-by-zero / `nan` on empty sentences.
- **Returning a numpy scalar instead of a float** → wrap in `float(...)` for clean
  output and comparisons.

---

## 🛠️ Practice Activity
**Goal:** A quick warm-up to cement cosine similarity by ranking vectors — separate from Checkpoint 0.

**Build it yourself:** Hard-code one 4-dim `query` vector and three other 4-dim vectors `a`, `b`, `c` (just pick numbers). Write your own `cosine_similarity` and compute the query's similarity to each of the three, then sort them from most to least similar and print the ranking. Do this fresh — don't reuse the `checkpoint-00-cosine-similarity/` scaffold or its tests.

**Where:** `practice/phase-0/cosine_warmup.py` (do NOT create the file — the learner will).

**Done when:** The printed ranking matches a similarity you worked out by hand for at least the top vector (pick one vector to point nearly the same direction as the query so the answer is obvious).

**Stretch (optional):** Add a vector pointing *opposite* the query and confirm it ranks last with a negative score.

> Note: the full, tested version of this lives in **Checkpoint 0** (`checkpoint-00-cosine-similarity/`) — this is just the warm-up.

> Implement it yourself before looking at any reference — the struggle is the point.
