# Checkpoint Project 0 — Cosine Similarity

> Phase 0 capstone. Implement cosine similarity from scratch in numpy, use it to
> find the most similar sentence among 5, and plot the similarity matrix.

## Why this matters
Cosine similarity is *the* operation behind embeddings, semantic search, and RAG
retrieval (Phase 5+). Attention itself is built on dot products. Do this by hand
once and the rest of the course stops feeling like magic.

## Files
| File | What it is |
|---|---|
| `cosine_similarity.py` | The scaffold. Fill in every `# TODO`. |
| `test_cosine.py` | Self-check with known values. Run it until it passes. |
| `similarity_matrix.png` | Generated when you run the main script. |

## Your tasks (fill in the TODOs)
1. **`cosine_similarity(a, b)`** — the core. `dot(a,b) / (||a|| * ||b||)`.
   Handle the zero-vector case (return `0.0`, don't divide by zero).
2. **`similarity_matrix(vectors)`** — nested loop calling your function.

Everything else (bag-of-words, finding the best pair, plotting) is done for you —
read it to understand it.

## How to run
```powershell
# 1. Verify your core function against known values:
.\.venv\Scripts\python.exe checkpoint-00-cosine-similarity\test_cosine.py

# 2. Once tests pass, run the full project (prints matrix + saves heatmap):
.\.venv\Scripts\python.exe checkpoint-00-cosine-similarity\cosine_similarity.py
```

## Done when
- `test_cosine.py` prints **ALL PASSED**.
- The script reports the most similar pair (hint: sentences 0 & 1, or 3 & 4).
- `similarity_matrix.png` exists and the diagonal is all `1.00`.

## Stretch goals (optional)
- Swap bag-of-words for **TF-IDF** weighting and compare results.
- Add your own sentences and predict the scores before running.
- Replace counts with a real embedding model later (Phase 2) and re-run.
