# 0.3a — Linear Algebra (the parts you actually need)

You don't need a full course — you need four ideas: **vectors, dot product,
matrix multiply, and norms**. These power embeddings and attention.

---

## Vectors
A vector is just an ordered list of numbers: `[1.0, -0.5, 2.3]`. In ML a vector
**represents something** — a word, a sentence, an image — as a point in space.
"Similar things → nearby points" is the entire idea behind embeddings.

The number of entries is the **dimension**. Real embeddings have 384–4096 dims;
you can't picture that, but the math is identical to 2-D.

---

## Dot product — the most important operation
Multiply matching entries and sum them:
```
[1, 2, 3] · [4, 5, 6] = 1·4 + 2·5 + 3·6 = 4 + 10 + 18 = 32
```
```python
np.dot(a, b)      # or  a @ b
```

**What it means:** the dot product is large and positive when two vectors point
the same way, zero when perpendicular, negative when opposite. It's a raw
**similarity score** — the seed of both cosine similarity and attention.

---

## Norm (length / magnitude)
The length of a vector, via Pythagoras:
```
‖[3, 4]‖ = √(3² + 4²) = √25 = 5
```
```python
np.linalg.norm(v)        # or  np.sqrt(np.sum(v**2))
```
A **unit vector** (norm 1) keeps direction but discards length — exactly what
cosine similarity does by dividing out the norms.

---

## Cosine similarity (preview)
Dot product **normalized** by both lengths → pure direction match, in [−1, 1]:
```
cos(a,b) = (a · b) / (‖a‖ · ‖b‖)
```
Full treatment in [05-cosine-similarity.md](05-cosine-similarity.md).

---

## Matrix multiplication
A matrix is a stack of vectors (a 2-D grid). Matrix multiply applies one set of
vectors against another — it's really **many dot products at once**.

```
Rule: (m×n) @ (n×p) = (m×p).   Inner dimensions MUST match.
```
```python
A = np.array([[1, 2], [3, 4]])   # 2x2
B = np.array([[5], [6]])          # 2x1
A @ B                             # 2x1  ->  [[17],[39]]
```
Entry `[i,j]` of the result = (row i of A) · (column j of B).

**Why it dominates ML:** a neural network layer is `output = input @ weights + bias`.
GPUs exist to do giant matrix multiplies fast. Attention is a few matmuls of
query/key/value matrices.

## Why it matters for LLMs/RAG
- **Embeddings** = vectors. **Retrieval** = dot products / cosine over vectors.
- **Every layer** of a transformer = matrix multiplies.
- **Attention** = `softmax(Q @ Kᵀ / √d) @ V` — all dot products and matmuls.

## Common mistakes
- **Shape mismatch** in matmul — inner dims must match. Read the error's shapes.
- **Confusing `*` and `@`** — `*` is element-wise, `@` is matrix multiply.
- **Forgetting to normalize** when you want *direction* similarity, not magnitude.

---

## 🛠️ Practice Activity
**Goal:** Rebuild the core linear-algebra operations from scratch so you truly know what numpy is doing.

**Build it yourself:** Using only plain Python loops (no `np.dot`, no `@`, no `np.linalg`), write three functions: `dot(a, b)` (multiply matching entries, sum), `l2_norm(v)` (sqrt of sum of squares), and `matmul2x2(A, B)` (a 2x2-by-2x2 matrix product as nested lists). Then verify each against numpy's built-ins with `assert` and a small tolerance (hint: compare with `abs(mine - theirs) < 1e-9` for the scalars).

**Where:** `practice/phase-0/linalg_from_scratch.py` (do NOT create the file — the learner will).

**Done when:** All asserts pass for at least two different input pairs, including a non-symmetric matrix so a transpose bug in `matmul2x2` would be caught.

**Stretch (optional):** Generalize `matmul2x2` into `matmul(A, B)` for any compatible shapes, raising a clear error when the inner dimensions don't match.

> Implement it yourself before looking at any reference — the struggle is the point.
