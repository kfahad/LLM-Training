# 0.2 — Python for ML

The three libraries you'll use constantly. You don't need to master them now —
just recognize the patterns when you see them.

---

## NumPy — arrays & math
The foundation. Everything in ML is arrays of numbers (vectors, matrices, tensors).

```python
import numpy as np

a = np.array([1, 2, 3])          # a 1-D vector
M = np.array([[1, 2], [3, 4]])   # a 2-D matrix (2x2)

a.shape        # (3,)   <- ALWAYS check shapes; shape bugs are the #1 ML bug
a + 1          # [2,3,4]  (adds to every element — "broadcasting")
a * 2          # [2,4,6]
np.dot(a, a)   # 14      (dot product: 1*1+2*2+3*3)
a.sum()        # 6
np.sqrt(M)     # element-wise square root
```

**Key idea — vectorization:** never loop element-by-element if a whole-array
operation exists. `a * 2` is one fast C operation; a Python `for` loop is slow.

---

## Pandas — tabular data
Spreadsheets in code. You'll use it to load and clean datasets.

```python
import pandas as pd

df = pd.read_csv("data.csv")
df.head()                 # first 5 rows
df["label"].value_counts()# class distribution (check for imbalance!)
df[df["score"] > 0.5]     # filter rows
df["len"] = df["text"].str.len()   # add a derived column
```

---

## Matplotlib — plots
See your data and results. "Always look at your data" is rule #1 in ML.

```python
import matplotlib.pyplot as plt

plt.plot(losses)               # a training-loss curve
plt.imshow(matrix)             # a heatmap (you use this in Checkpoint 0!)
plt.scatter(x, y)
plt.title("..."); plt.show()
```

---

## Python features you'll lean on
```python
# list comprehension — build lists compactly
squares = [x**2 for x in range(5)]            # [0,1,4,9,16]

# dict comprehension — used for word→index maps in NLP
vocab = {w: i for i, w in enumerate(words)}

# type hints — documentation that tools can check
def cosine(a: np.ndarray, b: np.ndarray) -> float: ...

# f-strings — formatted output
print(f"loss={loss:.3f}")     # 3 decimal places
```

`async`/`await` comes back in Phase 3 (concurrent API calls) — skip it for now.

## Why it matters for LLMs/RAG
Embeddings are numpy arrays. Datasets are pandas DataFrames. Loss curves and
similarity matrices are matplotlib plots. This trio is the substrate everything
else sits on.

## Common mistakes
- **Ignoring `.shape`** — a `(3,)` vector vs a `(3,1)` matrix behave differently.
  Print shapes when confused.
- **Looping instead of vectorizing** — slow and un-idiomatic.
- **Modifying a DataFrame while iterating it** — build new columns instead.

---

## 🛠️ Practice Activity
**Goal:** Touch all three libraries in one go — build a DataFrame, compute stats, and save a chart.

**Build it yourself:** Make a pandas DataFrame of 10 rows with `name` and `score` columns (any made-up data). Print the mean and max score using pandas methods. Add a `normalized` column scaled to [0, 1] (hint: `(score - min) / (max - min)`). Then plot a matplotlib bar chart of name vs score and save it with `plt.savefig(...)` to a PNG.

**Where:** `practice/phase-0/dataframe_stats.py` (do NOT create the file — the learner will).

**Done when:** The script prints the mean and max, the `normalized` column lands in [0, 1] with at least one 0 and one 1, and a PNG bar chart file actually exists on disk after running.

**Stretch (optional):** Sort the bars descending by score and color the single highest bar differently from the rest.

> Implement it yourself before looking at any reference — the struggle is the point.
