# 0.3b — Probability (for LLMs)

LLMs are **probability machines**: at each step they output a probability for
every possible next token, then pick one. Four ideas cover it.

---

## Probability distribution
A set of outcomes with probabilities that are all ≥ 0 and **sum to 1**.
An LLM's output over a 50,000-word vocabulary is one giant distribution:
"next token = 'cat' (0.4), 'dog' (0.1), 'the' (0.05), …".

---

## Softmax — turn scores into probabilities
A model first produces raw scores called **logits** (any real numbers, e.g.
`[2.0, 1.0, 0.1]`). Softmax squashes them into a valid distribution:
```
softmax(x)_i = e^(x_i) / Σ_j e^(x_j)
```
```python
import numpy as np
def softmax(x):
    e = np.exp(x - np.max(x))   # subtract max for numerical stability
    return e / e.sum()
softmax([2.0, 1.0, 0.1])        # ≈ [0.66, 0.24, 0.10]  (sums to 1)
```
- Bigger logit → bigger probability (exponentially so).
- The `- np.max(x)` trick prevents `e^big` from overflowing — **always do it.**

---

## Temperature — controlling randomness
Before softmax, divide logits by a **temperature** `T`:
```
softmax(logits / T)
```
- `T < 1` (e.g. 0.2) → sharper distribution → **focused, deterministic** output.
- `T > 1` (e.g. 1.5) → flatter distribution → **creative, random** output.
- `T → 0` → always pick the single most likely token (greedy).

This is the `temperature` knob you'll set on every LLM API call (Phase 3).

---

## Sampling
Once you have a distribution, **sampling** = drawing a token according to those
probabilities (a 0.4 token gets picked ~40% of the time). Alternatives:
- **Greedy:** always take the max (boring, repetitive).
- **Top-k / top-p:** sample but only from the most likely k tokens / smallest set
  whose probs sum to p. (Full detail in Phase 2 decoding.)

---

## Cross-entropy — the training loss
Measures how **surprised** the model is by the correct answer:
```
loss = -log(probability the model gave to the TRUE next token)
```
```python
# model gave the right token prob 0.9 → small loss; prob 0.1 → big loss
-np.log(0.9)   # ≈ 0.105  (good)
-np.log(0.1)   # ≈ 2.302  (bad — model was confidently wrong)
```
Training = adjust weights to **minimize cross-entropy** = make the model assign
high probability to the actual next token across billions of examples. That's
literally how an LLM is pretrained.

## Why it matters for LLMs/RAG
- **Softmax + temperature + sampling** = how every token is generated.
- **Cross-entropy** = the objective that creates the model in the first place.
- Understanding these demystifies "why is the output random?" and "what does
  temperature do?" — questions you'll face constantly.

## Common mistakes
- **Softmax overflow** — forgetting the `- max(x)` stability trick.
- **Thinking temperature changes the model** — it only reshapes the *same*
  distribution before sampling.
- **`log(0)`** — a probability of exactly 0 gives infinite loss; real code adds a
  tiny epsilon or works in log-space.

---

## 🛠️ Practice Activity
**Goal:** See for yourself that softmax + sampling really produces the distribution it claims — and watch temperature reshape it.

**Build it yourself:** Implement the numerically-stable `softmax(x)` (with the `- max(x)` trick). For a fixed logit vector like `[2.0, 1.0, 0.1, -1.0]`, draw 10,000 samples from its softmax distribution (hint: `np.random.choice(len(p), size=10000, p=p)`) and plot the empirical frequencies next to the theoretical softmax probabilities. Add a temperature parameter so you compute `softmax(logits / T)`, and plot the distribution at `T=0.5` vs `T=2` to compare.

**Where:** `practice/phase-0/softmax_sampling.py` (do NOT create the file — the learner will).

**Done when:** Empirical frequencies match the theoretical probabilities within ~0.01, and your plots clearly show `T=0.5` is sharper (more peaked) than `T=2` (flatter).

**Stretch (optional):** Plot how the probability of the single highest-logit token changes as `T` sweeps from 0.1 to 5.

> Implement it yourself before looking at any reference — the struggle is the point.
