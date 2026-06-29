# 2.3 — The Transformer & Self-Attention

This is the centerpiece of the whole course. Every modern LLM — GPT, Claude, Llama — is a stack of transformer blocks, and the engine inside each block is **self-attention**.

> Attention lets every token look at every other token and decide, "who here is relevant to me?" — then build a new representation of itself as a weighted blend of those tokens.

## The problem attention solves

Before transformers, sequence models were **RNNs/LSTMs**. They processed tokens one at a time, carrying a hidden state forward. Two big pain points:

1. **Long-range dependencies.** In "The *cat* that the dog chased was *fast*," linking `cat` to `fast` means squeezing information through many sequential steps; signal fades.
2. **No parallelism.** Step *t* needs step *t−1*, so you can't use a GPU's parallel muscle during training.

Attention fixes both. Any token can directly attend to any other token in **one step** (constant path length), and all positions are computed **in parallel** as big matrix multiplications. That parallelism is the reason we can train models on trillions of tokens.

## Self-attention with Query, Key, Value

Every token's embedding is projected into three vectors via learned weight matrices:

- **Query (Q)** — "what am I looking for?"
- **Key (K)** — "what do I offer / what am I about?"
- **Value (V)** — "the actual content I'll hand over if attended to."

A good analogy is search: your **query** is matched against every item's **key**; the better the match, the more of that item's **value** you take.

The entire operation is one formula:

```text
Attention(Q, K, V) = softmax( (Q · Kᵀ) / √d_k ) · V
```

Let's read it piece by piece in plain English:

1. **`Q · Kᵀ`** — take the [dot product](../phase-0/02-linear-algebra.md) of each query with every key. A big dot product means "these two are aligned / relevant." This produces a square **scores** matrix: row *i*, column *j* = how much token *i* cares about token *j*.
2. **`/ √d_k`** — scale the scores down (explained next).
3. **`softmax(...)`** — turn each row of scores into a probability distribution (the [softmax](../phase-0/03-probability.md)). Now every token's attention over the others sums to 1 — these are the **attention weights**.
4. **`· V`** — use those weights to take a **weighted sum of the value vectors**. Tokens you attend to strongly contribute most.

So the chain is: **dot product → similarity score → softmax → weights → weighted sum of values.** Each token walks away with a new vector that mixes in information from whichever tokens mattered.

### A small intuition example

Take "The animal didn't cross the street because **it** was tired."

When the model processes `it`, its query aligns most with the key of `animal` (not `street`), so attention puts high weight there. The output vector for `it` then absorbs `animal`'s value — the model has effectively resolved the pronoun. That's coreference, learned, with no rules.

## Why scale by √d_k

The dot product of two vectors with `d_k` dimensions grows with `d_k` (you're summing more terms). Large raw scores push softmax into a **saturated** region where one weight is ~1 and the rest ~0, making gradients vanish and training unstable.

Dividing by `√d_k` keeps the variance of the scores roughly constant regardless of dimension, so softmax stays in a healthy, well-spread range. It's a small normalization with a big stabilizing effect.

## Multi-head attention

One attention computation gives the model one "way of relating" tokens. But language has many relationships at once — syntactic, semantic, positional. **Multi-head attention** runs several attention operations ("heads") in parallel, each with its own `Q/K/V` projections, then concatenates and mixes the results.

```text
head_1 might track subject–verb agreement
head_2 might track nearby/adjacent words
head_3 might track long-range topic words
...concatenate all heads -> linear projection -> output
```

Each head works in a smaller subspace (`d_model / num_heads`), so multi-head is roughly the same cost as one big head but far more expressive.

## Positional encodings

Attention is **permutation-invariant**: shuffle the input tokens and the math gives the same set of outputs. But "dog bites man" ≠ "man bites dog," so we must **inject order** explicitly.

We add a **positional encoding** to each token embedding before the first block. The original transformer used fixed sinusoidal patterns; modern models often use learned positional embeddings or rotary embeddings (RoPE). The detail varies, but the purpose is constant: give every position a distinct, consistent signal so attention can reason about *where* tokens are, not just *what* they are.

```text
input = token_embedding + positional_encoding
```

## The full transformer block

A real block wraps attention with two more ingredients that make deep stacks trainable.

```text
x = x + MultiHeadAttention(LayerNorm(x))   # attention sublayer + residual
x = x + FeedForward(LayerNorm(x))          # MLP sublayer + residual
```

- **Feed-forward network (FFN):** a small per-token MLP (e.g. `Linear → GELU → Linear`), usually 4× wider in the middle. Attention mixes information *across* tokens; the FFN then processes each token *individually*, adding nonlinear capacity.
- **Residual connections (`x + ...`):** the input skips around each sublayer and is added back. This gives gradients a clean highway through dozens of layers — without residuals, deep transformers barely train.
- **Layer normalization:** normalizes each token's vector to stabilize the scale of activations. (Modern GPTs apply it *before* each sublayer — "pre-norm" — as shown above.)

Stack `N` of these blocks (12, 48, 96, ...) and you have a transformer.

## Encoder vs decoder vs decoder-only

The original 2017 transformer had two halves; today's LLMs usually keep just one.

| Type | Sees | Example | Used for |
| --- | --- | --- | --- |
| Encoder | All tokens, both directions | BERT | Understanding, embeddings, classification |
| Decoder | Only past tokens (causal) | — | Generation half of seq2seq |
| Decoder-only | Only past tokens | GPT, Llama | Text generation, chat, LLMs |

**Encoders** are bidirectional: every token attends to the whole sentence, which is great for producing rich [embeddings](01-embeddings.md). **Decoder-only** models (the GPT family, the focus of this course) generate left-to-right and may only look **backward**.

## Causal masking

For a generator, token *i* must not peek at tokens that come **after** it — during training that would be cheating (it could see the answer it's supposed to predict). We enforce this with a **causal mask**: before softmax, set all "future" scores to `−∞` so their attention weight becomes 0.

```text
scores after masking (rows=query, cols=key):
        t1     t2     t3
t1  [  ok   -inf   -inf ]
t2  [  ok    ok    -inf ]
t3  [  ok    ok     ok  ]
```

This single trick is what turns bidirectional self-attention into an autoregressive language model — exactly what we build in the [next doc](03-building-gpt-nanogpt.md).

## Why it matters for LLMs/RAG

- **It's the whole model.** Understanding `softmax(QKᵀ/√d)·V` means understanding what an LLM *is*, not treating it as a black box.
- **Context window = attention cost.** Self-attention compares every token to every other, so cost grows ~quadratically with sequence length. That's why context windows are finite and why RAG retrieves a *few* relevant chunks instead of pasting everything.
- **Contextual embeddings come from attention.** The reason `bank` means different things in different sentences (see [embeddings](01-embeddings.md)) is attention mixing in neighboring context.
- **Prompt position matters.** Because attention and positional encoding treat positions differently, where you put instructions and retrieved context in a prompt genuinely affects results.

## Common mistakes

- **Confusing Q, K, and V.** Query = what I'm searching for; Key = how I'm indexed; Value = what I deliver. Three different roles, three different matrices.
- **Forgetting the `√d_k` scale**, then wondering why training is unstable or attention is razor-sharp.
- **Thinking attention knows word order on its own.** Without positional encodings it's order-blind.
- **Dropping residuals or layer norm** in a from-scratch build — deep stacks then fail to train.
- **Using a bidirectional (encoder) mindset for a GPT.** Decoder-only models are strictly causal; a missing mask leaks the future and gives unrealistically low training loss.
- **Assuming attention is free.** Its quadratic cost in sequence length is a core practical constraint.

---

## 🛠️ Practice Activity
**Goal:** Implement scaled dot-product attention in numpy and prove the causal mask works.

**Build it yourself:** Make random `Q`, `K`, `V` matrices for a toy sequence of 4 positions with dimension `d` (e.g. `d=8`). Compute the scores `Q @ Kᵀ`, scale by `1/√d`, apply a row-wise softmax, and multiply by `V` to get the outputs. Then add a causal mask: before softmax, set every "future" score (upper triangle) to `-inf` so each position only attends to itself and earlier positions. Print the weight matrix in both the unmasked and masked cases.

**Where:** `practice/phase-2/attention.py` (do NOT create the file — the learner will).

**Done when:** Every row of the weight matrix sums to 1 (within floating-point tolerance), and in the masked version the weights are lower-triangular — all future positions are exactly 0.

**Stretch (optional):** Extend it to multi-head attention by splitting `d` across 2 heads and concatenating the outputs.

> Implement it yourself before looking at any reference — the struggle is the point.
