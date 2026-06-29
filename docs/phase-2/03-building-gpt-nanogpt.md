# 2.4 — Building a GPT From Scratch (nanoGPT)

This is the most important build of the course. Once you can assemble a working GPT yourself, "LLM" stops being magic and becomes a stack of parts you understand. We follow the spirit of Andrej Karpathy's **nanoGPT** and his walkthrough **"Let's build GPT."**

> A GPT is shockingly simple: embed tokens, add position info, run them through a few [transformer blocks](02-transformer-and-attention.md), and predict the next token. Everything else is scale.

## The objective: next-token prediction

GPT is trained on one deceptively simple task — **predict the next token** given all previous tokens. That's *causal language modeling*.

For each position, the model outputs a probability distribution over the whole vocabulary, and we penalize it for putting low probability on the token that actually came next. The loss is [cross-entropy](../phase-0/03-probability.md):

```text
input:   The  cat  sat  on  the
target:  cat  sat  on   the mat
```

The target is just the input **shifted left by one**. At every position the model makes a prediction, and we average the cross-entropy over all of them. Train this on enough text and the model is forced to learn grammar, facts, and reasoning — all as a side effect of getting good at "what comes next."

## The data pipeline

Turn a raw corpus into training tensors in three steps.

1. **Tokenize** the entire corpus into one long stream of IDs (see [tokenization](00-tokenization.md)).
2. **Slice into blocks** of fixed length `block_size` (the context length).
3. **Make input/target pairs** by shifting the block by one.

```python
import torch

# data: a 1-D LongTensor of token IDs for the whole corpus
block_size = 8
batch_size = 4

def get_batch(data):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size]     for i in ix])   # inputs
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])   # targets (shifted)
    return x, y
```

Each `x[b]` is a context and `y[b]` is that same context shifted one step — the answer key for every position at once.

## The model

A GPT is four conceptual pieces:

```text
token IDs
   │  token embedding   (vocab_size -> n_embd)   lookup table
   ├─ + positional embedding (block_size -> n_embd)
   ▼
[ Transformer block ] x N    (causal self-attention + FFN + residual + LayerNorm)
   ▼
final LayerNorm
   ▼
linear head (n_embd -> vocab_size)  =>  logits over next token
```

In PyTorch, the skeleton is small:

```python
import torch.nn as nn

class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size, n_layer, n_head):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks  = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f    = nn.LayerNorm(n_embd)
        self.head    = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)   # (B, T, n_embd)
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.head(x)                         # (B, T, vocab_size) logits
```

Each `Block` is exactly the [transformer block](02-transformer-and-attention.md) from the previous doc: **causal** multi-head self-attention, a feed-forward MLP, residual connections, and layer norm. The causal mask is what makes this a *generative* model rather than a bidirectional one.

## The training loop (Phase 1 patterns)

The loop is the same one you wrote in [PyTorch](../phase-1/02-pytorch.md): forward, compute loss, backward, step. Nothing new conceptually.

```python
import torch.nn.functional as F

model = GPT(vocab_size, n_embd=128, block_size=8, n_layer=4, n_head=4)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

for step in range(5000):
    x, y = get_batch(train_data)
    logits = model(x)                              # (B, T, vocab_size)
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),          # (B*T, vocab_size)
        y.view(-1)                                 # (B*T,)
    )
    opt.zero_grad()
    loss.backward()                                # backprop via gradient descent
    opt.step()
```

We flatten the time dimension so cross-entropy treats every position in every sequence as an independent prediction. The optimizer nudges weights downhill exactly as in [gradient descent](../phase-0/04-calculus-and-gradients.md) — this small GPT is just a bigger version of the [nets you built from scratch](../phase-1/01-neural-nets-from-scratch.md).

## Generation: autoregressive sampling

To generate, you feed the model a context, sample one token from its output distribution, **append it**, and repeat. The model's own output becomes its next input.

```python
@torch.no_grad()
def generate(model, idx, max_new_tokens, block_size):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]            # never exceed context length
        logits = model(idx_cond)                   # (B, T, vocab_size)
        logits = logits[:, -1, :]                  # take the LAST position only
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)     # append and loop
    return idx
```

Two things to notice: we only use the logits at the **final** position (that's the prediction for the next token), and we crop the context to `block_size` so it never overflows. *How* we pick from `probs` — greedily, with temperature, with top-k/top-p — is the subject of the [next doc on decoding](04-decoding-strategies.md).

## What to expect on a small corpus

Train a tiny GPT on, say, the works of Shakespeare (~1 MB) and you'll see a clear progression:

| Loss / stage | Output looks like |
| --- | --- |
| Start (random) | `qzZ. kx,Jv?` — pure noise |
| Early | `the the and the` — common tokens, no structure |
| Middle | Pronounceable words, Shakespeare-ish rhythm, shaky grammar |
| Converged (small model) | Fluent-looking lines that are mostly **meaningless** |

A character-level nanoGPT will happily produce text that *looks* like Shakespeare while saying nothing coherent. That's expected and instructive: it shows the model genuinely learned the statistics of the data. **Real capability comes from scale** — more data, more parameters, more compute. The architecture you just built is, in essence, the same one behind frontier LLMs.

## Why it matters for LLMs/RAG

- **Demystification.** Every LLM you'll use in RAG is this exact recipe scaled up. Knowing the parts tells you what these systems can and can't do.
- **Context length is `block_size`.** The generation loop *must* crop to the context window — the same hard limit that forces RAG to retrieve a few relevant chunks instead of dumping whole corpora.
- **Pretraining = next-token prediction.** Understanding this clarifies why base models complete text rather than follow instructions, and why a later instruction-tuning/alignment stage is needed before chat behavior.
- **The output is a distribution.** RAG and prompting are ultimately about reshaping that next-token distribution toward grounded, correct tokens.

## Common mistakes

- **Off-by-one targets.** Targets must be inputs shifted by exactly one; a mismatch trains the model on the wrong objective.
- **Using all positions' logits at generation time.** Sampling needs only the **last** position's logits.
- **Forgetting to crop context to `block_size`** in the loop, causing index/shape errors once generation runs long.
- **Dropping the causal mask**, which lets the model see future tokens and produces suspiciously low training loss that never transfers to generation.
- **Expecting meaning from a tiny model.** Coherence is a function of scale; a small corpus yields plausible-looking nonsense, and that's normal.
- **Not flattening `(B, T)` before `cross_entropy`**, leading to shape errors.

---

## 🛠️ Practice Activity
**Goal:** Build the data pipeline and train a character-level bigram language model in PyTorch.

**Build it yourself:** Take a small text file (a few paragraphs or a public-domain snippet), build a char→int vocabulary, and encode the whole corpus into one long `LongTensor`. Make input/target tensors where the target is the input shifted by one. Define a bigram model (`nn.Embedding(vocab, vocab)` whose rows are the next-char logits), train it with `cross_entropy` and `AdamW` for a few thousand steps, then generate text by repeatedly sampling from the softmax of the last logits and appending. Requires `pip install torch`.

**Where:** `practice/phase-2/bigram.py` (do NOT create the file — the learner will).

**Done when:** Training loss falls noticeably from its random start (~`ln(vocab_size)`), and generated text reflects corpus character statistics (real letter pairs and spacing) rather than uniform noise.

**Stretch (optional):** Add a single self-attention head so a character can look back further than one step, and see if the loss drops.

> Implement it yourself before looking at any reference — the struggle is the point.
