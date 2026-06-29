# 8.3 — Efficient Inference

> Training is a one-time cost. *Inference* — actually running the model to answer requests — is the bill you pay forever. This doc covers the tricks that make generation faster and cheaper without changing what the model says.

We'll build intuition for the inference bottleneck, then walk through speculative decoding, FlashAttention, paged attention / KV-cache management, and quantization. The theme throughout: the limit is usually *memory*, not raw math.

## The inference bottleneck

Generating text is *autoregressive*: the model produces one token, appends it, and runs again to produce the next. Two facts make this slow.

**It's memory-bandwidth bound, not compute bound.** To generate each token, the hardware must read the model's weights out of memory. For a single token, there's very little arithmetic per byte read — so the GPU spends most of its time *waiting on memory*, not calculating. The bottleneck is how fast you can move weights, not how fast you can multiply.

**The KV-cache grows with every token.** To avoid re-processing the whole sequence each step, the model caches the key and value vectors for past tokens (the "KV-cache"). That cache grows linearly with sequence length and must live in fast memory.

```text
generating token N:
  read all model weights  ─────►  big, repeated every step
  read KV-cache for tokens 1..N-1 ►  grows as the sequence gets longer
  do a little math ──────────────►  cheap by comparison
```

So the two scarce resources are **memory bandwidth** (loading weights) and **memory capacity** (holding the KV-cache). Almost every technique below attacks one of those.

## Speculative decoding

If generation is bottlenecked on reading the big model's weights once per token, can we get more tokens per read? Speculative decoding says yes.

The idea: a small, fast **draft model** guesses the next several tokens cheaply. Then the big **target model** verifies all of them *in a single forward pass* — checking many tokens at once is nearly as cheap as checking one, because the expensive part (loading weights) happens once. Tokens the big model agrees with are accepted; at the first disagreement it corrects and the draft restarts.

```text
draft model:  proposes  "the cat sat on the"   (fast, cheap)
target model: verifies all 5 at once ─► accepts "the cat sat on", rejects "the"
              ► corrects to "a", continue from there
```

The key property: **output is identical to running the big model alone** — verification guarantees it. You only gain speed; you never change the answer. The win is largest when the draft model is accurate (high acceptance rate). Typical speedups are 2–3x on predictable text.

## FlashAttention

[Attention](../phase-2/02-transformer-and-attention.md) compares every token with every other token. A naive implementation builds the full attention-score matrix in memory, writes it out, reads it back to apply softmax, writes again — lots of traffic to slow GPU memory for a matrix that can be huge.

**FlashAttention** computes the *exact same* attention result but is **IO-aware**: it never materializes the full score matrix in slow memory. Instead it processes attention in small tiles that fit in the GPU's fast on-chip memory, fusing the steps so intermediate results stay close to the compute units.

```text
naive:  scores ─► slow memory ─► read back ─► softmax ─► slow memory ─► ...
flash:  process in tiles inside fast on-chip memory; only the result leaves
```

Two things to be clear on: it is **exact**, not an approximation — the math is unchanged. And it's faster purely by moving data smarter, which is why it both speeds things up *and* lets you fit longer sequences in the same memory. It's now the default attention implementation almost everywhere.

## Paged attention and KV-cache management

The KV-cache is the memory hog at serving time, and managing it naively wastes a lot. If you reserve a fixed contiguous block for each request's maximum possible length, every request that finishes early leaves a big hole — *fragmentation* — and you can serve fewer requests at once.

**Paged attention** borrows the operating-system idea of virtual memory. The KV-cache is split into fixed-size **blocks** (pages) that don't have to be contiguous. A request grabs blocks only as it grows, and frees them when done.

```text
without paging:  [req A: reserved max ............]  ← mostly empty, wasted
                 [req B: reserved max ............]
with paging:     blocks allocated on demand, shared pool
                 A: ▣▣▣   B: ▣▣▣▣▣   free: ▣▣▣  ← packed tight
```

The payoff is much higher GPU utilization — more concurrent requests on the same hardware — and it enables sharing: two requests with a common prefix (the same system prompt) can point at the *same* cache blocks instead of duplicating them. This is the core trick behind high-throughput serving engines.

## Quantization for inference

Models store weights as numbers. By default those are 16-bit floats. **Quantization** stores them in fewer bits — 8-bit, 4-bit, sometimes less — so each weight takes less memory and less bandwidth to read.

Because inference is memory-bound, smaller weights are a direct win: less data to move per token means faster generation, and a smaller footprint means the model fits on cheaper hardware (or fits at all).

| Precision | Relative size | Typical use |
|---|---|---|
| FP16 / BF16 | 1x | Full-quality baseline |
| INT8 | ~0.5x | Minimal quality loss, broad support |
| INT4 | ~0.25x | Runs big models on small GPUs; some quality cost |

The trade-off is precision: too-aggressive quantization degrades quality, and how much depends on the method and the model. Modern schemes are good enough that 8-bit is often free and 4-bit is very usable. This is covered in depth, with the formats and tooling for running models locally, in [quantization](../phase-3/02-local-models-and-quantization.md).

## How they fit together

These aren't competing choices — production stacks combine them. A typical serving setup runs a **quantized** model with **FlashAttention**, manages the cache with **paged attention**, and layers **speculative decoding** on top:

```text
quantized weights      → less bandwidth per token
+ FlashAttention       → cheaper, longer-context attention
+ paged KV-cache       → more concurrent requests
+ speculative decoding → more tokens per big-model pass
```

Each attacks a different part of the bottleneck, so the gains largely stack.

## Why it matters for LLMs/RAG

Inference cost and latency decide what you can actually ship. RAG makes this acute: stuffing retrieved chunks into the prompt inflates the input, which grows the KV-cache and slows the first token — so paged attention and FlashAttention are what keep long-context RAG affordable. Quantization decides whether you can self-host a model at all, and speculative decoding shaves latency off every response. Knowing these lets you reason about why a request is slow (memory-bound? cache too big?) and pick the right lever instead of just throwing bigger hardware at it.

## Common mistakes

- **Assuming generation is compute-bound.** It's usually memory-bandwidth bound. Faster matrix math won't help if the GPU is waiting on weight reads — reduce data movement instead.
- **Thinking speculative decoding changes the output.** It doesn't. Verification makes it identical to the big model alone; it only trades a cheap draft for speed.
- **Treating FlashAttention as an approximation.** It computes exact attention — the speedup is from IO-awareness, not from cutting corners.
- **Ignoring the KV-cache when sizing memory.** On long contexts the cache can rival the weights in size. If you only budget for weights, you'll run out of memory under load.
- **Over-quantizing blindly.** 4-bit is usually fine, but quality loss is model- and method-dependent. Always evaluate on your own task before shipping an aggressively quantized model.
- **Optimizing one layer in isolation.** The wins stack — quantization, FlashAttention, paged cache, and speculation each target a different bottleneck. Reaching for only one leaves easy gains on the table.

---

## 🛠️ Practice Activity
**Goal:** Simulate speculative decoding and measure the speedup over one-token-at-a-time generation.

**Build it yourself:** Write a cheap `draft(context, k)` that proposes the next `k` tokens and a `verify(context)` "target" that returns the one true next token (use two simple generators where the draft is sometimes wrong). For each round, compare the draft's proposals against the verifier and accept the longest matching prefix; on the first mismatch, take the verifier's correction and restart drafting from there. Count verifier (target) calls used by speculative decoding versus generating the same sequence one token at a time.

**Where:** `practice/phase-8/spec_decoding.py` (do NOT create the file — the learner will).

**Done when:** You generate a fixed target sequence both ways, report a speedup factor (baseline target-calls ÷ speculative target-calls), and a rejected draft token is handled correctly — accepted tokens before it are kept, the verifier's corrected token replaces the rejection, and the final sequence is identical to the one-at-a-time output.

**Stretch (optional):** Sweep the draft length `k` and the draft's accuracy and plot how acceptance rate drives the speedup — showing why a good draft model matters.

> Implement it yourself before looking at any reference — the struggle is the point.
