# 2.5 — Decoding Strategies

A trained GPT doesn't hand you words — it hands you a probability distribution over the next token at every step. **Decoding** is the policy you use to turn those numbers into actual text, and it dramatically changes the feel of the output.

> Same model, same prompt, different decoding settings → bland and repetitive, or vivid and unhinged. Decoding is the steering wheel.

## From logits to a chosen token

After the [generation loop](03-building-gpt-nanogpt.md) produces logits for the next position, the standard path is:

```text
logits  --temperature-->  scaled logits  --softmax-->  probabilities  --sample-->  token
```

The [softmax](../phase-0/03-probability.md) converts raw logits into a valid probability distribution. *How* we then pick from that distribution is the whole game.

## Greedy decoding

The simplest rule: always take the single most likely token.

```python
next_id = torch.argmax(logits, dim=-1)   # greedy
```

Greedy is **deterministic** and fine for short, factual outputs. But for open-ended text it tends to be **dull and repetitive** — it can fall into loops like "I think that I think that I think that..." Always taking the locally safest token also misses higher-quality continuations that start with a slightly less probable word. It commits early and never explores.

## Temperature

**Temperature** `T` rescales the logits *before* softmax to sharpen or flatten the distribution:

```text
probs = softmax(logits / T)
```

- `T < 1` (e.g. 0.7) — sharpens. The model gets more confident and focused; high-probability tokens dominate.
- `T = 1` — the distribution as the model learned it.
- `T > 1` (e.g. 1.3) — flattens. More of the probability mass spreads to unlikely tokens → more variety and surprise (and more risk of nonsense).
- `T → 0` — collapses to greedy (the top token gets ~all the mass).

Intuition: dividing by a small `T` exaggerates the gaps between logits (the [softmax](../phase-0/03-probability.md) becomes peakier); dividing by a large `T` shrinks the gaps (flatter).

```python
probs = torch.softmax(logits / temperature, dim=-1)
next_id = torch.multinomial(probs, num_samples=1)
```

## Top-k sampling

Temperature alone still allows the long tail of *very* unlikely tokens to occasionally get picked, which can derail text. **Top-k** caps that: keep only the `k` highest-probability tokens, renormalize, and sample from those.

```text
k = 3
all tokens:  the(.5) a(.2) cat(.1) ... zebra(.000003)
keep top-3:  the(.5) a(.2) cat(.1)  ->  renormalize  ->  sample
```

A fixed `k` is simple but blunt: when the model is very sure, `k=50` may still admit junk; when it's uncertain, `k=50` may be too restrictive.

## Top-p (nucleus) sampling

**Top-p** adapts the cutoff to the model's confidence. Sort tokens by probability and keep the smallest set whose cumulative probability reaches `p` (the "nucleus"); sample from that set.

```text
p = 0.9
sharp distribution:  maybe just 2 tokens reach 0.9   -> few choices
flat distribution:   maybe 40 tokens needed for 0.9  -> many choices
```

Because the candidate pool **grows and shrinks automatically**, top-p is the most popular default for open-ended generation. `p ≈ 0.9–0.95` is a common sweet spot, often combined with a moderate temperature.

## Beam search (brief)

**Beam search** keeps the `b` most probable *sequences* (beams) at each step rather than committing to one token, aiming to maximize total sequence probability. It shines for tasks with a single "correct-ish" answer — **translation, summarization** — where you want the high-probability output.

For **open-ended** generation it's largely avoided: maximizing probability yields text that is bland, generic, and often **repetitive**, because the most probable continuation is rarely the most interesting one. Sampling (temperature + top-p) produces more natural, human-like prose.

## Repetition penalties

To curb loops and echoing, decoders can **penalize tokens that already appeared** by down-weighting their logits before softmax. Related knobs include a *frequency penalty* (scales with how often a token was used) and a *presence penalty* (a flat penalty once a token has appeared at all). Use them lightly — too much and the model starts avoiding necessary words like `the`.

## Practical guidance: what to use when

| Goal | Suggested settings | Why |
| --- | --- | --- |
| Factual / extraction / code | `temperature ≈ 0` (greedy) or very low | Determinism and correctness over variety |
| RAG grounded answers | low temp (0–0.3), top-p ≈ 0.9 | Stay faithful to retrieved context, minimal invention |
| Balanced chat | temp ≈ 0.7, top-p ≈ 0.9 | Natural but reliable |
| Creative writing / brainstorming | temp ≈ 1.0–1.2, top-p ≈ 0.95 | Diversity and surprise are the point |
| Translation / summarization | beam search, or low-temp sampling | Favor the high-probability "right" answer |

A solid default for general use: **temperature 0.7–0.8 with top-p 0.9.** Tune from there.

## Why it matters for LLMs/RAG

- **Faithfulness in RAG.** Even with perfect retrieved context, a high temperature invites the model to drift off-source and **hallucinate**. For grounded Q&A, decode at low temperature so the output stays anchored to the evidence you provided.
- **Reproducibility.** Greedy (or temperature 0) makes outputs deterministic — essential for tests, evals, and debugging a pipeline.
- **It's a free quality lever.** No retraining required: the same model can be tuned from "precise assistant" to "creative writer" purely through decoding parameters.
- **Cost/UX trade-offs.** Strategies like beam search multiply compute; sampling is cheap and usually better for chat.

## Common mistakes

- **High temperature for factual tasks**, then blaming the model for hallucinating. Turn it down.
- **Stacking aggressive settings** (high temp *and* high top-p *and* high top-k) until output becomes incoherent.
- **Using greedy for creative writing** and wondering why it's repetitive and lifeless.
- **Reaching for beam search in open-ended chat**, getting safe, generic text.
- **Expecting determinism while sampling.** Any nonzero temperature with sampling is random; set temperature to 0 (or a fixed seed) when you need repeatable output.
- **Cranking repetition penalties too high**, which distorts grammar by suppressing common necessary words.

---

## 🛠️ Practice Activity
**Goal:** Implement greedy, temperature, top-k, and top-p sampling and watch the chosen-token distribution change.

**Build it yourself:** Start from one fixed logits vector over a small vocabulary (say 10 tokens). Write four separate functions: `greedy` (argmax), `temperature` (softmax of `logits/T` then sample), `top_k` (keep the `k` highest logits, renormalize, sample), and `top_p` (sort, keep the smallest set whose cumulative probability reaches `p`, renormalize, sample). Run each function many times (e.g. 1000 draws) and print a histogram / counts of which tokens were chosen.

**Where:** `practice/phase-2/decoding.py` (do NOT create the file — the learner will).

**Done when:** Greedy always returns the same token; raising temperature visibly widens the spread of chosen tokens; and top-k / top-p only ever pick tokens inside the allowed candidate set (everything else has zero count).

**Stretch (optional):** Add a repetition penalty that down-weights a token's logit each time it is chosen, and confirm runaway repeats shrink.

> Implement it yourself before looking at any reference — the struggle is the point.
