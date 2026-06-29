# 7.2 — Optimization & Caching

> The fastest, cheapest token is the one you never generate. Optimization is mostly about doing less work — or reusing work you already did.

This doc covers the main levers to cut cost and latency — quantization, batching, caching, and context management — and how to measure whether your changes actually helped.

## The three things you are trading

Almost every optimization moves you along a triangle of **latency**, **cost**, and **quality**. You rarely improve one for free; you spend from another. The skill is knowing which trade your use case can afford.

| Lever | Helps | Costs you | When to use |
| --- | --- | --- | --- |
| Quantization | Cost, latency, memory | A little quality | Self-hosted models on tight GPUs |
| Batching | Throughput (cost/req) | Per-request latency | High concurrent traffic |
| Caching | Latency, cost | Freshness, memory | Repeated/similar queries |
| Context trimming | Cost, latency | Recall of old context | Long chats, big retrieved sets |

## Quantization

Quantization stores model weights in lower precision (FP16 to INT8 or INT4). The model gets smaller and faster, often with surprisingly little quality loss. It is the highest-leverage knob for **self-hosted** open models because it can fit a bigger model on a cheaper GPU. The mechanics and trade-offs are covered in [quantization](../phase-3/02-local-models-and-quantization.md) — here, just treat it as your first cost lever when you control the weights.

## Batching

Sending requests one at a time underuses the hardware. Grouping concurrent requests into a batch amortizes fixed overhead across many users, raising tokens-per-second and cutting cost per request. The catch: a request might wait a few milliseconds for the batch to fill, so individual latency rises slightly. Modern inference servers do this automatically with continuous batching (see [serving](./00-serving.md)).

## Caching

Caching is the biggest win for production traffic because real users ask the same and similar things constantly. There are two flavors.

**Exact-match (prompt) caching.** If an identical prompt comes in, return the stored response. Trivial to implement with a hash of the normalized prompt as the key. Many hosted providers also offer **prompt caching** of the *prefix* — a long, unchanging system prompt or retrieved context is cached server-side so you only pay full price once, then a discount on repeats.

```python
import hashlib

def cache_key(prompt: str) -> str:
    return hashlib.sha256(prompt.strip().lower().encode()).hexdigest()
```

**Semantic caching.** Exact match misses "What's your refund policy?" vs. "How do I get a refund?" — same intent, different words. Semantic caching embeds the query and looks for a *previous* query that is close enough in vector space, then reuses that answer.

```python
def semantic_cache_lookup(query, store, threshold=0.92):
    q_vec = embed(query)
    hit, score = store.nearest(q_vec)          # cosine similarity
    if score >= threshold:
        return hit.response                    # cache hit, skip the LLM
    return None                                # miss -> call model, then store
```

Two cautions with semantic caching:

- **Threshold tuning is everything.** Too low and you serve wrong answers to subtly different questions; too high and you almost never hit.
- **Invalidate on change.** If the underlying documents update, stale cached answers become wrong. Tie cache entries to a content version and expire them.

## Context-window management

Every token in the prompt costs money and latency, and bloats the KV-cache. Long chat histories and large retrieved document sets are the usual culprits. Strategies, cheapest first:

- **Trim.** Keep the system prompt plus the last N turns; drop the oldest. Simple and effective for most chat.
- **Summarize.** Periodically compress old history into a short running summary so you keep the gist at a fraction of the tokens.
- **Retrieve less, better.** In RAG, four high-relevance chunks usually beat twelve mediocre ones — and cost a third as much.

```text
Turn 20 of a chat:
  Naive:  system + all 19 prior turns  -> 8,000 tokens
  Managed: system + summary + last 4 turns -> 1,400 tokens
Same answer quality, ~5x cheaper per call.
```

## Measuring: p50/p95 and cost per query

You cannot optimize what you do not measure, and **averages lie**. One slow request hidden behind many fast ones disappears in a mean. Use **percentiles**:

- **p50 (median):** the typical experience.
- **p95 / p99:** the tail — what your unluckiest users feel. Tail latency is what generates complaints.

Track these alongside **cost per query**, derived from token counts times provider price (or amortized GPU cost for self-hosted).

```text
Endpoint /ask over last 1h:
  p50 latency:  640 ms
  p95 latency:  2,900 ms   <- investigate the tail
  avg cost/query: $0.0021
  cache hit rate: 38%
```

When you ship an optimization, compare these numbers before and after. A "faster" cache that drops quality, or a quantization that tanks accuracy, will show up here — wire it into your [observability](./02-observability.md) so the comparison is automatic, not anecdotal.

## Why it matters for LLMs/RAG

LLM calls are the dominant cost and latency in most RAG systems, and they scale linearly with traffic. A 40% cache hit rate is a 40% bill cut with zero quality loss on those queries. Quantization can halve your hosting cost; context trimming can do the same on token spend. Just as importantly, these levers keep p95 latency low enough that the product feels responsive at scale. Optimization is what turns a demo that works for ten users into a service that is affordable for ten thousand.

## Common mistakes

- **Optimizing without measuring.** Always compare p50/p95 and cost/query before and after — intuition about latency is usually wrong.
- **Semantic cache threshold too loose.** Serving a near-but-wrong cached answer is worse than a cache miss; tune and test the threshold.
- **Never invalidating caches.** Stale answers after a document update erode trust. Version and expire entries.
- **Chasing cost while ignoring quality.** Quantize and trim too aggressively and accuracy quietly drops; keep a quality check in the loop.
- **Watching averages only.** The mean hides the painful tail. Track percentiles.
- **Stuffing the context window.** More retrieved chunks is not more correct — it is just more expensive and often noisier.

---

## 🛠️ Practice Activity
**Goal:** Build an exact-match cache and a semantic cache in front of a mock LLM call, then measure the hit rate.

**Build it yourself:** Write a `mock_llm(prompt)` that just sleeps briefly and returns a canned string. Wrap it in two caches: an exact-match cache (a dict keyed by the normalized prompt) and a semantic cache that embeds each query and returns a stored answer when cosine similarity to a past query exceeds a threshold (e.g. 0.9). Feed in a list mixing near-duplicate queries ("How do I get a refund?" / "What's your refund policy?") and unrelated ones, then print the hit rate for each cache.

**Where:** `practice/phase-7/caching.py` (do NOT create the file — the learner will).

**Done when:** Near-duplicate queries score a semantic-cache hit, unrelated queries miss, and the printed hit rate matches what you'd expect by hand. Hint: a cheap offline embedding is a bag-of-words or character-trigram vector — no external model needed; cosine = dot product over the product of norms.

**Stretch (optional):** Sweep the similarity threshold from 0.7 to 0.95 and chart how hit rate trades off against serving a wrong cached answer.

> Implement it yourself before looking at any reference — the struggle is the point.
