# 6.2 — Query Transformation

[Hybrid search and re-ranking](00-hybrid-search-and-reranking.md) make retrieval *rank better*. Query transformation fixes a problem one layer earlier: the thing you searched with was a bad search query in the first place.

> The user's words and the document's words rarely match. Before you blame the retriever, ask whether you handed it a good query at all.

## Why the raw user query is often a poor search query

Retrieval embeds the query and compares it to chunks. But what users type is frequently *not* shaped like the answer:

- **Too short / vague:** "refunds?" — almost no signal to embed.
- **Conversational, not document-like:** "hey so how long till I get my money back" vs the doc's "Refund processing time."
- **Wrong vocabulary:** the user says "cancel my plan," the doc says "subscription termination."
- **Multi-part:** "compare the free and pro tiers and tell me which has API access" — one embedding has to cover several distinct lookups.
- **Context-dependent follow-ups:** "what about the second one?" means nothing on its own.

The fix is to put a small LLM step *in front of* retrieval that rewrites the query into something that will actually retrieve well. Four standard techniques follow, cheapest first.

## 1. Query rewriting / expansion

Use the LLM to clean up and enrich the query before searching: resolve pronouns from chat history, fix the vocabulary, add synonyms.

```text
user (in a chat):  "and the second one?"
history:           comparing Stripe and PayPal fees
rewritten query:   "PayPal transaction fee structure and rates"
```

Expansion adds related terms so both dense and sparse retrieval have more to match:

```text
original:   "laptop won't turn on"
expanded:   "laptop won't turn on, no power, black screen, won't boot, dead battery"
```

This is the smallest, highest-value transformation — it especially rescues keyword/BM25 retrieval, which is helpless if the user's exact word never appears in the docs.

## 2. Multi-query: generate variants, union the results

One phrasing retrieves one slice of the relevant chunks. Different phrasings retrieve *different* slices. Multi-query asks the LLM for several rewordings, retrieves for each, and unions the results.

```text
user: "How do I make the app faster?"

variant 1: "reduce application latency"
variant 2: "performance optimization techniques"
variant 3: "why is the app slow / bottlenecks"
```

```python
variants = llm(f"Give 3 alternative phrasings of this question:\n{query}")
hits = []
for q in variants:
    hits += retrieve(q, top_k=10)
candidates = dedup(hits)        # union, drop duplicates
# then re-rank the union (see 6.1)
```

This raises **recall** — it casts a wider net so the right chunk is more likely to be caught somewhere. You pay with more retrieval calls and a noisier candidate set, which is exactly why you pair it with a [re-ranker](00-hybrid-search-and-reranking.md) to trim back down.

## 3. HyDE: search with a hypothetical *answer*, not the question

HyDE (**Hypothetical Document Embeddings**) exploits one fact: **answers look like answers, not like questions.** A short question and a documentation paragraph live in different regions of embedding space, so question→chunk similarity can be weak.

So: have the LLM *write a fake answer* to the question, then embed **that** and search with it. The hypothetical answer is shaped like the real document, so it lands near it.

```text
question:  "Can I use the API without a credit card?"

LLM's hypothetical answer (may be factually wrong — doesn't matter):
  "Yes. The free tier provides API access without requiring a credit card.
   You receive an API key on signup and can make requests up to the free quota."

→ embed THIS paragraph → retrieve → find the real doc that confirms/corrects it.
```

The hypothetical answer doesn't need to be *correct* — it only needs to be *shaped like the target document* so its embedding lands in the right neighborhood. The real, retrieved chunks are what the LLM actually answers from. HyDE shines when queries are short and the corpus is dense prose; it costs one extra LLM call before retrieval.

## 4. Step-back prompting: ask the general question first

Some questions are too specific to retrieve directly. Step-back prompting asks a **broader** question first, retrieves the background principles, then answers the specific question grounded in that background.

```text
specific:  "Why did my pod get OOMKilled at exactly 512Mi?"
step-back: "How do Kubernetes memory limits and OOMKills work?"

→ retrieve the general docs on memory limits
→ answer the specific question using those principles
```

It mirrors how an expert thinks: recall the underlying concept, *then* apply it. Best for "why" and reasoning questions where the literal phrasing won't appear verbatim in any single chunk.

## Picking a technique

| Technique | Extra LLM calls | Best for | Main cost |
|---|---|---|---|
| Rewrite / expand | 1 | Vague queries, follow-ups, wrong vocab | Tiny |
| Multi-query | 1 + N retrievals | Broad/ambiguous questions (recall) | More retrieval + noise |
| HyDE | 1 (writes a fake answer) | Short queries, prose corpora | One call before search |
| Step-back | 1–2 | "Why"/reasoning questions | An extra hop |

These compose: rewrite, *then* multi-query the rewrite, *then* re-rank the union. Each step adds latency and cost, so add them deliberately and confirm each one helps with [RAG evaluation](03-rag-evaluation.md) — never stack transformations on faith.

## Why it matters for LLMs/RAG

- Retrieval can only find what the query points at. A better query is often a bigger win than a better embedding model or a bigger top-k.
- These techniques attack the **vocabulary mismatch** between how users ask and how documents are written — the root cause of "the answer is *in the docs* but RAG didn't find it."
- HyDE and step-back are clever because they reshape the query into the *shape of the target* (an answer, a general principle), which is where the relevant chunks actually live.
- They trade extra LLM calls (latency, money) for recall and accuracy. That trade-off is only worth it if you can prove it pays — which is why this phase ends with evaluation.

## Common mistakes

- **Transforming and never measuring.** Each transformation adds latency and can *hurt* on some query types. Verify with a [golden test set](03-rag-evaluation.md).
- **Trusting HyDE's hypothetical answer as fact.** It's a *search probe*, sometimes wrong. Only the retrieved chunks ground the final answer.
- **Multi-query without de-dup or re-ranking.** You flood the prompt with overlapping, noisy chunks and bury the real answer.
- **Forgetting chat context when rewriting.** Follow-ups like "what about the second one?" must be resolved against history *before* embedding, or you search for nothing.
- **Over-engineering simple queries.** A clear, well-phrased question needs no transformation — adding four LLM hops just burns tokens and latency.

---

## 🛠️ Practice Activity
**Goal:** Show that reshaping the query retrieves a relevant doc the raw query misses.

**Build it yourself:** Reuse your Phase 5 mini-RAG retriever and pick one short, awkwardly-phrased query whose answer lives in a doc that uses different vocabulary. Implement **multi-query** (generate 3 paraphrases — mock the LLM with a hard-coded list of variants so you need no API key) and **HyDE** (write one hypothetical answer paragraph, embed *that* instead of the question, and search with it). Retrieve top-k for the raw query, for each multi-query variant, and for the HyDE probe, then union and de-dup the results. Print the relevant doc ids found by each method.

**Where:** `practice/phase-6/query_transform.py` (do NOT create the file — the learner will).

**Done when:** You report recall for the raw query vs the transformed union, and at least one transformation (multi-query or HyDE) retrieves a relevant doc the raw query did not.

**Stretch (optional):** Swap the hard-coded paraphrases for a real LLM call and compare against your mocked variants.

> Implement it yourself before looking at any reference — the struggle is the point.
