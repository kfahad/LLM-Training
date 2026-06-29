# 6.4 — RAG Evaluation

This is the doc that turns everything in Phase 6 from guesswork into engineering. Hybrid search, re-ranking, query transformation, agentic loops — every one of them is a *change*, and a change you can't measure is a change you're making blind.

> Never tune RAG by vibes. "It feels better now" is not a result. If you can't put a number on it, you don't know whether you improved the system or just got lucky on the three queries you happened to try.

## Why you must measure (and why most people don't)

The default RAG workflow is: build it, type a few questions, read the answers, nod, ship. The trouble is small:

- You test the same handful of queries you *designed for*, so it always looks good.
- A "better" prompt or a new re-ranker fixes 5 queries and silently breaks 8 — you'd never know.
- "Looks fluent" is not "is correct." LLMs are *professionally* convincing when wrong.

Evaluation replaces "looks fine" with "here are the numbers, before and after." That's the entire difference between a demo and a system you can trust and improve.

## RAG has two halves — measure both

A RAG answer can be wrong in two distinct places, and conflating them wastes days of debugging:

```text
query ─► RETRIEVAL ─► chunks ─► GENERATION ─► answer
            ▲                        ▲
       did we fetch            did the LLM use them
       the right stuff?        faithfully & on-topic?
```

If the **retriever** never fetched the answer, no prompt can save you. If the retriever nailed it but the **LLM** ignored or contradicted the chunks, that's a generation problem. The metrics below pin down *which*.

## The four core metrics

These map cleanly onto two parts of the pipeline. Two judge **retrieval**, two judge **generation**.

| Metric | Question it answers | Part |
|---|---|---|
| **Context recall** | Did we retrieve *all* the chunks needed to answer? | Retrieval |
| **Context precision** | Of what we retrieved, how much was actually relevant (and ranked high)? | Retrieval |
| **Faithfulness / groundedness** | Is the answer supported by the retrieved chunks (no hallucination)? | Generation |
| **Answer relevance** | Does the answer actually address the question asked? | Generation |

### Context precision & recall (this is the [precision/recall](../phase-1/00-classic-ml.md) you already know)

Exactly the classifier idea, applied to retrieved chunks. Think of retrieval as a classifier labeling each chunk "relevant / not."

- **Context recall** = of all the chunks that *were* needed, what fraction did we retrieve? Low recall → the answer wasn't in the context → fix retrieval (hybrid search, bigger top-k, better chunking).
- **Context precision** = of the chunks we retrieved, what fraction were relevant, and were they ranked near the top? Low precision → noisy context distracts the LLM and wastes tokens → add a [re-ranker](00-hybrid-search-and-reranking.md).

The same trade-off applies: widening top-k raises recall but usually lowers precision. You can't read one without the other — just like accuracy alone lies in classic ML.

### Faithfulness & answer relevance

- **Faithfulness (groundedness):** every claim in the answer should be traceable to a retrieved chunk. An answer full of true-but-unsupported facts still fails — it means the model is leaning on its own memory, which is where hallucinations live.
- **Answer relevance:** a faithful answer can still dodge the question ("Refunds are handled by our finance team" when asked *how long* refunds take). This catches on-topic-but-useless responses.

```text
question:   "How long do refunds take?"
chunk:      "Refunds are processed within 5–7 business days."
answer:     "Refunds take 5–7 business days."
→ faithful (matches chunk) ✓   relevant (answers the question) ✓

answer:     "Refunds are usually quick, often same-day."   ← contradicts chunk
→ NOT faithful ✗  (hallucinated; the source says 5–7 days)
```

## Build a golden Q&A test set

You cannot measure without ground truth. A **golden set** is a fixed list of `(question, reference answer, ideally the source chunks)`:

```text
Q: "How long do refunds take?"
A: "5–7 business days."
source: refund-policy.md, chunk 3

Q: "Can I use the API on the free tier?"
A: "Yes, with a monthly quota; no credit card required."
source: pricing.md, chunk 7
```

Guidelines that make a golden set actually useful:

- **30–100+ items** to start — enough that one lucky query can't swing the average.
- **Cover real variety:** easy lookups, multi-hop, "not in the docs" (the right answer is "I don't know"), and known failure cases.
- **Draw from real user queries** once you have them — invented questions miss how people actually ask.
- **Version it.** It's a test set: freeze it, reuse it on every change, grow it when you find new failures.

## Tools

You rarely hand-code these metrics. Standard frameworks compute them for you:

- **RAGAS** — purpose-built for RAG; faithfulness, answer relevance, context precision/recall out of the box.
- **TruLens** — instruments a running RAG app and tracks its "feedback functions" over time.
- **DeepEval** — pytest-style assertions for LLM apps, so evals run in CI like unit tests.

Most use an **LLM-as-a-judge** under the hood (next section) plus your golden set's references.

## Measure before/after — quantitatively

The whole point: every change gets a number, not an opinion.

```python
# Pseudocode for a before/after eval loop.
golden = load_golden_set()                 # fixed questions + references

def evaluate(rag_pipeline):
    rows = []
    for item in golden:
        answer, chunks = rag_pipeline(item.question)
        rows.append({
            "question":     item.question,
            "answer":       answer,
            "contexts":     chunks,
            "reference":    item.reference,
        })
    return ragas_score(rows)               # faithfulness, relevance, precision, recall

baseline = evaluate(current_pipeline)      # e.g. vector-only
candidate = evaluate(pipeline_with_reranker)

print(baseline)    # faithfulness 0.78  ctx_precision 0.55  ctx_recall 0.80
print(candidate)   # faithfulness 0.86  ctx_precision 0.79  ctx_recall 0.82
# re-ranker clearly lifted precision & faithfulness → keep it.
```

Change **one thing at a time** and re-run the *same* golden set. That's how you attribute a gain (or a regression) to a specific change instead of guessing — exactly the train/test discipline from [classic ML](../phase-1/00-classic-ml.md), now applied to retrieval.

## LLM-as-a-judge: useful, but caveats

Most metrics here are scored by *another LLM* comparing the answer to the chunks/reference. It scales and correlates decently with humans — but it is not ground truth:

- **Biases:** judges tend to prefer longer, more confident, or first-listed answers; some favor their own model family's style.
- **Noise:** the same answer can score differently across runs. Use a low temperature and average over items.
- **Not free or instant:** every eval item is extra LLM calls.
- **Calibrate it:** spot-check a sample of the judge's scores against your own human judgment before trusting the aggregate.

Treat LLM-as-a-judge as a fast, cheap *proxy* you periodically validate against humans — not as an oracle.

## Why it matters for LLMs/RAG

- Evaluation is what lets you *iterate*. Every other technique in this phase is a hypothesis; the golden set + metrics are how you accept or reject it.
- Splitting **retrieval** metrics from **generation** metrics tells you *where* to fix — chasing a prompt bug when the real problem is recall wastes days.
- The metrics are the [precision/recall](../phase-1/00-classic-ml.md) and train/test ideas from Phase 1, reused. Same discipline, new domain.
- A frozen golden set is your regression test. It catches the "fixed 5, broke 8" change that vibes-testing always misses.

## Common mistakes

- **Shipping with no eval at all.** The single most common — and most expensive — RAG mistake. Vibes don't scale past three queries.
- **Testing only the queries you designed for.** You confirm what you already believe. Include hard cases and "should say I don't know."
- **Changing several things at once.** Two tweaks, one re-run: you learn nothing about which helped. One variable per measurement.
- **Confusing fluent with correct.** Faithfulness is the metric that separates "sounds right" from "is grounded." Track it.
- **Treating the LLM judge as ground truth.** It's a biased, noisy proxy. Calibrate it against humans and keep a real reference set.
- **A golden set too small or stale.** Ten questions swing wildly on luck; grow it and add every new failure you find.

---

## 🛠️ Practice Activity
**Goal:** Put a real number on your retriever, then move it on purpose.

**Build it yourself:** Write a 5-question golden set as a list of `(question, answer_doc_id)` pairs against your Phase 5 mini-RAG corpus. Run your Phase 5 retriever for each question and compute **context recall** = fraction of questions where the answer's doc id appears in the top-k results. Then change one knob — `k` (e.g. 3 → 5) or the chunk size — and re-run the *same* golden set. Print the recall number BEFORE and AFTER, plus which questions flipped.

**Where:** `practice/phase-6/eval_recall.py` (do NOT create the file — the learner will).

**Done when:** You report a single recall figure before the change and after it (e.g. `recall 0.60 → 0.80`), changing exactly one variable between runs.

**Stretch (optional):** Add a faithfulness check with RAGAS (or a mocked LLM-judge) on the generated answers and report it alongside recall.

> Implement it yourself before looking at any reference — the struggle is the point.
