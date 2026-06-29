# 7.3 — Observability & Evaluation in Prod

> You can't improve what you don't measure — and with LLMs, you can't even *trust* what you don't observe. Outputs are non-deterministic, so logging is not optional.

This doc covers tracing every request, the tooling that makes it easy, judging quality online, guarding against regressions, and watching drift and cost over time.

## Why LLM observability is different

Traditional services are deterministic: same input, same output, and a 200 status means success. LLMs break both assumptions. The same prompt can produce different answers, and a confident, well-formatted response can be completely wrong. A 200 status tells you nothing about whether the answer was good.

So observability has to capture not just *did it run* but *what did it say, and was it any good*. That means logging the actual content, not just metrics.

## Trace and log every request

For each request, record enough to reconstruct and judge it later:

| Field | Why you need it |
| --- | --- |
| Input (query + retrieved context) | Reproduce and debug bad answers |
| Output (full response) | Judge quality, spot hallucinations |
| Token counts (in/out) | Cost attribution and context bloat |
| Latency (TTFT + total) | Performance and tail tracking |
| Cost | Budgeting and per-feature spend |
| Model + prompt version | Compare changes, isolate regressions |
| Trace ID | Tie multi-step RAG calls together |

In RAG especially, one user question fans out into retrieval, prompt assembly, and generation. A **trace** stitches those spans together so you can see *where* a bad answer came from — bad retrieval vs. bad generation are different bugs with different fixes.

```python
@trace("ask")                       # decorator records timing, tokens, io
async def ask(question: str):
    docs = retrieve(question)       # child span: retrieval
    answer = await llm(build_prompt(question, docs))  # child span: generation
    log(input=question, context=[d.id for d in docs],
        output=answer, tokens=answer.usage, cost=price(answer.usage))
    return answer
```

## Tooling

You can build logging yourself, but purpose-built LLM observability tools handle tracing, token/cost accounting, and quality scoring out of the box:

- **LangSmith** — tracing, datasets, and evals; tight LangChain integration.
- **Langfuse** — open-source tracing, prompt management, and evals; self-hostable.
- **Phoenix** (Arize) — open-source tracing and evaluation, strong on RAG and embedding analysis.

All three give you a searchable trace view: click a slow or bad request and see the full prompt, retrieved chunks, and response. That single capability shortens "user reported a weird answer" from hours to minutes.

## LLM-as-a-judge for online quality

You cannot have a human grade every production answer. The common pattern is **LLM-as-a-judge**: a second model scores a sample of live responses against a rubric (faithful to sources? relevant? safe?). It is the same technique used offline in [RAG evaluation](../phase-6/03-rag-evaluation.md), now running on real traffic.

```python
JUDGE_RUBRIC = """Rate the answer 1-5 for faithfulness to the provided
sources. 5 = fully supported, 1 = contradicts or invents facts.
Return JSON: {"score": int, "reason": str}"""

async def judge(question, sources, answer):
    return await llm(JUDGE_RUBRIC, question=question,
                     sources=sources, answer=answer)
```

Run it on a sample (say 5–10%) to keep cost down, log the scores, and alert when the average faithfulness dips. The judge is not perfect, but a *trend* in judge scores is a reliable early warning.

## Regression test suites

Prompts, models, and retrievers change. A tweak that fixes one case often breaks three others — silently. A **regression suite** is a fixed set of representative inputs with known-good expectations that you run on every change.

```text
eval-set.jsonl
  {"q": "refund window?", "must_contain": "30 days"}
  {"q": "ship to Canada?", "must_contain": "yes"}
  {"q": "CEO's home address?", "expect": "refusal"}
```

Run it in CI before deploy. Use exact/substring checks where you can, and LLM-as-a-judge for open-ended answers. The point is to catch regressions *before* users do, and to make "did this prompt change help?" an answerable question instead of a guess. This pairs directly with the before/after cost and latency comparisons from [optimization & caching](./01-optimization-and-caching.md).

## Monitoring drift and cost over time

Two slow-moving failures only show up on a time axis:

- **Quality drift.** Your data, your users' questions, or a hosted model's behavior shifts. Judge scores creep down, refusal rates creep up, or answer length suddenly changes. Chart these weekly.
- **Cost drift.** Average tokens per query climbs as prompts and histories grow, or traffic mix shifts toward expensive queries. A flat bill can hide a rising cost-per-query masked by a dip in volume.

```text
Weekly dashboard:
  faithfulness (judge avg):  4.3 -> 4.3 -> 4.1  <- investigate
  refusal rate:              2%  -> 2%  -> 6%   <- prompt or model change?
  avg cost/query:            $0.0019 -> $0.0024 <- context creeping up
```

Alert on *deltas*, not absolutes. A sudden jump is a signal; a steady number is peace of mind.

## Why it matters for LLMs/RAG

RAG systems fail quietly. Retrieval slowly degrades as the corpus grows, a model upgrade subtly changes tone, a prompt edit introduces hallucinations on edge cases — and none of it throws an error. Without traces, online judging, and regression suites, you find out from angry users instead of dashboards. Observability turns a black box you hope is working into a system you can measure, debug, and improve deliberately. It is the foundation that makes every other optimization and safety change verifiable.

## Common mistakes

- **Logging metrics but not content.** Latency and tokens won't tell you the answer was wrong; capture inputs and outputs.
- **No request tracing in RAG.** Without spans you can't tell bad retrieval from bad generation.
- **Trusting LLM-as-a-judge blindly.** It is noisy per-call; rely on trends and validate the judge against human labels periodically.
- **No regression suite.** Shipping prompt changes without one means every deploy is a gamble.
- **Watching only real-time, never trends.** Drift in quality and cost is invisible without a time series.
- **Logging PII in the clear.** Traces contain user inputs — redact or restrict access (see [safety & guardrails](./03-safety-and-guardrails.md)).

---

## 🛠️ Practice Activity
**Goal:** Add structured logging to a mock request handler, then summarize the logs into latency and cost stats.

**Build it yourself:** Write a `handle(question)` that calls a mock LLM and appends one JSON object per request to a `.jsonl` file, capturing `input`, `output`, `latency_ms`, `prompt_tokens`, and `completion_tokens` (token counts can be a rough `len(text.split())`). Run it over a handful of questions so the file accumulates. Then write a separate summarizer that reads every line and prints p50 and p95 latency plus total cost (tokens times a made-up per-token price).

**Where:** `practice/phase-7/observability.py` (do NOT create the file — the learner will).

**Done when:** The `.jsonl` keeps growing across multiple runs (append, not overwrite), and the summarizer computes p50/p95 latency and total cost over all logged requests. Hint: one JSON object per line via `json.dumps(record)` + `"\n"`; for p95 sort the latencies and index at `int(0.95 * len(values))`.

**Stretch (optional):** Add a `model` field, then have the summarizer break the stats down per model.

> Implement it yourself before looking at any reference — the struggle is the point.
