# 6.3 — Agentic RAG & GraphRAG

So far RAG has been one straight line: query in, retrieve once, answer. This doc covers the patterns for when one retrieval isn't enough — when the model needs to *decide* whether to retrieve, retrieve *several times*, or follow *connections* between facts.

> Static RAG assumes every question needs exactly one lookup. Real questions don't. Sometimes you need zero retrievals, sometimes five, and sometimes you need to *hop* from one fact to the next.

## The limit of static, single-shot RAG

The basic [RAG loop](../phase-5/00-why-rag-and-the-loop.md) always does the same thing: embed the query, fetch top-k once, stuff them in the prompt, answer. That's a fixed pipeline, and it breaks on whole classes of questions:

- **No retrieval needed:** "Rewrite this paragraph to be friendlier." Retrieving anyway just adds noise.
- **Needs several retrievals:** "Compare our 2023 and 2024 refund policies." That's two lookups, not one.
- **Answer depends on a first answer:** "Who manages the person who wrote the auth module?" You must find the author *before* you can find their manager.

Single-shot RAG can't adapt because the *number and content* of retrievals is hard-coded. The next patterns make that part dynamic.

## Agentic RAG: let the model decide when and what to retrieve

In **agentic RAG**, retrieval becomes a **tool** the LLM can choose to call — not a step that always runs. The model reasons about what it needs, calls the retriever (maybe with a transformed query), looks at what came back, and decides whether to retrieve again, call a *different* tool, or answer.

```text
Static RAG:     query ─► retrieve(1x) ─► answer

Agentic RAG:    query ─► [reason] ─► need info? ─► retrieve / search web / SQL
                          ▲                                    │
                          └──────── reflect on results ◄───────┘
                                     (loop until confident) ─► answer
```

The model holds the control flow. It can:

- **Skip retrieval** when it already knows the answer or the task is generative.
- **Choose a source** — internal docs vs web search vs a SQL database vs a calculator.
- **Iterate** — retrieve, notice a gap, refine the query (see [query transformation](01-query-transformation.md)), retrieve again.
- **Self-correct** — judge whether the retrieved chunks are actually relevant before trusting them.

```python
# Conceptually: retrieval is just one tool among several.
tools = [search_docs, search_web, run_sql, calculator]
answer = agent.run(query, tools=tools)   # agent decides which, and how many times
```

This is the bridge to full agents. We keep it conceptual here — the loop mechanics, tool schemas, and reliability concerns are covered in **Phase 8 (agents)**. The mental model for now: *agentic RAG is RAG where retrieval is a decision, not a step.*

The cost: more LLM calls, higher latency, and more ways to fail (the agent can loop, pick the wrong tool, or stop too early). Reach for it when questions are genuinely multi-step or multi-source — not for a FAQ bot.

## GraphRAG: for multi-hop questions over connected facts

Vector search retrieves chunks that are individually *similar* to the query. It's bad at questions whose answer is spread across several documents linked by relationships:

```text
"Which projects depend on a library maintained by someone who left the company?"
```

No single chunk says that. The answer requires *hopping*: person → libraries they maintain → projects depending on those libraries → filter by who left. That's a **multi-hop** question.

**GraphRAG** builds a **knowledge graph** first: an LLM (or extractor) reads the corpus and pulls out **entities** (nodes) and **relationships** (edges).

```text
(Alice) ──maintains──► (libfoo) ──used_by──► (Project-X)
(Alice) ──status────► (left_company)
```

At query time you can now *traverse* edges to gather a connected subgraph, instead of hoping one chunk contains everything. Graph-based approaches also enable **community summaries** — pre-summarizing clusters of related entities to answer broad "what are the main themes?" questions that no single chunk covers.

| | Vector RAG | GraphRAG |
|---|---|---|
| Good at | "Find passages about X" | "How do X and Y connect?" |
| Multi-hop reasoning | Weak | Strong |
| Build cost | Chunk + embed | Extract entities/edges (LLM-heavy) |
| Best for | FAQ, docs, semantic search | Linked data, investigations, "connect the dots" |

GraphRAG is powerful but expensive to build and maintain. Use it when relationships *are* the question; for most lookup-style RAG, hybrid + re-rank is enough.

## Contextual retrieval: fix chunks that lost their context

A subtler accuracy killer: [chunking](../phase-5/01-chunking.md) slices documents, and a slice often loses what it refers to.

```text
raw chunk:  "It increased 3% over the previous quarter."
            (Which metric? Which company? Which quarter? The chunk can't say.)
```

Embedded as-is, that chunk is nearly unretrievable. **Contextual retrieval** (popularized by Anthropic) fixes it: before embedding, prepend a short, LLM-generated description of where the chunk sits in its document.

```text
contextualized chunk:
  "From Acme Corp's Q3 2024 report, revenue section:
   It increased 3% over the previous quarter."
```

Now the chunk carries its own context, so it embeds near "Acme revenue Q3" queries *and* keyword-matches "Acme." It's a cheap, high-impact upgrade — one LLM call per chunk at index time — and pairs naturally with [hybrid search](00-hybrid-search-and-reranking.md).

## Long-context vs retrieval: when do you even need RAG?

Models now take very long context windows (hundreds of thousands of tokens). Tempting thought: skip retrieval, dump *everything* in the prompt. Sometimes right, often not.

| | Long context (stuff it all in) | Retrieval (RAG) |
|---|---|---|
| Cost per query | High — you pay for every token, every call | Low — only the top chunks |
| Scales to millions of docs? | No (won't fit) | Yes |
| Updating knowledge | Re-send everything | Re-index changed docs |
| "Lost in the middle" risk | Real — models miss facts buried mid-prompt | Smaller, focused prompt |
| Best for | One big doc, ad-hoc analysis | Large/changing corpora, production scale |

The honest answer is **both**: retrieve to *narrow* a huge corpus to what's plausibly relevant, then lean on long context to fit *more* of those chunks comfortably. Long context doesn't kill RAG — it relaxes how tightly you must chunk and how few chunks you can afford to send.

## Why it matters for LLMs/RAG

- Static RAG is a special case (exactly one retrieval). Agentic RAG generalizes it: zero, one, or many retrievals across many tools — matching the real shape of questions.
- GraphRAG unlocks **multi-hop** questions that vector similarity fundamentally can't answer, because the answer lives in *relationships*, not in any single passage.
- Contextual retrieval is one of the cheapest accuracy wins available: it repairs the context that chunking destroys, lifting both dense and sparse recall.
- Knowing the long-context trade-off keeps you from over-building. Sometimes the right "advanced RAG" is *less* RAG.

## Common mistakes

- **Reaching for agents/graphs to dodge bad basics.** Fix [chunking](../phase-5/01-chunking.md), add [hybrid + re-rank](00-hybrid-search-and-reranking.md), and contextual retrieval first — they solve most failures far cheaper.
- **Unbounded agentic loops.** An agent free to retrieve forever will sometimes spiral in cost and latency. Cap iterations and tool calls (more in Phase 8).
- **Building a knowledge graph you don't need.** GraphRAG's extraction cost only pays off for genuinely multi-hop, relationship-heavy questions.
- **Embedding context-free chunks.** "It rose 3%" is unretrievable. Add context *before* embedding, not after.
- **Assuming long context replaces retrieval.** It's expensive per token, suffers "lost in the middle," and won't fit a large corpus. Usually you want both.
- **Shipping any of this without measuring.** Every pattern here adds moving parts; prove it helps with [RAG evaluation](03-rag-evaluation.md).

---

## 🛠️ Practice Activity
**Goal:** Make retrieval a *decision*, and answer a multi-hop question by hopping.

**Build it yourself:** Build a toy agentic retriever — a loop that inspects the question and decides whether to call a `search()` tool (e.g. retrieve only if the question mentions an entity it doesn't already know; skip retrieval for a trivial task like "rewrite this sentence to be friendlier"). Separately, build a tiny knowledge graph as a `dict` of `entity → facts/edges` (e.g. `author → wrote module`, `module → owned_by team`, `team → managed_by person`) and answer a 2-hop question by chaining lookups across edges. Print the agent's decision (retrieve vs skip) for two questions and the chained answer for the multi-hop one.

**Where:** `practice/phase-6/agentic_graph.py` (do NOT create the file — the learner will).

**Done when:** The agent skips retrieval for the trivial question and calls `search()` for the entity one, AND the graph correctly answers a 2-hop question (e.g. "Who manages the person who wrote the auth module?") by chaining two lookups.

**Stretch (optional):** Cap the agent at N iterations and add a 3-hop question that forces an extra traversal.

> Implement it yourself before looking at any reference — the struggle is the point.
