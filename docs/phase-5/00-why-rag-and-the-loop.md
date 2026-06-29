# 5.1 — Why RAG & The Core Loop

> LLMs have knowledge cutoffs and hallucinate. RAG (Retrieval-Augmented Generation) grounds answers in *your* documents with citations. The core loop: ingest → embed → store → retrieve → augment prompt → generate.

This doc is the mental model for everything in Phase 5. Once you internalize the loop, every later topic — [chunking](01-chunking.md), [embeddings & vector stores](02-embeddings-and-vector-stores.md) — is just "make one step of the loop better."

## The problems RAG solves

A raw LLM is a frozen brain. It's brilliant at language, but it only knows what was in its training data. That creates four concrete pain points:

| Problem | What goes wrong without RAG | How RAG fixes it |
|---|---|---|
| **Knowledge cutoff** | The model has no idea about anything after its training date. Ask about last week's release and it guesses. | Retrieve current docs at query time and feed them in. |
| **Hallucination** | When the model doesn't know, it confidently makes things up. | Ground the answer in retrieved text; instruct the model to only use that text. |
| **Private / changing data** | Your internal wiki, contracts, and tickets were never in training data. | Index your own documents; update the index whenever data changes. |
| **Citations** | A bare answer can't be trusted or audited. | Attach source + page to every chunk so the answer can cite where it came from. |

The key insight: you don't retrain the model. You change *what it sees* at the moment it answers. The model's job shifts from "recall facts" to "read these passages and answer the question."

## The core loop

There are two phases. **Indexing** happens ahead of time (offline). **Querying** happens per-request (online).

```text
INDEXING (offline, once per document)
  ingest ──> embed ──> store
  (load &     (text →    (vectors + text +
   clean)      vector)    metadata in a DB)

QUERYING (online, every user question)
  question ──> embed ──> retrieve ──> augment prompt ──> generate
                (same    (top-k most   (stuff chunks +    (LLM reads
                 model)   similar       question into a    context,
                          chunks)       prompt)            answers + cites)
```

Step by step:

1. **Ingest** — Load source files (PDF, HTML, Markdown), strip boilerplate, split into [chunks](01-chunking.md).
2. **Embed** — Turn each chunk into a vector (a list of numbers capturing meaning). See [embeddings](02-embeddings-and-vector-stores.md).
3. **Store** — Save vectors + the original text + metadata in a vector database.
4. **Retrieve** — Embed the user's question with the *same* model, then find the top-k chunks whose vectors are closest (usually by [cosine similarity](../phase-0/05-cosine-similarity.md)).
5. **Augment prompt** — Paste those chunks into a prompt template alongside the question.
6. **Generate** — The LLM answers using the supplied context, ideally citing each chunk it used.

A subtle but vital point: the question and the documents must be embedded by the **same model**, or their vectors live in different spaces and "closeness" is meaningless.

## What "grounding" and citations mean

**Grounding** means the answer is anchored to retrieved text rather than the model's memory. Concretely, your prompt says something like: *"Answer using ONLY the context below. If the answer isn't there, say you don't know."* That single instruction turns a confident guesser into a careful reader.

**Citations** mean each claim points back to a source. Because every chunk carries metadata (file, page, URL), you can render answers like:

```text
The warranty period is 24 months [policy.pdf, p.4].
```

Citations are what make RAG trustworthy enough for real work — a user (or auditor) can click through and verify. If the model can't find support in the context, a good system returns "I don't know" instead of inventing an answer.

## RAG vs fine-tuning

People often reach for fine-tuning when RAG is the right tool (and vice versa). See the deeper treatment in [fine-tune vs RAG](../phase-4/00-finetune-vs-rag.md); the short version:

| | RAG | Fine-tuning |
|---|---|---|
| Adds **new facts** | Yes — just re-index | Poorly; baking facts in is expensive and leaky |
| Changes **style / format / behavior** | Limited | Strong |
| Update cost | Edit a document, re-embed it | Re-run a training job |
| Citations | Natural | Not really |
| Best for | Knowledge that changes or is private | Consistent tone, task formatting, niche skills |

Rule of thumb: **RAG for knowledge, fine-tuning for behavior.** They compose — you can fine-tune a model's answering style *and* feed it retrieved context.

## Build a minimal RAG without a framework once

Frameworks (LangChain, LlamaIndex) are great, but they hide the loop behind abstractions. Build the bare version *once* so you understand what's actually happening — what a vector is, what "top-k" returns, what the final prompt literally looks like. After that, frameworks become conveniences instead of magic.

Here's the whole thing as pseudo-code:

```python
# ---- INDEXING (offline) ----
docs = load("handbook.pdf")                 # raw text
chunks = split(docs, size=500, overlap=50)  # list of passages + metadata
vectors = embed([c.text for c in chunks])   # same model used at query time
store.add(vectors, chunks)                   # vector DB: vector + text + meta

# ---- QUERYING (online) ----
def answer(question):
    q_vec = embed([question])[0]
    hits = store.search(q_vec, top_k=4)      # nearest chunks

    context = "\n\n".join(
        f"[{h.meta['source']} p.{h.meta['page']}] {h.text}" for h in hits
    )
    prompt = (
        "Answer using ONLY the context. Cite sources. "
        "If unknown, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    return llm(prompt)
```

That's it. Everything else in production RAG — better chunking, smarter retrieval, reranking — is tuning one of these lines.

## Why it matters for LLMs/RAG

RAG is the default architecture for putting an LLM to work on real, private, or fast-changing data. It sidesteps the model's biggest weaknesses (cutoff, hallucination) without the cost and rigidity of retraining, and it produces auditable, cited answers. Almost every "chat with your docs," internal search, or support-bot product is a RAG loop under the hood. Master the loop and you can reason about *where* a system is failing — bad retrieval, bad chunks, or a bad prompt — instead of treating the whole thing as a black box.

## Common mistakes

- **Treating RAG as a cure for hallucination by itself.** If retrieval returns irrelevant chunks, the model will still improvise. Garbage in, garbage out — retrieval quality is everything.
- **Embedding the question and documents with different models.** Their vector spaces don't align, so "nearest" is noise. Always use the same embedding model on both sides.
- **Reaching for fine-tuning to add facts.** It's expensive, hard to update, and the facts leak unreliably. Use RAG for knowledge; see [fine-tune vs RAG](../phase-4/00-finetune-vs-rag.md).
- **No "I don't know" path.** Without an instruction (and a relevance check), the model answers even when nothing relevant was retrieved.
- **Skipping metadata.** No source/page means no citations and no way to debug *why* a wrong chunk was retrieved.
- **Starting with a heavy framework before understanding the loop.** You'll struggle to debug the parts you never saw. Build the minimal version first.

---

## 🛠️ Practice Activity
**Goal:** Build the entire RAG loop by hand — no framework — over three hard-coded documents.

**Build it yourself:** Hard-code three short, distinct documents (e.g. one about vacation policy, one about expense reports, one about parking). Embed each with a bag-of-words vectorizer (a dict/count vector over the shared vocabulary is fine), embed a query like "how many vacation days do I get?", and reuse your Phase 0 `cosine_similarity` to retrieve the top-1 closest document. Finally assemble an augmented prompt *string* that pastes the retrieved chunk into a template ("Answer using ONLY the context... Context: {chunk} Question: {query}") and print it.

**Where:** `practice/phase-5/minimal_rag.py` (do NOT create the file — the learner will).

**Done when:** For a vacation question, the retrieved top-1 chunk is the vacation document (not the parking one), and the final printed prompt string visibly contains that chunk's text alongside the question.

**Stretch (optional):** Send the assembled prompt to a real model and confirm the answer only uses the supplied context (and says "I don't know" when you query an unrelated topic).

> Implement it yourself before looking at any reference — the struggle is the point.
