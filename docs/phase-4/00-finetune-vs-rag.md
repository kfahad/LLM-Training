# 4.1 — Fine-tuning vs RAG (when to use which)

> Fine-tuning teaches *behavior/format/style*; RAG supplies *knowledge*. Know the difference cold — most beginners fine-tune when they should RAG.

This is the first decision you make on almost every LLM project, and getting it wrong costs weeks. The two techniques solve genuinely different problems. This doc draws the line clearly, then shows why you'll usually want both.

## The core distinction

A pretrained model already knows a lot, but it knows it *in general* and answers *in some default way*. You usually want to change one of two things:

- **How it behaves** — its tone, its output format, the kind of reasoning it shows, whether it always returns clean JSON, whether it speaks like your brand. This is a *pattern* you want baked into the weights.
- **What it knows** — your internal docs, last week's prices, this customer's order history. This is *fresh, factual, and changes constantly*.

Fine-tuning is the right tool for the first. RAG (Retrieval-Augmented Generation) is the right tool for the second.

```text
Fine-tuning  →  edits the model's weights  →  changes default behavior/style/format
RAG          →  retrieves text at query time  →  injects knowledge into the prompt
```

A quick gut check: if you can fix the problem by *pasting the right paragraph into the prompt*, you need retrieval, not fine-tuning. If pasting examples into the prompt only *kind of* works and you wish the model "just did this every time," you need fine-tuning.

## How fine-tuning changes the model

Fine-tuning continues training on your examples, nudging the weights so the model's *default* output shifts toward your data. After [supervised fine-tuning (SFT)](./01-data-prep-and-chat-templates.md) on a few thousand `(prompt, ideal answer)` pairs, the model reliably produces that style without you reminding it.

What it's great at:

- Enforcing a strict **output format** (always valid JSON, a fixed schema, a specific function-call style).
- Adopting a **tone or persona** consistently.
- Teaching a **skill or task shape** (e.g. "classify support tickets into these 12 categories" or "rewrite legal text in plain English").
- **Distilling** a big model's behavior into a smaller, cheaper one.

What it's bad at:

- Memorizing facts reliably. The model may *sound* confident but blend or hallucinate details, and it has no notion of "this fact changed yesterday."
- Anything that needs to be **current** or **per-user**.

## How RAG changes the answer

RAG leaves the weights alone. At query time it **retrieves** relevant chunks from a knowledge base (via embeddings + a vector store) and pastes them into the prompt as context, so the model answers *grounded* in real text. You'll build this end-to-end in [Phase 5 — RAG](../phase-5/00-why-rag-and-the-loop.md).

What it's great at:

- **Fresh knowledge** — update the database, not the model.
- **Factual grounding and citations** — you can point at the source chunk.
- **Per-tenant / per-user data** without training a model per customer.
- **Cheap iteration** — re-index instead of re-train.

What it's bad at:

- Changing *how* the model writes or formats. RAG gives it facts; it won't make a chatty model terse or force clean JSON.
- Tasks where the needed behavior isn't expressible as "here's relevant text, now answer."

## Cost and maintenance trade-offs

| Dimension | Fine-tuning | RAG |
|---|---|---|
| Up-front effort | Curate dataset, run training, evaluate | Build chunking + embedding + retrieval pipeline |
| Updating knowledge | Re-train (slow, costly) | Re-index documents (fast, cheap) |
| Hardware | GPU for training (or a hosted API) | Embedding model + vector DB; lighter |
| Per-query cost | Lower (no big retrieved context) | Higher (retrieved chunks add input tokens) |
| Latency | Lower (short prompts) | Higher (retrieval step + bigger prompt) |
| Auditability | Hard — knowledge is opaque in weights | Easy — you can show the cited source |
| Best for | Behavior, style, format, skills | Facts, freshness, per-user data |

Two patterns fall out of this table. If your *knowledge* changes weekly, fine-tuning it in is a maintenance treadmill — use RAG. If your *behavior* requirement is stable but strict, RAG will never make it reliable — fine-tune it.

## They're complementary, not either/or

The framing as a versus is mostly a teaching device. Production systems routinely do both:

1. **Fine-tune** a model so it follows your format, tone, and tool-calling conventions reliably.
2. **Wrap it in RAG** so it answers from current, authoritative documents.

A concrete example: a support assistant is **fine-tuned** to always answer in a warm, on-brand voice and emit a structured `{answer, sources, escalate}` object, and uses **RAG** to pull the actual policy text it answers from. Neither technique alone gets you there.

If you remember one sentence: **fine-tune the *how*, retrieve the *what*.**

## A simple decision flow

```text
Need the model to behave/format differently by default?
        │ yes → fine-tune (SFT, then maybe DPO)
        │ no
        ▼
Need fresh / factual / per-user knowledge?
        │ yes → RAG
        │ no
        ▼
Maybe just prompt engineering is enough — try that first.
```

Prompt engineering deserves a line of its own: before either heavy option, see how far a well-written system prompt and a few in-context examples get you. They're free and instant. Reach for fine-tuning or RAG only when prompting plateaus.

## A worked judgment call

Suppose users complain your bot "doesn't know our refund policy and sounds robotic." That's *two* problems:

- "Doesn't know our refund policy" → **knowledge**, and it changes when legal updates it → **RAG**.
- "Sounds robotic" → **behavior/style** → **fine-tune** on examples of the voice you want.

Beginners often try to fix both by fine-tuning the policy into the model. It half-works for a month, then the policy changes and the model confidently quotes the old one. Splitting the problem along the *behavior vs knowledge* line is the whole skill.

## Why it matters for LLMs/RAG

This choice sets the architecture of your entire project. Pick fine-tuning for a knowledge problem and you'll fight stale facts and hallucinations forever; pick RAG for a behavior problem and no amount of retrieved context will make the output reliable. Most real systems land on a layered design — a fine-tuned model for *how it acts* sitting inside a RAG pipeline for *what it knows* — and understanding the split lets you put each requirement where it actually belongs.

## Common mistakes

- **Fine-tuning to inject facts.** The model memorizes unreliably, hallucinates, and can't be updated without retraining. Use RAG for knowledge.
- **Expecting RAG to fix tone or format.** Retrieval supplies text, not behavior. A verbose model stays verbose. Fine-tune for style.
- **Skipping prompt engineering.** Both techniques are expensive next to a good system prompt and a few examples. Exhaust prompting first.
- **Treating it as either/or.** The strongest systems combine both; don't force a choice the problem doesn't require.
- **Fine-tuning on knowledge that changes.** You'll be retraining constantly. If facts move, retrieve them.
- **No evaluation set.** Without held-out examples you can't tell whether fine-tuning or RAG actually helped — you're just guessing.

---

## 🛠️ Practice Activity
**Goal:** Turn the *behavior-vs-knowledge* split into a tool you can run, not just a rule you nod at.

**Build it yourself:** Write a `recommend(scenario)` function that takes a short scenario string and returns one of `"fine-tune"`, `"RAG"`, or `"both"` plus a one-line justification. Drive it from a small checklist — does the need involve *fresh/changing/per-user facts* (→ RAG), *stable style/format/skill* (→ fine-tune), or both? Then run it on 5 hard-coded scenarios, e.g. `"answer questions over our changing internal wiki"`, `"always reply in our brand's terse style"`, `"emit valid JSON and cite the policy it quotes"`. Print the scenario, the verdict, and the reason for each.

**Where:** `practice/phase-4/recommend.py` (do NOT create the file — the learner will).

**Done when:** All 5 scenarios print a verdict whose one-line justification you can defend out loud, and at least one lands on `"both"` for the right reason (a behavior need *and* a knowledge need in the same scenario).

**Stretch (optional):** Add a `"prompt-engineering"` verdict for scenarios a good system prompt plus a couple of examples would solve, and make `recommend` reach for it before the heavier options.

> Implement it yourself before looking at any reference — the struggle is the point.
