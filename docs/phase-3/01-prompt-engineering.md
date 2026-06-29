# 3.2 — Prompt Engineering

A prompt is a program written in English. The same model can be brilliant or useless on the same task depending only on how you ask — so prompting is a real engineering skill, not a magic incantation.

> The reliable wins are boring: be specific, show examples, ask for a structure you can parse, and iterate against real outputs. This doc covers the handful of techniques that actually move the needle.

## Zero-shot vs few-shot

**Zero-shot** means you just describe the task and ask. No examples.

```text
Classify the sentiment of this review as positive, negative, or neutral:
"The battery dies in an hour."
```

**Few-shot** means you include a few worked examples first, so the model can pattern-match the format and the judgment.

```text
Review: "Fast shipping, works great!" → positive
Review: "Arrived broken." → negative
Review: "It's fine, nothing special." → neutral
Review: "The battery dies in an hour." →
```

Few-shot shines when the task is fuzzy, the output format is specific, or zero-shot is inconsistent. The cost is tokens (every example rides along on every call) — so use the fewest examples that make behavior reliable, usually 2–5.

## Chain-of-thought: "think step by step"

For problems that need reasoning — math, logic, multi-step decisions — asking the model to **show its work** before answering measurably improves accuracy. The classic trigger is literally:

```text
Solve this step by step, then give the final answer.
A shop has 3 boxes of 12 apples. It sells 20. How many remain?
```

Why it helps: generating intermediate steps lets the model "spread the computation out" across tokens instead of guessing an answer in one leap. It's the difference between scribbling on paper and answering instantly.

When it *doesn't* help: simple lookups, classification, or formatting tasks — there the extra reasoning just burns tokens and latency. Reserve chain-of-thought for genuinely multi-step problems.

> Newer Claude models (4.x and Fable 5) have built-in "thinking" modes that do this internally — often you no longer need to prompt for it by hand. Check current behavior via `/claude-api`.

## Role and system prompting

The **system prompt** sets standing behavior: who the model is, what rules it follows, and how it should format output. It's the most leveraged text in your whole request because it applies to every turn.

```text
System: You are a senior Python reviewer. Be concise. Point out bugs and security
issues only — skip style nits. If code looks correct, say so in one line.
```

Giving the model a clear role ("senior Python reviewer") and explicit constraints ("bugs and security only") narrows its behavior far more reliably than burying the same instructions inside a user message.

## Structured output (ask for JSON, then validate)

When your code needs to *consume* the model's answer, free-form prose is a liability. Ask for **JSON** and validate it.

```text
Extract the contact info. Respond with ONLY valid JSON matching:
{"name": string, "email": string, "wants_demo": boolean}

Input: "Hi, I'm Jane Doe (jane@co.com) — can I get a demo?"
```

But models occasionally add a stray comment or break the schema, so **never trust the output blindly — parse and validate it.** [Pydantic](https://docs.pydantic.dev) makes this clean:

```python
from pydantic import BaseModel, ValidationError
import json

class Contact(BaseModel):
    name: str
    email: str
    wants_demo: bool

raw = model_response_text            # the model's reply
try:
    contact = Contact(**json.loads(raw))   # validates types + required fields
except (ValidationError, json.JSONDecodeError):
    ...                              # retry, repair, or surface an error
```

Many APIs go further with **structured output / strict mode** — you hand the model a JSON schema and the API *guarantees* the response conforms. When available, prefer that over hoping the prompt holds. Check `/claude-api` for the current parameter.

## Tool / function calling (high level)

Sometimes the model shouldn't answer from memory — it should *call your code*: look up a price, query a database, send an email. **Tool calling** lets you declare functions (name, description, JSON input schema), and the model responds with a structured request to call one.

```text
1. You define a tool:  get_weather(city: string)
2. You send the user's question + the tool definitions.
3. Model replies: "call get_weather with {city: 'Paris'}"  (structured, not prose)
4. Your code runs the function and sends the result back.
5. Model uses the result to write the final answer.
```

The model never runs your code — it only *requests* calls; you stay in control of execution. This is the foundation of agents and of grounded RAG: retrieval can itself be a tool. The exact schema and loop differ per provider — see `/claude-api` for Anthropic's shape.

## Prompt templates and reusability

Once a prompt works, freeze it into a **template** with named slots instead of pasting strings everywhere. This keeps prompts consistent, version-controllable, and easy to A/B test.

```python
REVIEW_PROMPT = """You are a senior Python reviewer. Be concise.
Review the following code and list only bugs and security issues:

{code}
"""

prompt = REVIEW_PROMPT.format(code=user_code)
```

Treat prompts like code: keep them in one place, comment *why* each instruction exists, and change one thing at a time.

## Being specific, giving examples, iterating

Most prompt failures are vagueness. Watch a before/after:

```text
# Before (vague — output varies wildly)
Summarize this.

# After (specific — predictable, parseable)
Summarize the text below in exactly 3 bullet points, each under 15 words,
focused on action items. Output only the bullets.
```

The loop that actually produces good prompts:

1. Write the simplest prompt that could work.
2. Run it on several **real** inputs, including messy edge cases.
3. Find the failure mode (too long? wrong format? missed a case?).
4. Add one specific instruction or one example that fixes it.
5. Repeat. Stop when it's reliable, not when it's perfect on one example.

## Why it matters for LLMs/RAG

- **RAG quality is prompt quality.** Retrieving the right chunks is wasted if the prompt doesn't tell the model to *use them and cite them, and to say "I don't know" when they don't contain the answer.*
- **Structured output is the API between the LLM and your app.** Routers, extractors, and graders all depend on parseable JSON, not prose.
- **Tool calling = retrieval + actions.** It's how a RAG system fetches documents on demand instead of stuffing everything up front.
- **Few-shot + templates give consistency** across thousands of queries — essential when the same pipeline serves every user.

## Common mistakes

- **Vague instructions.** "Summarize this" gives you something different every run. Specify length, format, and focus.
- **Trusting JSON output without validating it.** Always parse and check (Pydantic, schema, or strict mode) — models occasionally break format.
- **Over-using chain-of-thought** on simple tasks, paying for tokens and latency you don't need.
- **Cramming everything into the user message** when standing rules belong in the system prompt.
- **Tweaking many things at once**, so you can't tell which change helped. Iterate one variable at a time.
- **Testing on one clean example** and shipping — real inputs are messier than your demo.

---

## 🛠️ Practice Activity
**Goal:** Build a reusable prompt template, compare zero-shot vs few-shot on a small sentiment task, and validate a JSON answer.

**Build it yourself:** Hard-code 5 deliberately tricky sentences (sarcasm, mixed sentiment, faint praise). Write a `build_prompt(sentence, examples=None)` template function that produces a zero-shot prompt when `examples` is empty and a few-shot prompt when you pass 2–3 labeled examples. Classify all 5 sentences both ways and print the two label sets side by side. Then change the instruction to demand `{"sentiment": "...", "confidence": 0.0}` JSON only, and validate each reply with `json.loads` (or a Pydantic model), counting how many parse cleanly.

**Where:** `practice/phase-3/prompt_compare.py` (do NOT create the file — the learner will).

**Done when:** Few-shot labels are visibly more consistent/correct than zero-shot on the tricky cases, and every JSON reply parses and validates (or you catch and report the ones that don't).

**Stretch (optional):** Add a one-line auto-repair step that re-prompts once when a reply fails to parse, and report the recovery rate.

> Works with a real model (key in `.env`) or a mock: a stub classifier that returns slightly noisier labels for zero-shot and clean JSON for few-shot lets you exercise the template + validation logic with no key.
>
> Implement it yourself before looking at any reference — the struggle is the point.
