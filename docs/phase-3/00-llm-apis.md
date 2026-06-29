# 3.1 — LLM APIs

You don't have to train or host a model to use one. A hosted LLM API takes a list of messages over HTTPS and streams back generated tokens — you send text, you get text.

> The whole interface is deceptively small: a `messages` list, a few knobs (`max_tokens`, `temperature`, stop sequences), and a billing meter that ticks per token. Master those and you can build almost anything.

## The messages format

Modern chat APIs (Anthropic Claude, OpenAI) model a conversation as an ordered list of **messages**, each with a `role` and `content`.

| Role | Who it represents | Typical use |
| --- | --- | --- |
| `system` | The developer's standing instructions | Persona, rules, output format, guardrails |
| `user` | The human (or your app on their behalf) | The actual question or task |
| `assistant` | The model's replies | Prior turns; you append them to keep history |

A request is just the conversation so far. The model reads it and produces the next `assistant` turn.

```text
system:    "You are a terse assistant. Answer in one sentence."
user:      "What is RAG?"
assistant: "Retrieval-Augmented Generation grounds an LLM's answer in fetched documents."
```

The API is **stateless**: it remembers nothing between calls. To continue a conversation, you resend the entire history every time, appending the latest `assistant` reply yourself. (Note: Anthropic's `system` prompt is a top-level field, not a role inside `messages`; OpenAI puts it as the first message. Same idea, slightly different shape.)

## Key parameters

A handful of parameters control generation:

- **`max_tokens`** — a hard cap on how many tokens the model may generate. If output hits the cap it stops mid-sentence, so size it generously (a few hundred for classification, thousands for essays). It does **not** make the model write more — it only limits.
- **`temperature`** — randomness. `0` is (near-)deterministic and picks the most likely token; higher values (up to ~1) flatten the distribution for more variety. Use low for extraction/classification, higher for brainstorming. See [softmax/temperature](../phase-2/04-decoding-strategies.md) for the mechanics.
- **`stop sequences`** — strings that, when generated, halt output immediately (the stop text itself is not included). Handy for structured formats: stop at `\n\n` or a closing tag.

```python
# Conceptual shape of a request (Anthropic Python SDK)
resp = client.messages.create(
    model=MODEL,            # see note on model IDs below
    max_tokens=512,
    temperature=0.0,
    stop_sequences=["\n\nUser:"],
    system="You are a helpful assistant.",
    messages=[{"role": "user", "content": "Summarize photosynthesis in 2 lines."}],
)
```

> Newer Claude models (the Opus/Sonnet/Haiku 4.x and Fable 5 families) prefer "adaptive thinking" over a fixed temperature for hard reasoning, and some reject `temperature` entirely. Don't memorize this — check the current behavior with the `/claude-api` reference command in this environment.

## Streaming: why and when

By default the API computes the whole response, then returns it. **Streaming** instead sends tokens as they're generated, like a typewriter.

Why bother?

- **Perceived latency.** The user sees the first words in ~half a second instead of waiting for the full answer. For chat UIs this is the difference between "snappy" and "frozen."
- **Long outputs.** A 4,000-token answer can take 30+ seconds; a non-streaming HTTP request may time out before it finishes. Streaming keeps the connection alive chunk by chunk.

When *not* to stream: batch jobs, classification, or anything where you only need the final string and nobody is watching a screen.

```python
# Streaming variant — tokens arrive as they're generated
with client.messages.stream(
    model=MODEL,
    max_tokens=512,
    system="You are a helpful assistant.",
    messages=[{"role": "user", "content": "Write a haiku about retrieval."}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
    final = stream.get_final_message()   # full message once the stream ends
```

## Token counting and cost

Billing is per **token**, not per word — and tokenization is exactly what we covered in [tokenization](../phase-2/00-tokenization.md). Two separate meters run:

| | What it is | Relative cost |
| --- | --- | --- |
| **Input tokens** | Everything you send: system + history + new prompt | Cheaper |
| **Output tokens** | Everything the model generates | More expensive (often several times the input rate) |

Output costs more because generating each token requires a full forward pass through the model, whereas input tokens are processed in one efficient batch. This has a practical consequence: **a long prompt is cheaper than a long answer.** Asking for "a 50-word summary" instead of letting it ramble directly saves money.

A rough cost estimate is just:

```text
cost ≈ (input_tokens × input_rate) + (output_tokens × output_rate)
```

Two ways to shrink the bill:

- **Trim the input.** Resending a 10,000-token history on every turn adds up fast — summarize or window old turns.
- **Prompt caching.** If a large prefix (a big system prompt, a fixed document) repeats across requests, providers can cache it so you pay a fraction of the price for the cached portion on subsequent calls. Huge for RAG, where the same instructions ride along on every query.

Don't hardcode per-token prices into your code or your memory — they change. Look up the current model IDs and rates in the official Anthropic docs and via the `/claude-api` reference command here.

## Rate limits, retries, and errors

APIs enforce **rate limits** — caps on requests per minute and tokens per minute. Exceed them and you get HTTP `429 Too Many Requests`. Other failures you'll meet:

| Code | Meaning | Retry? |
| --- | --- | --- |
| `400` | Bad request (malformed input, too many tokens) | No — fix the request |
| `401` | Bad/missing API key | No |
| `429` | Rate limited | Yes, after a delay |
| `500` / `529` | Server error / overloaded | Yes, with backoff |

The fix for the retryable ones is **exponential backoff**: wait 1s, then 2s, then 4s… with a little random "jitter" so a fleet of clients doesn't retry in lockstep.

```python
import time, random

def with_backoff(call, retries=5):
    for attempt in range(retries):
        try:
            return call()
        except RateLimitError:           # or 5xx server errors
            if attempt == retries - 1:
                raise
            delay = (2 ** attempt) + random.random()
            time.sleep(delay)
```

Good news: the official SDKs already retry `429` and `5xx` with backoff for you (configurable via `max_retries`). Only hand-roll this when you need behavior beyond the default.

## Storing keys in `.env`

Your API key is a password that spends real money. **Never** paste it into source code or commit it to git. Keep it in a git-ignored `.env` file and load it at runtime — exactly the pattern from [environment setup](../phase-0/00-environment-setup.md).

```python
from dotenv import load_dotenv
import os, anthropic

load_dotenv()                                  # reads .env into the environment
client = anthropic.Anthropic()                 # auto-reads ANTHROPIC_API_KEY

MODEL = "claude-<current-model-id>"            # model IDs change — confirm via /claude-api
```

```text
# .env  (git-ignored — see .env.example for the template)
ANTHROPIC_API_KEY=sk-ant-...
```

The SDK reads `ANTHROPIC_API_KEY` from the environment automatically, so you rarely pass the key explicitly. Default to the latest, most capable model for your tier unless you have a reason not to, and pin the exact ID by checking the live docs / `/claude-api`.

## Why it matters for LLMs/RAG

- **RAG is mostly prompt assembly.** Retrieved chunks become input tokens; the budget you have for them is dictated by the context window and your cost target. Knowing input vs output pricing tells you how many chunks you can afford to stuff in.
- **Caching makes RAG affordable.** A fixed system prompt + instructions repeated across thousands of queries is the textbook case for prompt caching.
- **Streaming is the default UX.** Any chat-style RAG app should stream, or it will feel broken on long answers.
- **Reliability is non-optional.** Production RAG pipelines hammer the API; without retries and backoff, one rate-limit spike takes the whole feature down.

## Common mistakes

- **Hardcoding the API key** in source (or committing `.env`). Use environment variables and `.gitignore`.
- **Forgetting the API is stateless** — not resending history, then wondering why the model "forgot" the conversation.
- **Setting `max_tokens` too low**, which silently truncates answers mid-sentence. Size it for the longest reasonable output.
- **Estimating cost in words instead of tokens**, or ignoring that output tokens cost more than input.
- **No retry/backoff**, so a transient `429` or `529` becomes a user-facing crash.
- **Pinning stale model IDs or prices from memory.** Both go out of date — verify against the official docs and `/claude-api`.

---

## 🛠️ Practice Activity
**Goal:** Build a multi-turn chat function that maintains conversation history, streams Claude's reply, and prints token usage.

**Build it yourself:** Write `chat(history, user_text, client)` that appends the new `{"role": "user", ...}` message to a running `history` list, calls the model with the **full** history, streams the assistant tokens to the screen as they arrive, then appends the assistant reply back onto `history`. After each turn, print input/output token counts from the final message. Run it for at least 3 turns where turn 3 only makes sense if turns 1–2 were remembered (e.g. "My name is Sam." → "What's 2+2?" → "What's my name?").

**Where:** `practice/phase-3/chat_history.py` (do NOT create the file — the learner will).

**Done when:** The model correctly answers turn 3 using earlier context (proving history is resent), tokens stream incrementally rather than appearing all at once, and an input/output token count prints per turn.

**Stretch (optional):** Add a `trim_history()` that windows old turns once total input tokens exceed a budget, and show the count dropping.

> Offline fallback: if you have no key, define a `MockClient` whose `messages.stream(...)` yields a canned reply word-by-word and exposes `get_final_message()` with fake `usage.input_tokens` / `output_tokens`. Build and test the history + streaming + counting logic against the mock, then swap in `anthropic.Anthropic()` once a real key is in `.env`. Confirm current model IDs via `/claude-api`.
>
> Implement it yourself before looking at any reference — the struggle is the point.
