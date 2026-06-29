# 7.1 — Serving & APIs

> Ship it, observe it, keep it cheap and safe. Serving is the moment your model stops being a notebook experiment and becomes something other code can call.

This doc covers how to put a model or RAG pipeline behind an HTTP API, why streaming matters, how to containerize it, and when to reach for a dedicated inference server.

## From notebook to endpoint

A model is just a function: text in, text out. To serve it, you wrap that function in a web framework so clients can call it over HTTP. **FastAPI** is the common choice in Python because it is async-friendly, validates request bodies with Pydantic, and generates docs for free.

A minimal endpoint looks like this:

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class Query(BaseModel):
    question: str
    top_k: int = 4

@app.post("/ask")
async def ask(q: Query):
    docs = retrieve(q.question, k=q.top_k)      # your RAG retriever
    answer = llm(build_prompt(q.question, docs))  # your model call
    return {"answer": answer, "sources": [d.id for d in docs]}
```

The Pydantic `Query` model is doing real work here: it rejects malformed requests before they ever reach your model, which is your first cheap line of defense (more in [safety & guardrails](./03-safety-and-guardrails.md)).

## Streaming endpoints (SSE) and why

LLMs generate one token at a time. If you wait for the full answer before responding, a 400-token reply can take many seconds and the user stares at a blank screen. **Streaming** sends tokens as they are produced, so the first words appear almost immediately.

The usual transport is **Server-Sent Events (SSE)**: a long-lived HTTP response that pushes chunks of text. It is simpler than WebSockets and works through most proxies.

```python
from fastapi.responses import StreamingResponse

@app.post("/ask/stream")
async def ask_stream(q: Query):
    async def gen():
        async for token in llm_stream(build_prompt(q.question, retrieve(q.question))):
            yield f"data: {token}\n\n"      # SSE frame
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
```

Why bother? **Perceived latency.** Time-to-first-token (TTFT) of ~300 ms feels instant even if the full answer takes 6 seconds. Streaming does not make generation faster — it makes waiting feel shorter, and lets users bail early on a bad answer. The same SSE pattern is how hosted [streaming APIs](../phase-3/00-llm-apis.md) deliver tokens to you.

## Containerizing with Docker

You want the same environment in dev, CI, and prod. A container pins your Python version, dependencies, and model weights so "works on my machine" stops being a debugging step.

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

A few practical notes:

- Pin dependency versions in `requirements.txt` so rebuilds are reproducible.
- Do **not** bake API keys into the image — pass them as environment variables at runtime.
- For large local models, mount the weights as a volume or use a multi-stage build so the image stays lean.

## Dedicated inference servers

FastAPI calling a model in-process is fine for hosted APIs or low traffic. But if you self-host an **open model** (Llama, Mistral, Qwen) and need high throughput, a general web framework will leave most of your GPU idle. Purpose-built inference servers fix that:

| Server | Good for | Notes |
| --- | --- | --- |
| **vLLM** | High-throughput open-model serving | PagedAttention, OpenAI-compatible API |
| **TGI** (Text Generation Inference) | HuggingFace ecosystem | Production-grade, easy model swaps |
| **Ollama** | Local dev / single user | Simple, not built for concurrency |

These expose an HTTP endpoint just like your FastAPI app — often an **OpenAI-compatible** one — so you can point existing client code at them with a URL change. Many teams run vLLM/TGI for the model and keep a thin FastAPI layer in front for auth, retrieval, and [guardrails](./03-safety-and-guardrails.md).

## KV-cache and continuous batching (intuition)

Two ideas make dedicated servers fast. You do not need the math, just the intuition.

**KV-cache.** When a transformer generates token 50, it needs to "attend" to tokens 1–49. Recomputing those every step would be wasteful, so the server stores each token's key/value vectors and reuses them. The cache grows as the sequence grows. This is why **long prompts cost memory**, and why context-window management (see [optimization & caching](./01-optimization-and-caching.md)) matters for throughput.

**Continuous batching.** GPUs are most efficient processing many requests at once. Naive batching waits for a whole batch to finish before starting the next — but requests finish at different times, so the GPU sits idle waiting for the slowest one. Continuous (or "in-flight") batching slots a new request into the batch the moment any request completes, keeping the GPU saturated.

```text
Static batching:   [req A----][wait...][req B--][wait....]   GPU idle a lot
Continuous batch:  [A][B][C][D inserted as A finishes]...     GPU stays busy
```

The payoff is large: continuous batching plus an efficient KV-cache (vLLM's PagedAttention) can multiply tokens-per-second several times over versus a one-request-at-a-time loop, with no change to output quality.

## Why it matters for LLMs/RAG

Serving is where latency, cost, and reliability become real. A RAG system that answers correctly but takes 12 seconds with no streaming feels broken to users. Choosing the right serving layer — hosted API vs. self-hosted vLLM — sets your ceiling on throughput and your floor on cost. And because the API boundary is where untrusted input enters, it is also where validation and guardrails must live. Get serving right and everything downstream (caching, observability, safety) has a stable surface to attach to.

## Common mistakes

- **No streaming on user-facing endpoints.** Users abandon requests that show nothing for seconds; stream the first token fast.
- **Blocking the event loop.** Calling a synchronous model in an `async def` handler stalls every other request. Use async clients or run blocking work in a threadpool.
- **Baking secrets or weights into the image badly.** Keys leak; bloated images slow deploys. Use env vars and volumes/multi-stage builds.
- **Using FastAPI alone for high-throughput open models.** Without continuous batching you waste GPU. Reach for vLLM or TGI.
- **Ignoring TTFT vs. total latency.** They are different metrics with different fixes; measure both (see [observability](./02-observability.md)).
- **Unbounded context.** Letting prompts grow without limit blows up KV-cache memory and cost — trim and summarize history.

---

## 🛠️ Practice Activity
**Goal:** Put a function behind an HTTP API with both a JSON endpoint and a streaming endpoint.

**Build it yourself:** Wrap a simple function — an echo (`return f"You said: {question}"`) or your Phase 5 RAG pipeline — in a FastAPI app. Add a `POST /chat` that accepts `{"question": "..."}` and returns JSON like `{"answer": "..."}`. Then add a streaming endpoint that yields the answer token-by-token (split on spaces, `yield` each chunk with a tiny `sleep`) as a `StreamingResponse`. Run it with `uvicorn` and exercise both from `curl` or the auto-generated `/docs` page.

**Where:** `practice/phase-7/serving_api.py` (do NOT create the file — the learner will).

**Done when:** `POST /chat` returns valid JSON for a question, and hitting the streaming endpoint visibly delivers the response in chunks rather than all at once. Hint: `pip install fastapi uvicorn`; the streaming handler returns `StreamingResponse(gen(), media_type="text/event-stream")`.

**Stretch (optional):** Add a Pydantic request model that rejects an empty or over-long question with a 422 before any work runs.

> Implement it yourself before looking at any reference — the struggle is the point.
