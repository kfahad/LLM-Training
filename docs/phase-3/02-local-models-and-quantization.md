# 3.3 — Local Models & Quantization

A hosted API isn't the only way to run an LLM. Open-weight models (Llama, Phi, Qwen, Mistral) can run **on your own machine** — and with quantization, surprisingly small machines.

> The catch is size: a model is mostly a giant pile of numbers (weights). Quantization shrinks those numbers so they fit in your RAM/VRAM, trading a little quality for a lot of practicality.

## Why run locally

Three real reasons to keep the model on your own hardware:

- **Privacy.** Your prompts and data never leave the machine. For medical, legal, or internal-company text, that can be a hard requirement.
- **Cost.** No per-token bill. After the (free) download, inference is just electricity — great for high-volume or experimental workloads.
- **Offline & control.** Works with no internet, no rate limits, no surprise model deprecations. You pin a version and it stays put.

The trade-off: local open models are generally less capable than the latest frontier API models, and *you* own the setup, the hardware, and the performance tuning. Local is a complement to APIs, not a wholesale replacement.

## Ollama basics

[Ollama](https://ollama.com) is the easiest on-ramp: it downloads, manages, and serves local models with one command each. Start with **small** models (7–8B parameters) that fit on consumer hardware.

```bash
# download a model (one-time)
ollama pull llama3.1:8b

# chat with it interactively
ollama run llama3.1:8b
```

Other good small picks:

```bash
ollama pull phi3        # Microsoft Phi — tiny, strong for its size
ollama pull qwen2.5:7b  # Alibaba Qwen — solid multilingual + coding
```

Ollama also exposes a local HTTP server (default `http://localhost:11434`) so your code can talk to it like any API — more on that below.

## What quantization is

A model's weights are normally stored as 16-bit or 32-bit floating-point numbers. **Quantization** stores them with fewer bits — commonly **4-bit** — by mapping the range of values onto a small set of buckets.

```text
Full precision (16-bit):  0.4172, -1.8831, 0.0094, ...   (2 bytes each)
Quantized (4-bit):        rounded to 16 possible levels   (0.5 byte each)
```

The headline effect is **size**: 4-bit weights are roughly a quarter the size of 16-bit. An 8B-parameter model goes from ~16 GB down to ~4–5 GB — the difference between "needs a server GPU" and "runs on a laptop."

### The quality / size / speed trade-off

Fewer bits = smaller and often faster, but less precise weights mean some quality loss.

| Precision | Relative size | Quality | Typical use |
| --- | --- | --- | --- |
| 16-bit (fp16) | 1× (largest) | Best | Training, high-end GPUs |
| 8-bit | ~½ | Near-lossless | When you have the memory to spare |
| 4-bit | ~¼ | Slightly degraded, usually fine | The sweet spot for local inference |
| 2–3-bit | smallest | Noticeably worse | Only when memory is truly tight |

For most local use, **4-bit is the practical default**: the quality drop is small and often unnoticeable for everyday tasks, while the size savings are huge. You'll see labels like `Q4_K_M` — that's a particular 4-bit quantization scheme.

## GGUF format

**GGUF** is the standard file format for quantized models used by `llama.cpp` (the engine under Ollama and many local tools). A single `.gguf` file bundles the quantized weights plus metadata (tokenizer, architecture), so it's self-contained and portable. When you `ollama pull` a model, you're typically fetching a GGUF file at a chosen quantization level.

## Rough VRAM/RAM intuition

The dominant memory cost is the weights themselves, so a quick estimate is:

```text
memory needed ≈ (params in billions) × (bytes per weight) + overhead
```

At 4-bit (~0.5 bytes/param), plus some headroom for context and activations:

| Model size | ~4-bit footprint | Runs comfortably on |
| --- | --- | --- |
| 3B (Phi) | ~2 GB | Most laptops |
| 7–8B (Llama, Qwen) | ~5 GB | 8 GB GPU or 16 GB RAM |
| 13B | ~8 GB | 12–16 GB GPU |
| 70B | ~40 GB | Multi-GPU / server |

Models run fastest entirely in **GPU VRAM**. With no GPU, they run on **CPU + system RAM** — slower, but workable for small models. If a model doesn't fit in VRAM, tools spill the rest to RAM ("offloading"), which works but drops speed sharply.

## A tiny call to a local endpoint

Ollama serves an HTTP API locally, so your Python looks almost like any other API call:

```python
import requests

resp = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "llama3.1:8b",
        "prompt": "Explain RAG in one sentence.",
        "stream": False,
    },
)
print(resp.json()["response"])
```

Because it's local, there's no API key, no per-token cost, and no rate limit — just your hardware's speed.

## When local vs API makes sense

| Use local when… | Use an API when… |
| --- | --- |
| Data must stay private / on-prem | You want the strongest possible model |
| High volume, cost-sensitive | Traffic is spiky or low-volume |
| Offline or air-gapped | You don't want to manage hardware |
| You need full version control | You want minimal setup and maintenance |
| A small model is "good enough" | The task needs frontier-level reasoning |

Many real systems mix both: a small local model for cheap, high-volume, or private steps (classification, routing, PII redaction) and a frontier API for the hard final answer. For Anthropic Claude specifics — including defaulting to the latest, most capable model — check the `/claude-api` reference.

## Why it matters for LLMs/RAG

- **Local embedding models** are extremely common in RAG: embedding thousands of chunks via an API gets expensive, while a small local embedder runs free and offline.
- **Privacy-bound RAG** (internal docs, regulated data) often *must* run the generator locally so no document text leaves the building.
- **Quantization decides feasibility.** Whether you can self-host at all usually comes down to fitting a quantized model into your VRAM/RAM budget.
- **Hybrid pipelines** lean on local models for cheap bulk work and reserve API calls for the steps that need top-tier quality.

## Common mistakes

- **Expecting a quantized 8B local model to match a frontier API model.** It won't — pick the model to the task.
- **Running on CPU and concluding "local is too slow."** A GPU (or a smaller/more-quantized model) changes the picture entirely.
- **Picking too-aggressive quantization (2–3-bit) by default**, then blaming the model for poor quality. Start at 4-bit.
- **Underestimating memory.** Context length and activations add overhead beyond the raw weight size — leave headroom.
- **Assuming local means free effort.** You own setup, updates, and tuning; that's a real (if non-monetary) cost.
- **Forgetting the tokenizer must match the model** — same rule as any model, local or hosted (see [tokenization](../phase-2/00-tokenization.md)).

---

## 🛠️ Practice Activity
**Goal:** Run a small model fully offline with Ollama and measure its generation throughput in tokens/sec.

**Build it yourself:** Install Ollama and `ollama pull` a small model (e.g. `llama3.2` or `phi3`). Write a Python loop that sends 3–5 prompts to the local endpoint (`http://localhost:11434`), prints each coherent reply, and times generation. For each call, divide the response's output-token count by wall-clock seconds to get tokens/sec, then print a per-prompt number and the average. Use the streaming or `eval_count` / `eval_duration` fields Ollama returns to get an honest token count rather than guessing from words.

**Where:** `practice/phase-3/ollama_throughput.py` (do NOT create the file — the learner will).

**Done when:** You get a coherent reply with no internet/API key involved and print a real tokens/sec figure (per prompt and averaged).

**Stretch (optional):** Pull the same model at two quantization levels (or two model sizes) and chart how tokens/sec and answer quality shift.

> This activity is genuinely local — it needs **Ollama installed** and a model pulled, but **no API key and no `.env`**. If you can't install Ollama at all, you can still write and unit-test the timing/tokens-per-sec math against a stub that returns a fixed reply, `eval_count`, and `eval_duration` — but a true pass requires a real local reply.
>
> Implement it yourself before looking at any reference — the struggle is the point.
