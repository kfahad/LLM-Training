# LLM & RAG Development: Beginner → Expert

A complete, hands-on curriculum. Every module has **theory → practical build → checkpoint project**. Budget ~6–9 months part-time (8–12 hrs/week). Adjust based on your starting point.

> Default stack: **Python 3.11+**, PyTorch, Hugging Face ecosystem, and one LLM API (Anthropic Claude or OpenAI). Local models via Ollama. Everything runs on Windows + a free Google Colab GPU when you need one.

---

## How to use this course

1. Don't skip Phase 0 unless you're already fluent in Python + basic ML.
2. Type every code example yourself — don't copy-paste. Build the muscle memory.
3. After each phase, do the **Checkpoint Project**. Push it to your Gitea/GitHub. A portfolio is what makes you "expert" in the eyes of others.
4. Keep a learning journal (a markdown file per week): what you built, what broke, what you learned.

---

## Phase 0 — Foundations (2–4 weeks)

**Goal:** Be comfortable with the tools and the math vocabulary so nothing later feels like magic.

### 0.1 Environment setup (do this first)
- Install Python 3.11+, VS Code, Git.
- Learn virtual environments:
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install numpy pandas matplotlib jupyter
  ```
- Get a **Google Colab** account (free GPU) — you'll need it for training.
- Create accounts: Hugging Face, and one LLM provider (Anthropic and/or OpenAI). Generate API keys; store them in a `.env` file (never commit keys).

### 0.2 Python for ML
- Numpy (vectors/matrices), Pandas (data wrangling), matplotlib (plots).
- Type hints, list/dict comprehensions, generators, `async`/`await` basics.

### 0.3 Math you actually need (don't over-invest)
- **Linear algebra:** vectors, dot products, matrix multiply, cosine similarity. (This is the backbone of embeddings + attention.)
- **Probability:** distributions, softmax, sampling, cross-entropy.
- **Calculus:** what a gradient is and why we follow it (gradient descent intuition). You don't need to derive backprop by hand.

**Resources:** 3Blue1Brown "Essence of Linear Algebra" + "Neural Networks" (YouTube); Khan Academy for gaps.

### ✅ Checkpoint Project 0
Implement cosine similarity from scratch in numpy, then use it to find the most similar sentence among 5 hard-coded sentences (use any pre-made embedding or even bag-of-words). Plot the similarity matrix.

---

## Phase 1 — ML & Deep Learning Fundamentals (3–4 weeks)

**Goal:** Understand how neural nets learn, in code.

### 1.1 Classic ML intuition
- Train/test split, overfitting, regularization, loss functions, metrics (accuracy/precision/recall/F1).

### 1.2 Neural networks from scratch
- Build a tiny MLP in pure numpy: forward pass, loss, manual backprop, gradient descent. (Follow Andrej Karpathy's **"micrograd"** — the single best exercise in this whole course.)

### 1.3 PyTorch
- Tensors, autograd, `nn.Module`, optimizers, training loops, GPU `.to(device)`.
- Train a classifier on MNIST or a text-classification dataset.

**Resources:** Karpathy "Neural Networks: Zero to Hero" (YouTube) — do micrograd + makemore episodes. fast.ai Practical Deep Learning (optional, excellent).

### ✅ Checkpoint Project 1
Train a sentiment classifier (positive/negative) on the IMDB dataset using PyTorch. Report accuracy on a held-out test set. Save the model and write a `predict.py` that classifies a new sentence.

---

## Phase 2 — NLP & Transformers: the LLM core (4–5 weeks)

**Goal:** Truly understand what's inside an LLM. This is the difference between a user and a developer.

### 2.1 Text → numbers
- Tokenization: word vs subword. Learn **BPE / WordPiece**. Play with `tiktoken` and Hugging Face tokenizers — see how words split into tokens.
- Embeddings: what they are, why similar meanings cluster.

### 2.2 The Transformer architecture
- Self-attention (queries/keys/values), multi-head attention, positional encodings, feed-forward layers, residual connections, layer norm.
- Read **"The Illustrated Transformer"** (Jay Alammar) and the **"Attention Is All You Need"** paper.

### 2.3 Build a GPT from scratch
- Follow Karpathy's **"Let's build GPT"** (nanoGPT). Implement a character-level transformer that generates Shakespeare-like text. **This is the most important build in the course.** You'll implement attention with your own hands.

### 2.4 Pretraining vs fine-tuning vs alignment
- Causal LM objective (next-token prediction).
- The lifecycle: pretrain → supervised fine-tune (SFT) → RLHF/DPO alignment.
- Decoding strategies: greedy, temperature, top-k, top-p (nucleus), beam search.

### ✅ Checkpoint Project 2
Train nanoGPT on a custom text corpus (e.g., your favorite author, song lyrics, or code). Generate samples. Experiment with temperature/top-p and document how output changes. Bonus: write up "how attention works" in your own words.

---

## Phase 3 — Working with LLMs via APIs & Prompting (2–3 weeks)

**Goal:** Be productive with real production-grade models immediately.

### 3.1 LLM APIs
- Call an LLM API (Anthropic Claude / OpenAI). Understand: system vs user vs assistant roles, messages format, max tokens, temperature, stop sequences, streaming.
- Token counting and **cost estimation** (price per input/output token).
- Handle rate limits, retries, errors.

### 3.2 Prompt engineering (systematically, not vibes)
- Zero-shot, few-shot, chain-of-thought, role prompting.
- Structured output: ask for JSON, validate it. Use tool/function calling.
- Prompt templates and reusability.

### 3.3 Run models locally
- Install **Ollama**, pull a small model (e.g., Llama 3.x 8B, Phi, Qwen). Run inference offline.
- Understand **quantization** (GGUF, 4-bit) and why it lets big models run on small hardware.

> When building with Claude specifically, check current model IDs, pricing, and parameters rather than relying on memory — APIs change. (The `/claude-api` reference in this environment covers this.)

### ✅ Checkpoint Project 3
Build a CLI chatbot that: (a) streams responses, (b) maintains conversation history, (c) supports a `--local` flag to switch between an API model and an Ollama model, (d) prints token usage and estimated cost per turn.

---

## Phase 4 — Fine-tuning & Training LLMs (4–6 weeks)

**Goal:** Customize models — the "LLM model development" half of your goal.

### 4.1 When to fine-tune (and when NOT to)
- Fine-tuning teaches *behavior/format/style*; RAG supplies *knowledge*. Know the difference cold — most beginners fine-tune when they should RAG.

### 4.2 Data preparation
- Build instruction datasets (instruction/input/output). Cleaning, formatting, train/val split.
- Chat templates per model family.

### 4.3 Parameter-efficient fine-tuning (PEFT)
- **LoRA** and **QLoRA** — fine-tune billion-param models on a single Colab GPU.
- Hugging Face `transformers`, `peft`, `trl`, `bitsandbytes`, and **Unsloth** (fast + memory-efficient, great for beginners).
- Hyperparameters: learning rate, epochs, rank, batch size, gradient accumulation.

### 4.4 Full pipeline
- Load base model → apply LoRA → train (SFT) → merge adapters → run inference → push to Hugging Face Hub.

### 4.5 Alignment (intro)
- **DPO** (Direct Preference Optimization) — simpler than RLHF, very practical. Train on a preference dataset (chosen vs rejected).

### 4.6 Evaluation of fine-tuned models
- Held-out eval, qualitative checks, avoiding catastrophic forgetting.

**Resources:** Hugging Face NLP Course (free), Unsloth notebooks, TRL docs.

### ✅ Checkpoint Project 4
Fine-tune a small open model (e.g., Llama 3.x 8B or Qwen 7B) with QLoRA on a domain dataset of your choice (e.g., customer-support Q&A, your company's tone, a coding style). Compare base vs fine-tuned outputs side by side. Publish the adapter to Hugging Face with a model card.

---

## Phase 5 — RAG Fundamentals (3–4 weeks)

**Goal:** Build retrieval-augmented generation end to end.

### 5.1 Why RAG
- LLMs have knowledge cutoffs and hallucinate. RAG grounds answers in your documents with citations. The core loop: **ingest → embed → store → retrieve → augment prompt → generate**.

### 5.2 Ingestion & chunking
- Load PDFs, HTML, markdown, docs. Clean text.
- **Chunking strategies:** fixed-size, recursive, sentence/semantic, with overlap. Chunk size dramatically affects quality — experiment.

### 5.3 Embeddings & vector stores
- Embedding models (open: `bge`, `e5`, `gte`; API: provider embeddings). Trade-offs.
- **Vector databases:** start with **FAISS** or **Chroma** locally; understand cosine/dot-product search and approximate nearest neighbors (HNSW). Cloud options: Qdrant, Weaviate, Pinecone, pgvector.

### 5.4 The retrieval + generation loop
- Embed query → top-k similarity search → stuff retrieved chunks into the prompt → generate grounded answer **with citations**.
- Frameworks: **LangChain** or **LlamaIndex** (learn one well). But also build a minimal RAG **without** a framework once, so you understand what's under the hood.

### ✅ Checkpoint Project 5
Build "Chat with your documents": ingest a folder of PDFs, chunk + embed into Chroma, and answer questions with inline citations (source file + page). Provide a simple Streamlit or Gradio UI. Test that it correctly says "I don't know" when the answer isn't in the docs.

---

## Phase 6 — Advanced RAG (4–5 weeks)

**Goal:** Move from "demo that works" to "system that's actually accurate."

### 6.1 Better retrieval
- **Hybrid search:** combine dense (vector) + sparse (BM25/keyword) retrieval.
- **Re-ranking:** use a cross-encoder reranker (e.g., Cohere Rerank, `bge-reranker`) on top-k candidates.
- **Query transformation:** query rewriting, HyDE (hypothetical document embeddings), multi-query, step-back prompting.

### 6.2 Smarter indexing
- Parent-document / small-to-big retrieval, sentence-window retrieval.
- Metadata filtering (date, source, author).
- Multi-modal RAG (text + tables + images); RAG over structured data (SQL/CSV).

### 6.3 Advanced patterns
- **Agentic RAG:** the model decides *when* and *what* to retrieve, can call multiple tools.
- **GraphRAG:** build a knowledge graph for multi-hop questions.
- Contextual retrieval (prepend context to chunks before embedding).
- Handling long context vs retrieval trade-offs.

### 6.4 RAG evaluation (critical — most people skip it)
- Metrics: **faithfulness/groundedness, answer relevance, context precision/recall.**
- Tools: **RAGAS**, TruLens, DeepEval. Build a golden Q&A test set and measure changes quantitatively — never tune RAG by vibes.

### ✅ Checkpoint Project 6
Upgrade Project 5: add hybrid search + reranking + query rewriting. Build a 30-question evaluation set and measure faithfulness and context recall with RAGAS **before vs after** your improvements. Write up the numbers.

---

## Phase 7 — Production & LLMOps (3–4 weeks)

**Goal:** Ship it, observe it, keep it cheap and safe.

### 7.1 Serving & APIs
- Wrap your model/RAG in **FastAPI**. Streaming endpoints. Containerize with Docker.
- Inference servers: **vLLM** or TGI for high-throughput open-model serving; understand KV-cache, batching.

### 7.2 Optimization
- Quantization, batching, caching (semantic + exact-match prompt caching), context-window management to control cost/latency.

### 7.3 Observability & evaluation in prod
- Tracing/logging with **LangSmith**, **Langfuse**, or Phoenix.
- LLM-as-a-judge evaluation, regression test suites, monitoring drift and cost.

### 7.4 Safety & reliability
- Guardrails: input/output validation, PII handling, prompt-injection defense, jailbreak resistance.
- Structured output validation (Pydantic), retries, fallbacks.

### ✅ Checkpoint Project 7
Deploy your RAG app as a Dockerized FastAPI service with: streaming, request logging/tracing (Langfuse or LangSmith), semantic caching, a Pydantic-validated JSON endpoint, and a basic prompt-injection guardrail. Document p50/p95 latency and cost per query.

---

## Phase 8 — Agents & Frontier Topics (ongoing)

**Goal:** Expert-level breadth.

- **Agents:** tool use, ReAct, planning, multi-agent systems, the Model Context Protocol (MCP). Frameworks: LangGraph, the Claude/OpenAI Agents SDKs.
- **Advanced training:** RLHF/PPO, GRPO, distillation, mixture-of-experts (MoE), long-context techniques.
- **Multimodal models** (vision-language).
- **Efficient inference:** speculative decoding, FlashAttention, paged attention internals.
- Keep up: read papers (arXiv), follow practitioners, reproduce results.

### ✅ Capstone (pick one and go deep)
1. **Domain expert assistant:** fine-tuned model + advanced RAG + agentic tools + full eval suite + deployed API + UI. End to end.
2. **From-scratch mini-LLM:** pretrain a small LM on a curated corpus, SFT it, DPO-align it, evaluate, and write a technical report.
3. **Production RAG platform:** multi-tenant document Q&A with hybrid search, reranking, observability, and a measured accuracy benchmark you improved over 3 iterations.

---

## Master toolbox (reference)

| Area | Tools |
|---|---|
| Core DL | PyTorch, Hugging Face Transformers |
| Fine-tuning | PEFT, TRL, Unsloth, bitsandbytes |
| LLM APIs | Anthropic, OpenAI |
| Local models | Ollama, llama.cpp, vLLM |
| RAG frameworks | LangChain, LlamaIndex |
| Vector DBs | FAISS, Chroma, Qdrant, pgvector, Pinecone |
| Embeddings/Rerank | BGE, E5, GTE, Cohere Rerank |
| Eval | RAGAS, DeepEval, TruLens |
| Observability | LangSmith, Langfuse, Phoenix |
| Serving | FastAPI, Docker, vLLM |
| Agents | LangGraph, MCP, Agents SDKs |

## Best free learning resources
- **Andrej Karpathy — "Neural Networks: Zero to Hero"** (YouTube) — non-negotiable.
- **Hugging Face Courses** (NLP, LLM, Agents) — free, hands-on.
- **Jay Alammar — Illustrated Transformer / GPT** (blog).
- **fast.ai — Practical Deep Learning.**
- Framework docs: LangChain, LlamaIndex, RAGAS, Unsloth.
- Papers: Attention Is All You Need, LoRA, QLoRA, RAG (Lewis et al. 2020), DPO.

---

## Suggested timeline (part-time)

| Months | Focus |
|---|---|
| 1 | Phase 0–1 (foundations, PyTorch) |
| 2 | Phase 2 (transformers, build GPT) |
| 3 | Phase 3–4 (APIs, fine-tuning) |
| 4 | Phase 5 (RAG fundamentals) |
| 5 | Phase 6 (advanced RAG + eval) |
| 6 | Phase 7 (production) |
| 7+ | Phase 8 + capstone |

**Rule of thumb:** spend ~40% reading/watching, ~60% building. Ship the checkpoint projects. That's the whole game.
