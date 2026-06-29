# 📚 Concept Docs

Plain-English explanations of every concept in the course — **read the doc, then implement**.
Each doc follows the same shape: *what it is → intuition → the math → in code → why it matters for LLMs/RAG → common mistakes*.

Status legend: ✅ written · ⏳ written just-in-time when you reach that phase.
Ask me "write the docs for Phase N" and I'll fill that section in depth before you start it.

---

## Phase 0 — Foundations
| # | Topic | Doc |
|---|---|---|
| 0.1 | Environment & virtual environments | ✅ [phase-0/00-environment-setup.md](phase-0/00-environment-setup.md) |
| 0.2 | Python for ML (numpy/pandas/matplotlib) | ✅ [phase-0/01-python-for-ml.md](phase-0/01-python-for-ml.md) |
| 0.3a | Linear algebra (vectors, dot product, matmul) | ✅ [phase-0/02-linear-algebra.md](phase-0/02-linear-algebra.md) |
| 0.3b | Probability (softmax, sampling, cross-entropy) | ✅ [phase-0/03-probability.md](phase-0/03-probability.md) |
| 0.3c | Calculus (gradients, gradient descent) | ✅ [phase-0/04-calculus-and-gradients.md](phase-0/04-calculus-and-gradients.md) |
| CP0 | Cosine similarity (checkpoint concept) | ✅ [phase-0/05-cosine-similarity.md](phase-0/05-cosine-similarity.md) |

## Phase 1 — ML & Deep Learning Fundamentals
| Topic | Doc |
|---|---|
| Classic ML: overfitting, loss, metrics | ✅ [phase-1/00-classic-ml.md](phase-1/00-classic-ml.md) |
| Neural nets from scratch (micrograd, backprop) | ✅ [phase-1/01-neural-nets-from-scratch.md](phase-1/01-neural-nets-from-scratch.md) |
| PyTorch: tensors, autograd, training loops | ✅ [phase-1/02-pytorch.md](phase-1/02-pytorch.md) |

## Phase 2 — NLP & Transformers
| Topic | Doc |
|---|---|
| Tokenization (BPE / WordPiece) | ✅ [phase-2/00-tokenization.md](phase-2/00-tokenization.md) |
| Embeddings | ✅ [phase-2/01-embeddings.md](phase-2/01-embeddings.md) |
| The Transformer & self-attention | ✅ [phase-2/02-transformer-and-attention.md](phase-2/02-transformer-and-attention.md) |
| Building a GPT (nanoGPT) | ✅ [phase-2/03-building-gpt-nanogpt.md](phase-2/03-building-gpt-nanogpt.md) |
| Decoding: temperature, top-k, top-p | ✅ [phase-2/04-decoding-strategies.md](phase-2/04-decoding-strategies.md) |

## Phase 3 — LLM APIs & Prompting
| Topic | Doc |
|---|---|
| LLM APIs (roles, tokens, streaming, cost) | ✅ [phase-3/00-llm-apis.md](phase-3/00-llm-apis.md) |
| Prompt engineering | ✅ [phase-3/01-prompt-engineering.md](phase-3/01-prompt-engineering.md) |
| Local models & quantization (Ollama, GGUF) | ✅ [phase-3/02-local-models-and-quantization.md](phase-3/02-local-models-and-quantization.md) |

## Phase 4 — Fine-tuning
| Topic | Doc |
|---|---|
| Fine-tune vs RAG (when to use which) | ✅ [phase-4/00-finetune-vs-rag.md](phase-4/00-finetune-vs-rag.md) |
| Data prep & chat templates | ✅ [phase-4/01-data-prep-and-chat-templates.md](phase-4/01-data-prep-and-chat-templates.md) |
| LoRA / QLoRA / PEFT | ✅ [phase-4/02-lora-qlora-peft.md](phase-4/02-lora-qlora-peft.md) |
| DPO alignment | ✅ [phase-4/03-dpo-alignment.md](phase-4/03-dpo-alignment.md) |

## Phase 5 — RAG Fundamentals
| Topic | Doc |
|---|---|
| Why RAG; the ingest→retrieve→generate loop | ✅ [phase-5/00-why-rag-and-the-loop.md](phase-5/00-why-rag-and-the-loop.md) |
| Chunking strategies | ✅ [phase-5/01-chunking.md](phase-5/01-chunking.md) |
| Embeddings & vector stores (FAISS/Chroma) | ✅ [phase-5/02-embeddings-and-vector-stores.md](phase-5/02-embeddings-and-vector-stores.md) |

## Phase 6 — Advanced RAG
| Topic | Doc |
|---|---|
| Hybrid search & re-ranking | ✅ [phase-6/00-hybrid-search-and-reranking.md](phase-6/00-hybrid-search-and-reranking.md) |
| Query transformation (HyDE, multi-query) | ✅ [phase-6/01-query-transformation.md](phase-6/01-query-transformation.md) |
| Agentic RAG & GraphRAG | ✅ [phase-6/02-agentic-and-graph-rag.md](phase-6/02-agentic-and-graph-rag.md) |
| RAG evaluation (RAGAS) | ✅ [phase-6/03-rag-evaluation.md](phase-6/03-rag-evaluation.md) |

## Phase 7 — Production & LLMOps
| Topic | Doc |
|---|---|
| Serving (FastAPI, vLLM, KV-cache) | ✅ [phase-7/00-serving.md](phase-7/00-serving.md) |
| Optimization & caching | ✅ [phase-7/01-optimization-and-caching.md](phase-7/01-optimization-and-caching.md) |
| Observability & LLM-as-judge | ✅ [phase-7/02-observability.md](phase-7/02-observability.md) |
| Safety & guardrails | ✅ [phase-7/03-safety-and-guardrails.md](phase-7/03-safety-and-guardrails.md) |

## Phase 8 — Agents & Frontier
| Topic | Doc |
|---|---|
| Agents, tool use, ReAct, MCP | ✅ [phase-8/00-agents-tools-mcp.md](phase-8/00-agents-tools-mcp.md) |
| Advanced training (RLHF, GRPO, MoE) | ✅ [phase-8/01-advanced-training.md](phase-8/01-advanced-training.md) |
| Efficient inference internals | ✅ [phase-8/02-efficient-inference.md](phase-8/02-efficient-inference.md) |
