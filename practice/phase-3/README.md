# Phase 3 — LLM APIs & Prompting — Practice

One exercise per sub-topic. Read the linked doc, then implement the stub. Run with the project venv, e.g. `\.venv\Scripts\python.exe practice/phase-3/chat_history.py`.

| Exercise | Goal | Done when |
|---|---|---|
| [`chat_history.py`](chat_history.py) · [doc](../../docs/phase-3/00-llm-apis.md) | Build a multi-turn chat function that maintains conversation history, streams Claude's reply, and prints token usage. | The model correctly answers turn 3 using earlier context (proving history is resent), tokens stream incrementally rather than appearing all at once, and an input/output token count prints per turn. |
| [`ollama_throughput.py`](ollama_throughput.py) · [doc](../../docs/phase-3/02-local-models-and-quantization.md) | Run a small model fully offline with Ollama and measure its generation throughput in tokens/sec. | You get a coherent reply with no internet/API key involved and print a real tokens/sec figure (per prompt and averaged). |
| [`prompt_compare.py`](prompt_compare.py) · [doc](../../docs/phase-3/01-prompt-engineering.md) | Build a reusable prompt template, compare zero-shot vs few-shot on a small sentiment task, and validate a JSON answer. | Few-shot labels are visibly more consistent/correct than zero-shot on the tricky cases, and every JSON reply parses and validates (or you catch and report the ones that don't). |
