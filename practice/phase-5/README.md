# Phase 5 — RAG Fundamentals — Practice

One exercise per sub-topic. Read the linked doc, then implement the stub. Run with the project venv, e.g. `\.venv\Scripts\python.exe practice/phase-5/chunkers.py`.

| Exercise | Goal | Done when |
|---|---|---|
| [`chunkers.py`](chunkers.py) · [doc](../../docs/phase-5/01-chunking.md) | Implement and compare two chunkers — fixed-size with overlap, and a recursive splitter — on a real sample. | Printing consecutive fixed chunks shows the overlapping text repeated across the seam, and every recursive chunk is `<= max_len` while avoiding mid-sentence cuts wherever a sentence boundary was available. (Hint: measure length in characters or words to stay offline — no tokenizer needed.) |
| [`minimal_rag.py`](minimal_rag.py) · [doc](../../docs/phase-5/00-why-rag-and-the-loop.md) | Build the entire RAG loop by hand — no framework — over three hard-coded documents. | For a vacation question, the retrieved top-1 chunk is the vacation document (not the parking one), and the final printed prompt string visibly contains that chunk's text alongside the question. |
| [`vector_store.py`](vector_store.py) · [doc](../../docs/phase-5/02-embeddings-and-vector-stores.md) | Index a handful of documents in a vector store and run a ranked top-k similarity query. | For a query clearly about one document's topic, that document ranks **first** in the printed results, and each result shows a score that decreases down the ranking. (Hint: remember to embed query and documents with the *same* function.) |
