# Phase 6 — Advanced RAG — Practice

One exercise per sub-topic. Read the linked doc, then implement the stub. Run with the project venv, e.g. `\.venv\Scripts\python.exe practice/phase-6/agentic_graph.py`.

| Exercise | Goal | Done when |
|---|---|---|
| [`agentic_graph.py`](agentic_graph.py) · [doc](../../docs/phase-6/02-agentic-and-graph-rag.md) | Make retrieval a *decision*, and answer a multi-hop question by hopping. | The agent skips retrieval for the trivial question and calls `search()` for the entity one, AND the graph correctly answers a 2-hop question (e.g. "Who manages the person who wrote the auth module?") by chaining two lookups. |
| [`eval_recall.py`](eval_recall.py) · [doc](../../docs/phase-6/03-rag-evaluation.md) | Put a real number on your retriever, then move it on purpose. | You report a single recall figure before the change and after it (e.g. `recall 0.60 → 0.80`), changing exactly one variable between runs. |
| [`hybrid_rrf.py`](hybrid_rrf.py) · [doc](../../docs/phase-6/00-hybrid-search-and-reranking.md) | Prove that fusing keyword and vector search beats either one alone. | Your printout shows the hybrid top-3 surfacing at least one doc that pure vector OR pure keyword ranked outside its own top-3 — and you can point to the RRF math that floated it up. |
| [`query_transform.py`](query_transform.py) · [doc](../../docs/phase-6/01-query-transformation.md) | Show that reshaping the query retrieves a relevant doc the raw query misses. | You report recall for the raw query vs the transformed union, and at least one transformation (multi-query or HyDE) retrieves a relevant doc the raw query did not. |
