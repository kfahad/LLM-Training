r"""Put a real number on your retriever, then move it on purpose.

Practice for: ../../docs/phase-6/03-rag-evaluation.md  (6.4 — RAG Evaluation)
Read that doc's Practice Activity section, then implement below.

TASK
----
Write a 5-question golden set as a list of `(question, answer_doc_id)` pairs against your Phase 5 mini-RAG corpus. Run your Phase 5 retriever for each question and compute **context recall** = fraction of questions where the answer's doc id appears in the top-k results. Then change one knob — `k` (e.g. 3 → 5) or the chunk size — and re-run the *same* golden set. Print the recall number BEFORE and AFTER, plus which questions flipped.

DONE WHEN
---------
You report a single recall figure before the change and after it (e.g. `recall 0.60 → 0.80`), changing exactly one variable between runs.

STRETCH (optional)
------------------
Add a faithfulness check with RAGAS (or a mocked LLM-judge) on the generated answers and report it alongside recall.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
