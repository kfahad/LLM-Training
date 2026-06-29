r"""Build the entire RAG loop by hand — no framework — over three hard-coded documents.

Practice for: ../../docs/phase-5/00-why-rag-and-the-loop.md  (5.1 — Why RAG & The Core Loop)
Read that doc's Practice Activity section, then implement below.

TASK
----
Hard-code three short, distinct documents (e.g. one about vacation policy, one about expense reports, one about parking). Embed each with a bag-of-words vectorizer (a dict/count vector over the shared vocabulary is fine), embed a query like "how many vacation days do I get?", and reuse your Phase 0 `cosine_similarity` to retrieve the top-1 closest document. Finally assemble an augmented prompt *string* that pastes the retrieved chunk into a template ("Answer using ONLY the context... Context: {chunk} Question: {query}") and print it.

DONE WHEN
---------
For a vacation question, the retrieved top-1 chunk is the vacation document (not the parking one), and the final printed prompt string visibly contains that chunk's text alongside the question.

STRETCH (optional)
------------------
Send the assembled prompt to a real model and confirm the answer only uses the supplied context (and says "I don't know" when you query an unrelated topic).

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
