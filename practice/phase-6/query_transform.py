r"""Show that reshaping the query retrieves a relevant doc the raw query misses.

Practice for: ../../docs/phase-6/01-query-transformation.md  (6.2 — Query Transformation)
Read that doc's Practice Activity section, then implement below.

TASK
----
Reuse your Phase 5 mini-RAG retriever and pick one short, awkwardly-phrased query whose answer lives in a doc that uses different vocabulary. Implement **multi-query** (generate 3 paraphrases — mock the LLM with a hard-coded list of variants so you need no API key) and **HyDE** (write one hypothetical answer paragraph, embed *that* instead of the question, and search with it). Retrieve top-k for the raw query, for each multi-query variant, and for the HyDE probe, then union and de-dup the results. Print the relevant doc ids found by each method.

DONE WHEN
---------
You report recall for the raw query vs the transformed union, and at least one transformation (multi-query or HyDE) retrieves a relevant doc the raw query did not.

STRETCH (optional)
------------------
Swap the hard-coded paraphrases for a real LLM call and compare against your mocked variants.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
