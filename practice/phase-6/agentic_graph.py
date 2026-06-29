r"""Make retrieval a *decision*, and answer a multi-hop question by hopping.

Practice for: ../../docs/phase-6/02-agentic-and-graph-rag.md  (6.3 — Agentic RAG & GraphRAG)
Read that doc's Practice Activity section, then implement below.

TASK
----
Build a toy agentic retriever — a loop that inspects the question and decides whether to call a `search()` tool (e.g. retrieve only if the question mentions an entity it doesn't already know; skip retrieval for a trivial task like "rewrite this sentence to be friendlier"). Separately, build a tiny knowledge graph as a `dict` of `entity → facts/edges` (e.g. `author → wrote module`, `module → owned_by team`, `team → managed_by person`) and answer a 2-hop question by chaining lookups across edges. Print the agent's decision (retrieve vs skip) for two questions and the chained answer for the multi-hop one.

DONE WHEN
---------
The agent skips retrieval for the trivial question and calls `search()` for the entity one, AND the graph correctly answers a 2-hop question (e.g. "Who manages the person who wrote the auth module?") by chaining two lookups.

STRETCH (optional)
------------------
Cap the agent at N iterations and add a 3-hop question that forces an extra traversal.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
