r"""Build a minimal tool-calling agent loop — no real LLM required.

Practice for: ../../docs/phase-8/00-agents-tools-mcp.md  (8.1 — Agents, Tool Use & MCP)
Read that doc's Practice Activity section, then implement below.

TASK
----
Define two Python tools, `calculator(expr)` and `current_time()`, then write a tiny mock "router" that reads a question string and decides which tool to call using simple rules (e.g. digits or math symbols → calculator, the word "time" → current_time). Run the chosen tool, feed its result back into the loop as an observation, and emit a final natural-language answer. The router stands in for the model's decision so no API key or GPU is needed.

DONE WHEN
---------
Asking "what is 12*9?" routes to `calculator`, the loop executes it, and the final answer contains `108`; asking "what time is it?" routes to `current_time` and returns a timestamp. Both paths flow through the same perceive → decide → act → observe loop.

STRETCH (optional)
------------------
Replace the mock router with a real tool-calling model so the model — not your `if`/`else` rules — chooses the tool, keeping the same tool functions and loop.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
