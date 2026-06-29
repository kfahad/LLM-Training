r"""Add structured logging to a mock request handler, then summarize the logs into latency and cost stats.

Practice for: ../../docs/phase-7/02-observability.md  (7.3 — Observability & Evaluation in Prod)
Read that doc's Practice Activity section, then implement below.

TASK
----
Write a `handle(question)` that calls a mock LLM and appends one JSON object per request to a `.jsonl` file, capturing `input`, `output`, `latency_ms`, `prompt_tokens`, and `completion_tokens` (token counts can be a rough `len(text.split())`). Run it over a handful of questions so the file accumulates. Then write a separate summarizer that reads every line and prints p50 and p95 latency plus total cost (tokens times a made-up per-token price).

DONE WHEN
---------
The `.jsonl` keeps growing across multiple runs (append, not overwrite), and the summarizer computes p50/p95 latency and total cost over all logged requests. Hint: one JSON object per line via `json.dumps(record)` + `"/n"`; for p95 sort the latencies and index at `int(0.95 * len(values))`.

STRETCH (optional)
------------------
Add a `model` field, then have the summarizer break the stats down per model.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
