r"""Put a function behind an HTTP API with both a JSON endpoint and a streaming endpoint.

Practice for: ../../docs/phase-7/00-serving.md  (7.1 — Serving & APIs)
Read that doc's Practice Activity section, then implement below.

TASK
----
Wrap a simple function — an echo (`return f"You said: {question}"`) or your Phase 5 RAG pipeline — in a FastAPI app. Add a `POST /chat` that accepts `{"question": "..."}` and returns JSON like `{"answer": "..."}`. Then add a streaming endpoint that yields the answer token-by-token (split on spaces, `yield` each chunk with a tiny `sleep`) as a `StreamingResponse`. Run it with `uvicorn` and exercise both from `curl` or the auto-generated `/docs` page.

DONE WHEN
---------
`POST /chat` returns valid JSON for a question, and hitting the streaming endpoint visibly delivers the response in chunks rather than all at once. Hint: `pip install fastapi uvicorn`; the streaming handler returns `StreamingResponse(gen(), media_type="text/event-stream")`.

STRETCH (optional)
------------------
Add a Pydantic request model that rejects an empty or over-long question with a 422 before any work runs.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
