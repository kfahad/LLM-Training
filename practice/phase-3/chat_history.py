r"""Build a multi-turn chat function that maintains conversation history, streams Claude's reply, and prints token usage.

Practice for: ../../docs/phase-3/00-llm-apis.md  (3.1 — LLM APIs)
Read that doc's Practice Activity section, then implement below.

TASK
----
Write `chat(history, user_text, client)` that appends the new `{"role": "user", ...}` message to a running `history` list, calls the model with the **full** history, streams the assistant tokens to the screen as they arrive, then appends the assistant reply back onto `history`. After each turn, print input/output token counts from the final message. Run it for at least 3 turns where turn 3 only makes sense if turns 1–2 were remembered (e.g. "My name is Sam." → "What's 2+2?" → "What's my name?").

DONE WHEN
---------
The model correctly answers turn 3 using earlier context (proving history is resent), tokens stream incrementally rather than appearing all at once, and an input/output token count prints per turn.

STRETCH (optional)
------------------
Add a `trim_history()` that windows old turns once total input tokens exceed a budget, and show the count dropping.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
