r"""Write an input guardrail that flags prompt injection and a Pydantic output validator that enforces a schema.

Practice for: ../../docs/phase-7/03-safety-and-guardrails.md  (7.4 — Safety & Guardrails)
Read that doc's Practice Activity section, then implement below.

TASK
----
Write an `is_injection(text)` guard that flags known patterns ("ignore previous instructions", "reveal your system prompt", "admin mode", and a few paraphrases). Then define a Pydantic model for the expected response shape (e.g. `{"answer": str, "confidence": float}`) and a `validate(raw)` that rejects output not matching it. Run both over a list of benign strings, malicious strings, and a couple of malformed JSON outputs, printing pass/flag/reject for each.

DONE WHEN
---------
Every injection attempt is flagged, benign inputs pass cleanly, and malformed or schema-violating output is rejected rather than silently accepted. Hint: lowercase before substring matching; use `Model.model_validate_json(raw)` inside a `try/except ValidationError`.

STRETCH (optional)
------------------
Make the validator *fail closed* — on rejection, return a safe default verdict instead of raising, and log the rejection.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
