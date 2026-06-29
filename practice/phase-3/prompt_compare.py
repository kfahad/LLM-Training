r"""Build a reusable prompt template, compare zero-shot vs few-shot on a small sentiment task, and validate a JSON answer.

Practice for: ../../docs/phase-3/01-prompt-engineering.md  (3.2 — Prompt Engineering)
Read that doc's Practice Activity section, then implement below.

TASK
----
Hard-code 5 deliberately tricky sentences (sarcasm, mixed sentiment, faint praise). Write a `build_prompt(sentence, examples=None)` template function that produces a zero-shot prompt when `examples` is empty and a few-shot prompt when you pass 2–3 labeled examples. Classify all 5 sentences both ways and print the two label sets side by side. Then change the instruction to demand `{"sentiment": "...", "confidence": 0.0}` JSON only, and validate each reply with `json.loads` (or a Pydantic model), counting how many parse cleanly.

DONE WHEN
---------
Few-shot labels are visibly more consistent/correct than zero-shot on the tricky cases, and every JSON reply parses and validates (or you catch and report the ones that don't).

STRETCH (optional)
------------------
Add a one-line auto-repair step that re-prompts once when a reply fails to parse, and report the recovery rate.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
