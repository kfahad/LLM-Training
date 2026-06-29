r"""Author a real preference dataset in the exact triple format `DPOTrainer` expects — and prove it's well-formed.

Practice for: ../../docs/phase-4/03-dpo-alignment.md  (4.4 — DPO & Alignment)
Read that doc's Practice Activity section, then implement below.

TASK
----
Hand-write 8 `{"prompt", "chosen", "rejected"}` triples where `chosen` is genuinely the *more preferred* answer to the same prompt (clearer, better-toned, better-formatted) — not just `rejected` being factually wrong. Save them as a list (or JSONL). Then write a `validate(triple)` function that checks all three keys exist, each value is a non-empty string, and `chosen != rejected`, and run it across all 8. Make the differences turn on *preference axes* (verbosity, tone, format), echoing the hash-function example in this doc.

DONE WHEN
---------
All 8 triples pass `validate`, and for each you can name the axis on which `chosen` beats `rejected` (it's a soft preference, not a correctness fix).

STRETCH (optional)
------------------
On Colab, feed this dataset to `trl`'s `DPOTrainer` (with a LoRA model and `beta=0.1`) for a few steps and confirm the run starts without schema errors.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
