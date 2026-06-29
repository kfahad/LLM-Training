r"""Turn the *behavior-vs-knowledge* split into a tool you can run, not just a rule you nod at.

Practice for: ../../docs/phase-4/00-finetune-vs-rag.md  (4.1 — Fine-tuning vs RAG (when to use which))
Read that doc's Practice Activity section, then implement below.

TASK
----
Write a `recommend(scenario)` function that takes a short scenario string and returns one of `"fine-tune"`, `"RAG"`, or `"both"` plus a one-line justification. Drive it from a small checklist — does the need involve *fresh/changing/per-user facts* (→ RAG), *stable style/format/skill* (→ fine-tune), or both? Then run it on 5 hard-coded scenarios, e.g. `"answer questions over our changing internal wiki"`, `"always reply in our brand's terse style"`, `"emit valid JSON and cite the policy it quotes"`. Print the scenario, the verdict, and the reason for each.

DONE WHEN
---------
All 5 scenarios print a verdict whose one-line justification you can defend out loud, and at least one lands on `"both"` for the right reason (a behavior need *and* a knowledge need in the same scenario).

STRETCH (optional)
------------------
Add a `"prompt-engineering"` verdict for scenarios a good system prompt plus a couple of examples would solve, and make `recommend` reach for it before the heavier options.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
