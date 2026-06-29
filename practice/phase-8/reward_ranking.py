r"""Build a toy reward model and use it to rank candidate responses, mirroring what RLHF/DPO optimize.

Practice for: ../../docs/phase-8/01-advanced-training.md  (8.2 — Advanced Training)
Read that doc's Practice Activity section, then implement below.

TASK
----
Write a heuristic `reward(response)` function that returns a numeric score: reward conciseness (e.g. higher score for shorter length), add points if a required keyword is present, and subtract points for any banned word. Score a list of 5 candidate responses to one prompt, then sort them to pick the best. Print each response with its score so you can see *why* one wins.

DONE WHEN
---------
The ranking matches your own intuition of "best" for your 5 candidates, the top pick contains the keyword and no banned words, and you can explain in a sentence how this score maps to the reward model that RL optimization (or DPO's preference signal) pushes the policy toward.

STRETCH (optional)
------------------
Turn the scores into pairwise preferences (for every pair, which response wins?) and verify your ranking is consistent — the same preference data a DPO/reward-model trainer would consume.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
