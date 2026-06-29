r"""Simulate speculative decoding and measure the speedup over one-token-at-a-time generation.

Practice for: ../../docs/phase-8/02-efficient-inference.md  (8.3 — Efficient Inference)
Read that doc's Practice Activity section, then implement below.

TASK
----
Write a cheap `draft(context, k)` that proposes the next `k` tokens and a `verify(context)` "target" that returns the one true next token (use two simple generators where the draft is sometimes wrong). For each round, compare the draft's proposals against the verifier and accept the longest matching prefix; on the first mismatch, take the verifier's correction and restart drafting from there. Count verifier (target) calls used by speculative decoding versus generating the same sequence one token at a time.

DONE WHEN
---------
You generate a fixed target sequence both ways, report a speedup factor (baseline target-calls ÷ speculative target-calls), and a rejected draft token is handled correctly — accepted tokens before it are kept, the verifier's corrected token replaces the rejection, and the final sequence is identical to the one-at-a-time output.

STRETCH (optional)
------------------
Sweep the draft length `k` and the draft's accuracy and plot how acceptance rate drives the speedup — showing why a good draft model matters.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
