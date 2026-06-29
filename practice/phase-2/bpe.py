r"""Learn BPE by building it — merge frequent symbol pairs and tokenize an unseen word.

Practice for: ../../docs/phase-2/00-tokenization.md  (2.1 — Tokenization (BPE / WordPiece))
Read that doc's Practice Activity section, then implement below.

TASK
----
Start from a tiny corpus of word→frequency pairs (e.g. `low x5, lower x2, newest x6, widest x3`), split each word into characters with a boundary marker. Count every adjacent symbol pair across the corpus, merge the single most frequent pair into one symbol, and record the merge rule; repeat for `N` merges (try `N=10`). Then tokenize a new word like `slowest` by re-applying your learned merges in order, and print the resulting token list.

DONE WHEN
---------
Each merge round visibly lowers the total token count on the corpus, your saved merges contain pieces like `es`/`est`/`lo`, and `slowest` tokenizes into learned subwords (e.g. `s lo w est`) rather than bare characters.

STRETCH (optional)
------------------
Encode the same string with `tiktoken` (`pip install tiktoken`) and compare its token count to yours.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
