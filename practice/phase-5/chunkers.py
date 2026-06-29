r"""Implement and compare two chunkers — fixed-size with overlap, and a recursive splitter — on a real sample.

Practice for: ../../docs/phase-5/01-chunking.md  (5.2 — Ingestion & Chunking)
Read that doc's Practice Activity section, then implement below.

TASK
----
Paste in (or load) a ~500-word sample text. Write `fixed_chunks(text, size, overlap)` that slices by a fixed length while repeating `overlap` units from the tail of each chunk at the head of the next. Then write `recursive_chunks(text, max_len)` that splits on paragraphs (`"/n/n"`) first, then sentences (`". "`) only when a piece still exceeds `max_len`. Run both on the sample and print, per chunker, the chunk count and each chunk's length.

DONE WHEN
---------
Printing consecutive fixed chunks shows the overlapping text repeated across the seam, and every recursive chunk is `<= max_len` while avoiding mid-sentence cuts wherever a sentence boundary was available. (Hint: measure length in characters or words to stay offline — no tokenizer needed.)

STRETCH (optional)
------------------
Add a small eval — three questions with a known "correct" source sentence — and report which chunker places that sentence in a single retrievable chunk more often.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
