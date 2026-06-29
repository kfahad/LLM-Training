r"""Build the boring middle of the SFT pipeline — convert raw pairs into clean chat-format JSONL and prove it's valid.

Practice for: ../../docs/phase-4/01-data-prep-and-chat-templates.md  (4.2 — Data Prep & Chat Templates)
Read that doc's Practice Activity section, then implement below.

TASK
----
Write a `to_chat_record(pair, system)` converter that turns a raw `{"question": ..., "answer": ...}` dict into the chat `{"messages": [...]}` shape with `system`/`user`/`assistant` roles, then dump a list of 5 sample pairs to a `.jsonl` file (one JSON object per line). Then write a `validate(record)` function that checks every record has all three roles in order and non-empty `content` on each, returning a clear error for anything malformed. Run the validator over your 5 records plus one deliberately broken record (e.g. empty assistant answer or a missing `user` turn) and confirm it flags exactly the bad one.

DONE WHEN
---------
Your 5 pairs round-trip to JSONL and all pass `validate`, while the deliberately malformed record fails with a message naming what's wrong. No GPU or downloads needed.

STRETCH (optional)
------------------
Add a dedup pass that drops records whose lowercased assistant `content` is a duplicate, and report how many were kept vs dropped.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
