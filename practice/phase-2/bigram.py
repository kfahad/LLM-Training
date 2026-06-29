r"""Build the data pipeline and train a character-level bigram language model in PyTorch.

Practice for: ../../docs/phase-2/03-building-gpt-nanogpt.md  (2.4 — Building a GPT From Scratch (nanoGPT))
Read that doc's Practice Activity section, then implement below.

TASK
----
Take a small text file (a few paragraphs or a public-domain snippet), build a char→int vocabulary, and encode the whole corpus into one long `LongTensor`. Make input/target tensors where the target is the input shifted by one. Define a bigram model (`nn.Embedding(vocab, vocab)` whose rows are the next-char logits), train it with `cross_entropy` and `AdamW` for a few thousand steps, then generate text by repeatedly sampling from the softmax of the last logits and appending. Requires `pip install torch`.

DONE WHEN
---------
Training loss falls noticeably from its random start (~`ln(vocab_size)`), and generated text reflects corpus character statistics (real letter pairs and spacing) rather than uniform noise.

STRETCH (optional)
------------------
Add a single self-attention head so a character can look back further than one step, and see if the loss drops.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
