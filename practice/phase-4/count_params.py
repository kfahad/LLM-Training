r"""*See* the PEFT promise with your own eyes — count how few parameters a LoRA adapter actually trains.

Practice for: ../../docs/phase-4/02-lora-qlora-peft.md  (4.3 — LoRA / QLoRA / PEFT)
Read that doc's Practice Activity section, then implement below.

TASK
----
Locally (CPU is fine — no GPU, no keys), `pip install transformers peft`, load a *small* base model (e.g. `sshleifer/tiny-gpt2` or `distilgpt2`), wrap it with a `LoraConfig` via `get_peft_model`, and call `model.print_trainable_parameters()`. Then write a couple of lines that compute the trainable and total counts yourself by summing `p.numel()` over `model.parameters()` (split on `p.requires_grad`) and print the trainable percentage. In a comment, explain *why* it's tiny — only the low-rank `A`/`B` adapter matrices are trainable; the frozen base contributes nothing.

DONE WHEN
---------
You can report a number like "trainable: ~0.X% of params" and your hand-computed percentage matches `print_trainable_parameters()`.

STRETCH (optional)
------------------
On Colab, `pip install bitsandbytes` and run a real QLoRA fine-tune (4-bit base + `SFTTrainer`) on a tiny chat dataset for a few steps, then watch training loss drop.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
