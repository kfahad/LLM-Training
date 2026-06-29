# Phase 4 — Fine-tuning — Practice

One exercise per sub-topic. Read the linked doc, then implement the stub. Run with the project venv, e.g. `\.venv\Scripts\python.exe practice/phase-4/count_params.py`.

| Exercise | Goal | Done when |
|---|---|---|
| [`count_params.py`](count_params.py) · [doc](../../docs/phase-4/02-lora-qlora-peft.md) | *See* the PEFT promise with your own eyes — count how few parameters a LoRA adapter actually trains. | You can report a number like "trainable: ~0.X% of params" and your hand-computed percentage matches `print_trainable_parameters()`. |
| [`pref_data.py`](pref_data.py) · [doc](../../docs/phase-4/03-dpo-alignment.md) | Author a real preference dataset in the exact triple format `DPOTrainer` expects — and prove it's well-formed. | All 8 triples pass `validate`, and for each you can name the axis on which `chosen` beats `rejected` (it's a soft preference, not a correctness fix). |
| [`recommend.py`](recommend.py) · [doc](../../docs/phase-4/00-finetune-vs-rag.md) | Turn the *behavior-vs-knowledge* split into a tool you can run, not just a rule you nod at. | All 5 scenarios print a verdict whose one-line justification you can defend out loud, and at least one lands on `"both"` for the right reason (a behavior need *and* a knowledge need in the same scenario). |
| [`to_jsonl.py`](to_jsonl.py) · [doc](../../docs/phase-4/01-data-prep-and-chat-templates.md) | Build the boring middle of the SFT pipeline — convert raw pairs into clean chat-format JSONL and prove it's valid. | Your 5 pairs round-trip to JSONL and all pass `validate`, while the deliberately malformed record fails with a message naming what's wrong. No GPU or downloads needed. |
