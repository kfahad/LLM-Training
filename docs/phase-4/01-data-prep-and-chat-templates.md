# 4.2 — Data Prep & Chat Templates

Fine-tuning is mostly a *data* job, not a *training* job. The training loop is a few lines; the dataset is where the wins and the disasters live. This doc covers what an instruction dataset looks like, how to clean and split it, and the one detail beginners always get wrong: the chat template.

## What an instruction dataset looks like

Supervised fine-tuning (SFT) teaches the model from `(prompt, ideal response)` pairs. There are two common shapes.

**1. The instruction/input/output format** (Alpaca-style), good for single-turn tasks:

```json
{
  "instruction": "Classify the sentiment as positive, negative, or neutral.",
  "input": "The delivery was late but the product is great.",
  "output": "neutral"
}
```

The `input` is optional — many examples are just an instruction and an output.

**2. The chat messages format**, which mirrors how the model is actually used and supports multi-turn:

```json
{
  "messages": [
    {"role": "system", "content": "You are a concise support assistant."},
    {"role": "user", "content": "How do I reset my password?"},
    {"role": "assistant", "content": "Go to Settings → Security → Reset password, then check your email for the link."}
  ]
}
```

The chat format is the modern default. It maps cleanly onto chat templates (below) and onto how you'll prompt the model in production. When in doubt, use it.

Datasets are usually stored as **JSONL** — one JSON object per line — so they stream without loading everything into memory:

```text
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

## Quality beats quantity

This is the single most important lesson in fine-tuning data. **A thousand clean, on-target, diverse examples beat fifty thousand noisy ones.** Models imitate their training data faithfully — including its mistakes. If 5% of your "ideal" answers are sloppy, the model learns to be sloppy 5% of the time.

What "quality" concretely means:

- **Correct outputs.** Every `assistant`/`output` field is genuinely the response you want, not "close enough."
- **Consistent format.** If you want JSON, *every* example is valid JSON with the same schema. Mixed formats teach the model to be inconsistent.
- **Diverse coverage.** Examples span the real range of inputs — edge cases, short and long, easy and hard — not 800 variations of the same question.
- **Right difficulty.** Include the tricky cases you actually care about, not only the easy ones.

A useful mindset: you are writing a *demonstration* of the behavior you want. Each row is a tiny lesson. Garbage lessons, garbage model.

## Cleaning and deduplication

Real datasets are messy. Before training, run a cleaning pass:

- **Drop empties and truncations** — rows with a missing output, or an answer cut off mid-sentence.
- **Deduplicate.** Exact duplicates over-weight some examples; *near*-duplicates (same question reworded) quietly do the same. Hash exact matches; use embeddings or fuzzy matching for near-dupes.
- **Strip leakage and PII** — boilerplate footers, API keys, customer personal data, anything you don't want the model to memorize and repeat.
- **Normalize whitespace and encoding** — stray ` `, smart quotes, double spaces.
- **Filter by length** — extremely long rows blow up memory; suspiciously short ones are often junk.

```python
import json

seen, clean = set(), []
for line in open("raw.jsonl", encoding="utf-8"):
    row = json.loads(line)
    out = row["messages"][-1]["content"].strip()
    key = out.lower()
    if not out or key in seen:          # empty or duplicate output
        continue
    seen.add(key)
    clean.append(row)

print(f"kept {len(clean)} rows")
```

Deduplication especially matters because of the train/val split next: if the same example lands in both sets, your validation score is inflated and you won't notice you're overfitting.

## Train/validation split

Always hold out a slice of data the model never trains on — typically 5–10% — to measure generalization. This is the same idea as the [train/test split](../phase-1/00-classic-ml.md) from classic ML: training loss tells you the model is memorizing; **validation** loss tells you whether it's actually learning the behavior.

```python
import random
random.seed(42)               # reproducible split
random.shuffle(clean)
n_val = max(1, len(clean) // 10)
val, train = clean[:n_val], clean[n_val:]
```

Watch the gap: if training loss keeps dropping while validation loss flattens or rises, you're [overfitting](../phase-1/00-classic-ml.md) — stop early or reduce epochs. (You'll see how the loop reads these batches in [the PyTorch training loop](../phase-1/02-pytorch.md).)

## What a chat template is

Here's the detail that breaks more fine-tunes than anything else. Models don't see your tidy `messages` list — they see a **flat string of tokens**. A *chat template* is the rule that turns the list into that string, inserting special tokens and role markers.

A made-up illustration:

```text
<|system|>
You are a concise support assistant.<|end|>
<|user|>
How do I reset my password?<|end|>
<|assistant|>
Go to Settings → Security → Reset password.<|end|>
```

Those `<|system|>`, `<|user|>`, `<|end|>` markers aren't decoration — they're **special tokens** the base model was pretrained to recognize as "a new turn starts here." During training and inference, the model uses them to know whose turn it is and where the assistant's answer begins.

## Why each model family has its own

Every base model family — Llama, Mistral, Qwen, Gemma, Phi — was trained with its *own* role markers and special tokens. Llama 3 uses `<|start_header_id|>...<|end_header_id|>`; ChatML-style models use `<|im_start|>`/`<|im_end|>`; others differ again. There is **no universal format**.

The rule is absolute: **your fine-tuning data must use the exact chat template the base model expects.** If you train a Llama base with Mistral's markers, the model sees tokens in unfamiliar positions, learns a muddled version of "turn structure," and underperforms or produces garbled role-switching at inference. This ties directly back to [tokenization and chat templates](../phase-2/00-tokenization.md) — the markers only work because they're tokens the model already knows.

The good news: you almost never hand-write the template. The tokenizer ships it, and the libraries apply it for you:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
prompt = tok.apply_chat_template(
    [{"role": "user", "content": "Hello!"}],
    tokenize=False,
    add_generation_prompt=True,   # appends the marker that says "assistant speaks now"
)
print(prompt)   # correctly-formatted string for THIS model
```

`apply_chat_template` reads the template baked into the tokenizer, so you get the right markers automatically — as long as you load the tokenizer for the *same* model you're fine-tuning. Mismatching the tokenizer and the base model is the classic silent bug.

## Putting it together

A clean SFT pipeline is: collect → clean → dedup → split → format with the model's chat template → train. The boring middle steps are where quality is won. Spend your time there, not on hyperparameters.

## Why it matters for LLMs/RAG

Fine-tuning quality is bounded by data quality — the model can only imitate what you show it, so clean, consistent, diverse demonstrations are the whole game. And the chat template is the hinge between your data and the model's pretrained structure: get it right and SFT transfers cleanly onto the base model's existing knowledge; get it wrong and you're teaching against the grain. In a RAG system the same templating discipline applies, because the retrieved context is injected into those very role markers — a mismatch corrupts grounding too.

## Common mistakes

- **Chasing quantity over quality.** Adding noisy rows lowers performance. Curate hard; fewer clean examples win.
- **Wrong chat template.** Using a different family's markers (or the wrong tokenizer) than the base model — the most common silent failure. Always load the tokenizer for the exact base model and call `apply_chat_template`.
- **No deduplication.** Near-duplicates over-weight examples and leak across the train/val split, inflating your scores.
- **No validation set.** Without held-out data you can't detect overfitting or know if anything improved.
- **Inconsistent output format.** Mixing JSON and prose in the "ideal" answers teaches the model to be inconsistent.
- **Leaking PII or boilerplate.** The model memorizes and repeats it. Scrub before training.
- **Forgetting `add_generation_prompt`.** Without the trailing assistant marker at inference, the model doesn't know it's its turn to speak.

---

## 🛠️ Practice Activity
**Goal:** Build the boring middle of the SFT pipeline — convert raw pairs into clean chat-format JSONL and prove it's valid.

**Build it yourself:** Write a `to_chat_record(pair, system)` converter that turns a raw `{"question": ..., "answer": ...}` dict into the chat `{"messages": [...]}` shape with `system`/`user`/`assistant` roles, then dump a list of 5 sample pairs to a `.jsonl` file (one JSON object per line). Then write a `validate(record)` function that checks every record has all three roles in order and non-empty `content` on each, returning a clear error for anything malformed. Run the validator over your 5 records plus one deliberately broken record (e.g. empty assistant answer or a missing `user` turn) and confirm it flags exactly the bad one.

**Where:** `practice/phase-4/to_jsonl.py` (do NOT create the file — the learner will).

**Done when:** Your 5 pairs round-trip to JSONL and all pass `validate`, while the deliberately malformed record fails with a message naming what's wrong. No GPU or downloads needed.

**Stretch (optional):** Add a dedup pass that drops records whose lowercased assistant `content` is a duplicate, and report how many were kept vs dropped.

> Implement it yourself before looking at any reference — the struggle is the point.
