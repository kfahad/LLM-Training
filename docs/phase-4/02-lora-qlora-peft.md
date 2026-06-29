# 4.3 — LoRA / QLoRA / PEFT

> You do not need to retrain seven billion weights to teach a model a new trick. You need to train a few million.

This is the doc that makes fine-tuning *possible* on hardware you can actually rent. PEFT — Parameter-Efficient Fine-Tuning — is how a single consumer GPU fine-tunes models that would otherwise need a server rack. LoRA is the technique you'll use most; QLoRA is how you stretch it to big models.

## Why full fine-tuning is expensive

Full fine-tuning updates *every* weight in the model. The memory cost is brutal, and it's not just the weights:

| What you store | Rough size for a 7B model (mixed precision) |
|---|---|
| Model weights | ~14 GB |
| Gradients (one per weight) | ~14 GB |
| Optimizer states (Adam keeps 2 per weight) | ~28 GB |
| Activations (depends on batch/sequence) | several GB |

That's **50+ GB before activations** — well past a single 24 GB card, and that's only a 7B model. The optimizer states are the silent killer: Adam stores a running mean and variance *per trainable parameter*, so they dwarf the weights themselves. Train all the parameters and you pay this in full.

The insight that unlocks everything: **you rarely need to move every weight.** Adapting a pretrained model to a new task is a *small* change on top of a lot of existing capability.

## The PEFT idea

PEFT freezes the giant pretrained model and trains only a tiny set of new parameters bolted on top.

```text
[ frozen base model: 7,000,000,000 weights — never updated ]
                    +
[ tiny trainable adapter: ~10,000,000 weights — this is all you train ]
```

Because the base is frozen, you store **no gradients and no optimizer states for it** — and that optimizer-state line, the biggest one in the table above, nearly vanishes. You train maybe 0.1–1% of the parameters and get most of the quality of full fine-tuning, at a fraction of the memory.

LoRA is by far the most popular PEFT method, so let's look at how it actually works.

## LoRA: low-rank updates

LoRA (Low-Rank Adaptation) is built on a fact from [linear algebra](../phase-0/02-linear-algebra.md): a big change to a weight matrix can often be *approximated* by the product of two skinny matrices.

A weight matrix `W` might be `4096 × 4096` ≈ 16.7M numbers. Instead of learning a full-size update `ΔW` of that same size, LoRA learns it as a product of two low-rank matrices:

```text
ΔW = A · B

  A : 4096 × r      B : r × 4096       (r is the "rank", e.g. 8 or 16)

Output = W · x  +  (A · B) · x
         └frozen┘   └─ trainable ─┘
```

With `r = 8`, `A` has `4096 × 8` = 32,768 numbers and `B` has `8 × 4096` = 32,768 — about **65K trainable numbers instead of 16.7M**, a ~250× reduction *per matrix*. The frozen `W` does the heavy lifting; the small `A·B` term nudges it toward your task.

### Rank, intuitively

**Rank** is how much "room" the adapter has to express change. A rank-`r` update can only move the weights within an `r`-dimensional subspace.

- **Low rank (r = 4–8):** few parameters, fast, cheap, less expressive. Plenty for style, format, and narrow tasks.
- **Higher rank (r = 32–64):** more capacity to learn complex or broad behavior, more memory, more overfit risk on small data.

The surprising empirical result behind LoRA: the *useful* part of fine-tuning lives in a low-dimensional subspace, so small `r` captures most of the benefit. Start low; raise it only if the model can't fit the task.

## Key hyperparameters

| Hyperparameter | What it does | Typical |
|---|---|---|
| **rank `r`** | Capacity of the adapter (size of the subspace) | 8–32 |
| **`lora_alpha`** | Scaling applied to `A·B`; the effective strength is `alpha / r` | often 2× `r` (e.g. r=16, alpha=32) |
| **learning rate** | How fast adapters update — LoRA likes *higher* LRs than full FT | 1e-4 – 2e-4 |
| **epochs** | Passes over the data; too many overfits small sets fast | 1–3 |
| **`target_modules`** | Which weight matrices get adapters (attention projections, sometimes MLP) | `q_proj`, `v_proj`, … |
| **`lora_dropout`** | Regularization on the adapter | 0–0.1 |

A practical note on `alpha`: because the update is scaled by `alpha / r`, if you change `r` you often want to change `alpha` to keep the effective scale stable. Many recipes just set `alpha = 2 * r` and move on.

## QLoRA: big models on one GPU

LoRA shrinks the *trainable* parameters, but you still have to *hold the frozen base in memory*. A 70B model in 16-bit is ~140 GB — still impossible on one card. **QLoRA** fixes this by quantizing the frozen base to **4-bit**.

```text
Standard LoRA :  base in 16-bit  +  LoRA adapters in 16-bit
QLoRA         :  base in 4-bit   +  LoRA adapters in 16-bit
                 └ ~4× smaller ┘
```

The base weights are compressed to 4 bits (using a format like NF4), cutting their memory roughly 4×. The LoRA adapters stay in full precision and are still what you train. The magic is that **you're not training the quantized weights** — they're frozen — so the precision loss in the base barely hurts, while the trainable adapters stay sharp.

The payoff: QLoRA fits a 7B fine-tune comfortably on a 12–16 GB GPU, and brings 70B within reach of a single 48 GB card. It trades a little speed (de-quantizing on the fly) for a massive memory win. When something won't fit, reach for QLoRA.

## The Hugging Face stack

You don't implement any of this by hand. The standard toolkit:

| Library | Role |
|---|---|
| **transformers** | Loads models and tokenizers; the base everything builds on |
| **peft** | Implements LoRA/QLoRA — wraps a model with adapters |
| **trl** | High-level trainers (`SFTTrainer`, `DPOTrainer`) for the training loop |
| **bitsandbytes** | 4-bit/8-bit quantization — the engine behind QLoRA |
| **accelerate** | Device placement, mixed precision, multi-GPU plumbing |
| **Unsloth** | Optimized drop-in that makes LoRA/QLoRA ~2× faster and lighter |

These build on [the PyTorch training loop](../phase-1/02-pytorch.md) underneath — `trl` just hides the boilerplate.

## A LoRA config snippet

```python
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch

# QLoRA: load the base in 4-bit
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    quantization_config=bnb,
    device_map="auto",
)

# Attach LoRA adapters
lora = LoraConfig(
    r=16,
    lora_alpha=32,                 # effective scale = alpha / r = 2
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()
# e.g. "trainable: 6.8M || all: 8.0B || trainable%: 0.085"
```

That `0.085%` line is the whole point: you're training under a hundredth of a percent of the model. You'd then hand `model` to `trl`'s `SFTTrainer` with your [chat-templated dataset](./01-data-prep-and-chat-templates.md).

## Merging adapters and pushing to the Hub

After training you have a small adapter (often just a few hundred MB) separate from the base. Two ways to ship it:

- **Keep it separate.** Load the base, then load the adapter on top at inference. Lets you swap multiple adapters (one per task) over the *same* base in memory.
- **Merge it in.** Fold `A·B` back into `W` to get a single standalone model with no runtime adapter overhead — convenient for deployment and required by some serving stacks.

```python
merged = model.merge_and_unload()          # fold adapters into base weights
merged.save_pretrained("my-finetuned-model")

# share it
merged.push_to_hub("your-username/my-finetuned-model")
# or push just the lightweight adapter:
model.push_to_hub("your-username/my-lora-adapter")
```

Note: you generally **can't cleanly merge a 4-bit QLoRA adapter back into a 4-bit base** — you reload the base in 16-bit, merge, then (optionally) re-quantize for serving.

## Why it matters for LLMs/RAG

PEFT is what turns fine-tuning from a data-center activity into something you can do on a rented GPU for a few dollars — without it, customizing a modern LLM is out of reach for most teams. LoRA's small, swappable adapters also fit the real world neatly: one frozen base can host many task-specific adapters, so you serve several behaviors cheaply. In a RAG system you'll often LoRA-tune the generator to follow your output format and cite retrieved context reliably, while the base model and the retrieval layer stay untouched.

## Common mistakes

- **Reaching for full fine-tuning by default.** It's rarely necessary and usually won't fit. Start with LoRA/QLoRA.
- **Setting rank too high.** Big `r` burns memory and overfits small datasets without helping. Start at 8–16 and only raise it if the model underfits.
- **Ignoring `alpha`/`r` interaction.** The effective scale is `alpha / r`; change one without thinking about the other and your adapter is too weak or too strong.
- **Using full-FT learning rates.** LoRA wants higher LRs (~1e-4–2e-4); copying a full-FT LR (~1e-5) trains painfully slowly.
- **Too many epochs.** Small datasets overfit fast — 1–3 passes is usually plenty. Watch validation loss.
- **Trying to merge a 4-bit QLoRA adapter directly.** Reload the base in higher precision first, then merge.
- **Adapter/base tokenizer mismatch.** The adapter is tied to its exact base model and tokenizer; loading it on a different base produces garbage.

---

## 🛠️ Practice Activity
**Goal:** *See* the PEFT promise with your own eyes — count how few parameters a LoRA adapter actually trains.

**Build it yourself:** Locally (CPU is fine — no GPU, no keys), `pip install transformers peft`, load a *small* base model (e.g. `sshleifer/tiny-gpt2` or `distilgpt2`), wrap it with a `LoraConfig` via `get_peft_model`, and call `model.print_trainable_parameters()`. Then write a couple of lines that compute the trainable and total counts yourself by summing `p.numel()` over `model.parameters()` (split on `p.requires_grad`) and print the trainable percentage. In a comment, explain *why* it's tiny — only the low-rank `A`/`B` adapter matrices are trainable; the frozen base contributes nothing.

**Where:** `practice/phase-4/count_params.py` (do NOT create the file — the learner will).

**Done when:** You can report a number like "trainable: ~0.X% of params" and your hand-computed percentage matches `print_trainable_parameters()`.

**Stretch (optional):** On Colab, `pip install bitsandbytes` and run a real QLoRA fine-tune (4-bit base + `SFTTrainer`) on a tiny chat dataset for a few steps, then watch training loss drop.

> Implement it yourself before looking at any reference — the struggle is the point.
