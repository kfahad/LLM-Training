# 4.4 — DPO & Alignment

> SFT teaches the model *what a good answer looks like*. Alignment teaches it *which of two good-looking answers people actually prefer*.

After [supervised fine-tuning](./01-data-prep-and-chat-templates.md), a model is competent but not yet *polished*. Alignment is the stage that closes the gap between "technically correct" and "the answer a human would pick." This doc explains the alignment idea, the RLHF approach it grew from, and **DPO** — the practical, simpler method you'll actually reach for.

## The alignment stage

Picture the typical training pipeline:

```text
Pretraining  →  SFT (instruction tuning)  →  Alignment (preference tuning)
  raw text       imitate good answers          prefer better answers
```

SFT works by **imitation**: show the model thousands of ideal `(prompt, answer)` pairs and it learns to copy that style. That gets you a helpful model. But imitation has a ceiling — it can only teach the model to reproduce demonstrated answers, not to *choose* between several plausible ones along fuzzy axes like helpfulness, honesty, tone, and safety.

Alignment uses a different signal: **comparisons**. Instead of "here is the right answer," you say "here are two answers — humans liked *this* one more." That comparative signal is easier for people to give reliably (judging is easier than authoring) and captures preferences that are hard to write down as a single gold answer.

## The RLHF idea (briefly)

The original recipe for this is **RLHF** — Reinforcement Learning from Human Feedback. It has three stages:

1. **Collect preferences.** Show humans a prompt with two model answers; they pick the better one. Repeat for many prompts.
2. **Train a reward model.** A separate model learns to predict that human preference — it outputs a scalar "how good is this answer" score.
3. **Optimize with RL.** Using an algorithm like PPO, fine-tune the language model to produce answers that score high under the reward model, while a penalty keeps it from drifting too far from the SFT model.

RLHF works — it's how the first wave of strong chat models were aligned — but it's **complex and fragile**:

- You train and maintain a **second model** (the reward model), which can be gamed ("reward hacking").
- The **RL loop is unstable** — sensitive to hyperparameters, easy to collapse, hard to debug.
- It needs more **compute and infrastructure** (multiple models in memory, a sampling loop).

For most teams, that's a lot of machinery. Enter DPO.

## DPO: preferences without the reward model

**DPO — Direct Preference Optimization** — gets you the benefit of RLHF without the reward model or the RL loop. The key realization: if you already have preference pairs, you can train the model *directly* on them with a plain supervised-style loss. No separate reward model, no PPO, no sampling loop.

```text
RLHF:  preferences → train reward model → RL-optimize against it   (3 moving parts)
DPO:   preferences → optimize the model directly                   (1 training run)
```

The intuition, math kept light: each training example is a prompt with a **chosen** answer and a **rejected** answer. DPO adjusts the model to make the *chosen* answer more likely and the *rejected* answer less likely — **relative to a frozen reference copy** of the starting (SFT) model. That reference is the anchor: it lets DPO increase the gap between chosen and rejected without letting the model wander off and forget everything it learned in SFT (the same "don't drift too far" safeguard RLHF enforced with its penalty, here baked straight into the loss).

That's the whole idea: *push chosen up, push rejected down, don't stray from where you started.* It runs as a single stable training job that looks and feels much like SFT — which is exactly why it has become the default alignment method for most fine-tuners.

A single knob worth knowing: **`beta`** controls how tightly the model is held to the reference. Low `beta` lets it move more aggressively toward the preferences; high `beta` keeps it conservative. Start around 0.1.

## What a preference dataset looks like

DPO data isn't single answers — it's **triples**: a prompt, a preferred response, and a dispreferred one.

```json
{
  "prompt": "Explain what a hash function is to a beginner.",
  "chosen": "A hash function turns any input into a short fixed-size string of characters. The same input always gives the same output, and even a tiny change to the input produces a completely different result.",
  "rejected": "A hash function is a cryptographic primitive that maps a domain to a fixed-length codomain via a deterministic one-way transformation exhibiting the avalanche property."
}
```

Both answers are *correct* — the difference is that `chosen` is clearer for the stated audience. That's the kind of soft preference SFT struggles to teach and DPO captures naturally.

Where do the pairs come from?

- **Human-labeled:** people rank two model outputs. Highest quality, slowest.
- **AI-labeled (RLAIF):** a strong model judges which answer is better. Cheaper and scalable, but inherits the judge's biases.
- **Heuristic:** the `chosen` is a known-good answer, the `rejected` is a deliberately worse one (off-format, verbose, a known failure mode).

As always, **quality and consistency** of the preference signal matter more than raw count.

## Training it

The `trl` library mirrors the SFT workflow you already know, so DPO slots into the same [PEFT/LoRA](./02-lora-qlora-peft.md) setup:

```python
from trl import DPOTrainer, DPOConfig

config = DPOConfig(
    beta=0.1,                 # how tightly to stay near the reference model
    learning_rate=5e-6,       # lower than SFT — alignment is a gentle nudge
    num_train_epochs=1,
)

trainer = DPOTrainer(
    model=model,              # your SFT-tuned model (LoRA is fine)
    args=config,
    train_dataset=pref_dataset,   # needs prompt / chosen / rejected
    processing_class=tokenizer,
)
trainer.train()
```

Note the **low learning rate** and **one epoch**: alignment is a light polish on top of a competent SFT model, not a from-scratch rebuild. Push too hard and you degrade the capabilities SFT gave you.

## When you'd bother

DPO is a *refinement* stage. Do it when:

- SFT already produced a solid, on-task model, and you want to **sharpen quality, tone, or safety** along subjective axes.
- You have (or can generate) **preference pairs** — judgments are cheaper to collect than perfect gold answers.
- The improvement you want is "pick the *better* of two decent answers," not "learn a new skill."

Skip it (for now) when SFT hasn't even landed the basic behavior — fix that first. Alignment can't rescue a model that doesn't yet do the task; it only refines one that already does. Prefer SFT to teach the *capability*, then DPO to tune the *preference*.

## Why it matters for LLMs/RAG

Alignment is what separates a model that produces technically-correct text from one that produces the answer a user actually wants — the difference between "works in a demo" and "people trust it." DPO made this stage accessible: it's a single stable training run on preference pairs instead of a brittle multi-model RL pipeline, so small teams can align models on a budget. In a RAG system, DPO is how you teach the generator the *soft* habits retrieval alone can't enforce — preferring grounded answers over confident guesses, citing sources, and admitting "the documents don't say" instead of hallucinating.

## Common mistakes

- **Aligning before SFT works.** DPO refines preferences; it can't teach a capability the model lacks. Get SFT solid first.
- **Reaching for full RLHF/PPO by default.** It's complex, unstable, and rarely worth it for most projects. Start with DPO.
- **Learning rate too high.** Alignment is a gentle nudge (~5e-6, one epoch). Aggressive training degrades the SFT capabilities you worked for.
- **Noisy or inconsistent preferences.** Contradictory `chosen`/`rejected` labels send mixed signals and the model learns nothing coherent. Curate carefully.
- **Chosen and rejected differ on the wrong axis.** If `rejected` is just *factually wrong* rather than *less preferred*, you're teaching correctness, not preference — often better handled in SFT or RAG.
- **Forgetting the reference model.** DPO needs the frozen reference to anchor against; without that "don't drift" pressure, the model can collapse or forget. The trainer handles it — don't disable it.

---

## 🛠️ Practice Activity
**Goal:** Author a real preference dataset in the exact triple format `DPOTrainer` expects — and prove it's well-formed.

**Build it yourself:** Hand-write 8 `{"prompt", "chosen", "rejected"}` triples where `chosen` is genuinely the *more preferred* answer to the same prompt (clearer, better-toned, better-formatted) — not just `rejected` being factually wrong. Save them as a list (or JSONL). Then write a `validate(triple)` function that checks all three keys exist, each value is a non-empty string, and `chosen != rejected`, and run it across all 8. Make the differences turn on *preference axes* (verbosity, tone, format), echoing the hash-function example in this doc.

**Where:** `practice/phase-4/pref_data.py` (do NOT create the file — the learner will).

**Done when:** All 8 triples pass `validate`, and for each you can name the axis on which `chosen` beats `rejected` (it's a soft preference, not a correctness fix).

**Stretch (optional):** On Colab, feed this dataset to `trl`'s `DPOTrainer` (with a LoRA model and `beta=0.1`) for a few steps and confirm the run starts without schema errors.

> Implement it yourself before looking at any reference — the struggle is the point.
