# 8.2 — Advanced Training

> The base model learns to predict text. Everything that makes a model *useful*, *aligned*, *small enough to ship*, or *cheap to run* happens in the training techniques layered on top.

This doc gives the intuition (math kept light) behind the frontier training methods you'll hear about: RLHF and PPO, GRPO, knowledge distillation, mixture-of-experts, and long-context techniques. The goal is to know what each one buys you and when it matters.

## A quick map

Pretraining gives you a model that predicts the next token from a huge corpus. It is knowledgeable but not helpful — it will happily continue a prompt instead of answering it. The methods below shape that raw capability into something you'd actually deploy.

| Technique | Problem it solves | One-line intuition |
|---|---|---|
| RLHF / PPO | Model isn't aligned to human preference | Reward the outputs humans prefer |
| GRPO | RLHF is heavy and finicky | Simpler RL using groups of samples |
| Distillation | Big model too costly to serve | Teach a small student to mimic a teacher |
| Mixture-of-experts | Want more capacity, same compute/token | Route each token to a few expert sub-networks |
| Long-context | Fixed window too small | Stretch the model to read more at once |

## RLHF and PPO (recap)

**RLHF — Reinforcement Learning from Human Feedback** — is the classic recipe for turning a knowledgeable base model into a helpful assistant. Three stages:

1. **Supervised fine-tuning (SFT).** Fine-tune on high-quality example responses so the model learns the assistant format.
2. **Reward model.** Collect human preference data — pairs of responses where a person picked the better one — and train a *reward model* to predict that preference as a score.
3. **RL optimization.** Use reinforcement learning to push the model toward outputs the reward model scores highly, while a penalty keeps it from drifting too far from the SFT model.

**PPO (Proximal Policy Optimization)** is the RL algorithm traditionally used in step 3. Its key idea is *proximal*: take improvement steps, but clip them so each update stays close to the previous policy. Big unconstrained jumps make RL unstable — the model can collapse into gibberish that games the reward. PPO trades some speed for that stability.

```text
prompt ─► model generates response ─► reward model scores it
                  ▲                              │
                  └──── PPO update (clipped) ◄───┘
            (+ KL penalty: "don't drift too far from SFT")
```

The trade-off: PPO works, but it needs a separate reward model *and* a value model in memory, plus careful tuning. That cost motivates the alternatives. For the preference-tuning side of this story — and the lighter-weight DPO approach that skips the reward model — see [DPO/RLHF](../phase-4/03-dpo-alignment.md).

## GRPO

**GRPO (Group Relative Policy Optimization)** is a more recent RL method designed to be simpler and cheaper than PPO. The trick is in how it estimates whether an output was "good."

PPO trains a separate value model to predict a baseline score. GRPO drops that. Instead, for each prompt it samples a *group* of responses, scores them all, and uses the group's average as the baseline. An output is reinforced if it beats its peers and discouraged if it falls below them.

```text
prompt ─► sample 8 responses ─► score each
          baseline = average score of the group
          reward each response by how far it beats the average
```

Why it matters: no value model means less memory and fewer moving parts, and the group-relative signal is naturally well-scaled. GRPO became prominent in training strong *reasoning* models, where you can score outputs cheaply — e.g. a math answer is either right or wrong — and let the model discover good reasoning chains through trial and error.

## Knowledge distillation

A frontier model may be huge and expensive to serve. **Distillation** transfers its behavior into a much smaller **student** model.

The intuition: instead of training the student only on hard labels ("the answer is B"), train it to match the **teacher's full output distribution** ("70% B, 20% D, 10% A"). Those soft probabilities carry far more information — they encode *how confident* the teacher is and *which wrong answers are plausible* — so the student learns more per example than it could from the bare label alone.

```text
teacher (large)  ─►  soft predictions  ─►  student (small) learns to match
input ───────────────────────────────────►  student
```

The payoff is a smaller, faster, cheaper model that keeps much of the teacher's quality. Most small "fast" models you see in production are distilled from larger siblings. Distillation pairs naturally with [quantization](../phase-3/02-local-models-and-quantization.md): distill to shrink the architecture, quantize to shrink the numbers, and you get a model that runs on modest hardware.

## Mixture-of-experts (MoE)

A normal ("dense") model uses *every* parameter for *every* token. That's wasteful — most tokens don't need the whole network. **Mixture-of-experts (MoE)** replaces some dense layers with many parallel **expert** sub-networks plus a small **router** that picks a few experts per token.

```text
token ─► router ─► picks 2 of 16 experts ─► only those 2 run ─► combine
                   (the other 14 stay idle for this token)
```

The result is a model with a large *total* parameter count (lots of stored knowledge across the experts) but a small *active* count per token (only the chosen experts run). So you get more capacity at roughly the same compute-per-token as a much smaller dense model.

| | Dense model | MoE model |
|---|---|---|
| Parameters stored | All used per token | Many, but only a few active per token |
| Compute per token | Scales with total params | Scales with *active* params |
| Memory to load | Proportional to size | Must hold *all* experts in memory |

The catch: you still have to load every expert into memory even though most are idle, so MoE saves compute but not memory footprint. Routing also adds complexity and can become unbalanced if some experts get starved during training.

## Long-context techniques

The context window — how many tokens a model can read at once — is limited by how [attention](../phase-2/02-transformer-and-attention.md) scales (compute grows with sequence length) and by how positions are encoded. Extending it is a real engineering effort, not a free dial. At a high level the levers are:

- **Better positional encoding.** Schemes like rotary positions can be *interpolated* or *scaled* to cover lengths the model never saw in training, so it generalizes past its original window.
- **Cheaper attention.** Sparse or windowed attention patterns avoid computing every token-pair interaction, cutting the cost that otherwise grows quadratically with length.
- **Continued training on long documents.** A window stretched on paper still needs training on genuinely long inputs, or the model uses the extra room poorly.

Bigger windows are not automatically better. Models often attend unevenly across a long context (the "lost in the middle" effect), so for retrieval tasks, feeding *fewer, well-chosen* chunks usually beats dumping everything in — a point that connects directly to RAG design.

## Why it matters for LLMs/RAG

These methods decide the model you actually build on. Alignment (RLHF/GRPO) determines whether it follows instructions and refuses appropriately. Distillation and MoE determine whether you can afford to serve it at scale. Long-context techniques set how much retrieved material you can stuff into a prompt — which directly shapes RAG: a 200K window changes your chunking and retrieval strategy versus an 8K one. You won't train these from scratch, but knowing what each buys you is how you pick the right model and explain its behavior and cost.

## Common mistakes

- **Thinking RLHF adds knowledge.** It shapes *behavior and preference*, not facts. The knowledge came from pretraining; alignment just steers how it's expressed.
- **Confusing MoE total vs active params.** A "400B MoE" may only run ~30B per token — fast to compute, but you still need memory for all 400B. Don't quote total params as if they were the compute cost.
- **Assuming a bigger context window is strictly better.** Models attend unevenly over long inputs; more tokens can mean more distraction. Retrieve precisely instead of padding the prompt.
- **Treating distillation as lossless.** The student is smaller for a reason — it trades some quality for speed and cost. Measure the gap on your task before shipping.
- **Reward hacking.** An RL'd model optimizes the reward *model*, not your true goal. If the reward is flawed, the model will exploit it (verbose, sycophantic, or confidently wrong outputs) — which is exactly what the KL penalty and good preference data guard against.

---

## 🛠️ Practice Activity
**Goal:** Build a toy reward model and use it to rank candidate responses, mirroring what RLHF/DPO optimize.

**Build it yourself:** Write a heuristic `reward(response)` function that returns a numeric score: reward conciseness (e.g. higher score for shorter length), add points if a required keyword is present, and subtract points for any banned word. Score a list of 5 candidate responses to one prompt, then sort them to pick the best. Print each response with its score so you can see *why* one wins.

**Where:** `practice/phase-8/reward_ranking.py` (do NOT create the file — the learner will).

**Done when:** The ranking matches your own intuition of "best" for your 5 candidates, the top pick contains the keyword and no banned words, and you can explain in a sentence how this score maps to the reward model that RL optimization (or DPO's preference signal) pushes the policy toward.

**Stretch (optional):** Turn the scores into pairwise preferences (for every pair, which response wins?) and verify your ranking is consistent — the same preference data a DPO/reward-model trainer would consume.

> Implement it yourself before looking at any reference — the struggle is the point.
