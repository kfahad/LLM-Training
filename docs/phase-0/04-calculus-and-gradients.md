# 0.3c — Calculus & Gradients (just the intuition)

You will **never** derive calculus by hand in this course — PyTorch does it for
you (autograd). But you must understand *what* a gradient is and *why* we follow
it, because that one idea is how every model learns.

---

## Derivative = slope
The derivative of a function at a point is its **slope** there: if I nudge the
input a little, how much does the output change, and in which direction?
- Positive slope → output goes up as input goes up.
- Zero slope → flat → a minimum or maximum (this is where we want to end up).

---

## Gradient = slope in many directions
A model has millions of parameters (weights). The **gradient** is just the
collection of slopes — one per parameter — telling you, for each weight, which
way to nudge it to change the loss. It's a vector pointing in the direction of
**steepest increase** of the loss.

---

## Gradient descent — the learning algorithm
We want to **minimize** the loss, so we step in the **opposite** direction of the
gradient. Repeat millions of times:

```
for each batch of data:
    loss      = how wrong the model is now      (cross-entropy, Phase 0.3b)
    gradient  = ∂loss/∂weights                  (autograd computes this)
    weights   = weights - learning_rate * gradient   # step downhill
```

### The hiking analogy
You're on a foggy hill (the loss surface) and want the lowest valley. You can't
see far, but you can feel the slope under your feet (the gradient). Take a small
step downhill, re-check the slope, step again. The **learning rate** is your step
size:
- Too small → you crawl, training takes forever.
- Too large → you overshoot the valley and bounce around (loss diverges / NaN).

That trade-off is why "learning rate" is the hyperparameter you'll tune most.

---

## Backpropagation (one line)
**Backprop** is the efficient algorithm that computes the gradient for *every*
weight in a deep network using the chain rule, working backward from the loss.
You'll build it by hand exactly once — Karpathy's **micrograd**, Phase 1 — and
then let PyTorch do it forever after:

```python
loss.backward()        # PyTorch fills in every .grad via backprop
optimizer.step()       # nudges every weight downhill
```

## Why it matters for LLMs/RAG
Pretraining, fine-tuning, LoRA, DPO — *every* form of "training" in this course is
gradient descent minimizing some loss. When you see a loss curve going down,
you're watching this loop work. When it spikes to NaN, your learning rate was too
high. This intuition makes Phase 1 and 4 click.

## Common mistakes
- **Confusing learning rate with epochs** — LR is step *size*; epochs are number
  of passes over the data.
- **Thinking you must do the calculus** — you don't; autograd handles it. Focus on
  the *intuition*: gradient points uphill, so step the other way.
- **Expecting smooth descent** — real loss curves are noisy and bumpy; the trend
  matters, not every wiggle.

---

## 🛠️ Practice Activity
**Goal:** Run gradient descent by hand on a function you can check, and feel what the learning rate does.

**Build it yourself:** Write a numerical gradient using finite differences — `grad(f, x) ≈ (f(x+h) - f(x-h)) / (2h)` with a tiny `h` like `1e-5` — for `f(x) = x**2`. Starting from `x = 10`, loop the update `x = x - lr * grad(f, x)`, printing `x` and the loss `f(x)` each step. Collect the losses and plot the loss curve.

**Where:** `practice/phase-0/gradient_descent.py` (do NOT create the file — the learner will).

**Done when:** With a sensible learning rate (e.g. 0.1) `x` converges near 0 and the loss curve decays toward 0 — and you can show that a too-large rate (e.g. 1.1) makes `x` blow up / the loss diverge.

**Stretch (optional):** Run three learning rates (too small, just right, too large) and plot all three loss curves on one chart.

> Implement it yourself before looking at any reference — the struggle is the point.
