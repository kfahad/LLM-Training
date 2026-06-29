# 1.2 — Neural Networks From Scratch (micrograd)

This is the single most clarifying build in the course. You'll implement a tiny
neural net in pure numpy/Python — forward pass, loss, **manual backprop**, gradient
descent — following Karpathy's **micrograd**. Once you've done it by hand, PyTorch's
autograd stops being magic.

---

## What a neural network actually is
A neural net is just a big **math function** with tunable knobs (weights). You feed
in numbers, it multiplies and adds and bends them, and out come predictions.
"Learning" = adjusting the knobs so predictions get better.

### The neuron
The atomic unit. One neuron does:
```
output = activation( w₁x₁ + w₂x₂ + … + b )
        = activation( w · x + b )      ← a dot product + bias, then a bend
```
- `w · x + b` is a weighted sum (linear) — see
  [dot product](../phase-0/02-linear-algebra.md).
- The **activation** adds non-linearity (the "bend").

---

## Activation functions — why non-linearity matters
Stack linear layers without activations and the whole thing collapses to *one*
linear layer — it can only draw straight lines. Activations let networks model
curves and complex patterns.

| Activation | Shape | Use |
|---|---|---|
| **ReLU** `max(0, x)` | flat then linear | default hidden layers (fast) |
| **Sigmoid** `1/(1+e⁻ˣ)` | S-curve, (0,1) | binary output probability |
| **Tanh** | S-curve, (−1,1) | older nets, RNNs |

---

## The MLP (multi-layer perceptron)
Stack neurons into **layers**, layers into a network:
```
input → [hidden layer] → [hidden layer] → output
```
Each layer is `output = activation(input @ W + b)` — a matrix multiply
([Phase 0.3a](../phase-0/02-linear-algebra.md)) plus a bias plus an activation.
Deeper/wider = more capacity (and more overfitting risk).

---

## The training loop (the heartbeat of all ML)
```
repeat many times:
    1. FORWARD   — run inputs through the net to get predictions
    2. LOSS      — measure error vs the true answers (MSE / cross-entropy)
    3. BACKWARD  — backprop: compute ∂loss/∂w for every weight
    4. UPDATE    — w = w - learning_rate * gradient   (gradient descent)
```
Steps 1–4 repeat for every batch, for many **epochs** (full passes over the data).

---

## Backpropagation — the heart of micrograd
Backprop = the **chain rule** applied mechanically backward through the network to
get the gradient of the loss w.r.t. every weight.

The mental model micrograd teaches: every number is a node in a **computation
graph** that remembers how it was made. To get gradients you walk the graph
backward, multiplying local derivatives (the chain rule):
```
if  c = a * b   then   ∂c/∂a = b   and   ∂c/∂b = a
if  e = c + d   then   ∂e/∂c = 1   and   ∂e/∂d = 1
```
Chain these and you can differentiate *any* expression automatically. That tiny
insight — implemented in ~150 lines — is the same idea scaled to GPT.

```python
# micrograd's whole API, conceptually:
loss = forward(x)     # builds the graph
loss.backward()       # walks it backward, fills every .grad
for p in parameters:
    p.data -= lr * p.grad   # gradient descent step
```

## Why it matters for LLMs/RAG
An LLM **is** a (gigantic) neural net trained with this exact loop:
forward → cross-entropy loss → backprop → update, over trillions of tokens.
Fine-tuning, LoRA, and DPO (Phase 4) are all just this loop with different data and
which-weights-move. Build it small once and the big version is just *more*.

## Common mistakes
- **Skipping the manual backprop** because PyTorch exists — don't. This build is
  where backprop finally clicks.
- **No activation functions** → your deep net is secretly one linear layer.
- **Forgetting to zero gradients** between steps (they accumulate) — a bug you'll
  hit again in PyTorch (`optimizer.zero_grad()`).
- **Learning rate too high** → loss explodes to NaN; too low → barely moves.

---

## 🛠️ Practice Activity
**Goal:** Do one full forward + manual-backprop + gradient-descent step for a single neuron, with zero autograd.

**Build it yourself:** In pure numpy, define a 2-input neuron with weights `w`, bias `b`, and a fixed input `x` and target `y`. Forward: compute `z = w·x + b` then `pred = sigmoid(z)`, and a squared-error loss `(pred − y)²`. Then derive and code the gradients ∂loss/∂w and ∂loss/∂b **by hand** using the chain rule (remember `sigmoid'(z) = sigmoid(z)·(1 − sigmoid(z))`). Take one step `w -= lr * grad_w` (and the same for `b`), recompute the loss, and print loss-before and loss-after.

**Where:** `practice/phase-1/single_neuron.py` (do NOT create the file — the learner will).

**Done when:** The loss after your single update is strictly less than the loss before it, and a comment states the chain-rule terms you multiplied to get ∂loss/∂w.

**Stretch (optional):** Loop the step 100 times and print the loss every 10 iterations — watch it march toward zero.

> Implement it yourself before looking at any reference — the struggle is the point.
