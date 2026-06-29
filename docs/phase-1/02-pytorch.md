# 1.3 — PyTorch

PyTorch is the industry-standard library for building and training neural nets. It
gives you three things you built by hand in micrograd, but fast and on a GPU:
**tensors**, **autograd**, and **building blocks** (`nn.Module`, optimizers).

---

## Tensors — numpy arrays that can use a GPU
A tensor is an n-dimensional array (like numpy) with two superpowers: it runs on
**GPU** and it **tracks gradients**.
```python
import torch

x = torch.tensor([1.0, 2.0, 3.0])
x.shape                       # torch.Size([3])
x + 1, x * 2, x @ x           # same ops as numpy
torch.from_numpy(np_array)    # convert from numpy
x.numpy()                     # convert back
```

### Moving to GPU
```python
device = "cuda" if torch.cuda.is_available() else "cpu"
x = x.to(device)              # computation now runs on the GPU
model = model.to(device)      # model AND data must be on the SAME device
```
On your machine that'll be `cpu`; on **Google Colab** (Phase 0 setup) you get a
free `cuda` GPU — that's what Colab is for.

---

## Autograd — backprop for free
Set `requires_grad=True` and PyTorch builds the computation graph and does the
backward pass automatically (the micrograd idea, industrialized):
```python
w = torch.tensor([2.0], requires_grad=True)
loss = (w * 3 - 1) ** 2
loss.backward()        # computes ∂loss/∂w
w.grad                 # the gradient — no hand-derived calculus needed
```

---

## nn.Module — the way you define models
Subclass `nn.Module`; define layers in `__init__`, the forward pass in `forward`:
```python
import torch.nn as nn

class Classifier(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),   # the W@x + b you built by hand
            nn.ReLU(),                    # activation
            nn.Linear(hidden, out_dim),
        )
    def forward(self, x):
        return self.net(x)

model = Classifier(784, 128, 10)   # e.g. MNIST: 28*28 in, 10 classes out
```

---

## The canonical training loop
The micrograd loop, in PyTorch idiom — **memorize this shape**, you'll write it for
every model including fine-tuning:
```python
loss_fn   = nn.CrossEntropyLoss()                  # Phase 0.3b loss
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(epochs):
    for xb, yb in train_loader:                    # batches of data
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()    # 1. clear old gradients (they accumulate!)
        preds = model(xb)        # 2. FORWARD
        loss  = loss_fn(preds, yb)  # 3. LOSS
        loss.backward()          # 4. BACKWARD (autograd)
        optimizer.step()         # 5. UPDATE weights
```

### Optimizers
The thing that applies the gradient-descent step. **Adam** is the sensible default
(adapts the step size per-weight); plain **SGD** is the textbook version. The
`lr` (learning rate) is your most-tuned knob — see
[Phase 0.3c](../phase-0/04-calculus-and-gradients.md).

### Train vs eval mode
```python
model.train()                    # enables dropout/batchnorm — use while training
model.eval()                     # disables them — use for validation/inference
with torch.no_grad():            # skip gradient tracking → faster, less memory
    preds = model(x_test)
```

## Why it matters for LLMs/RAG
**Everything** downstream is PyTorch: Hugging Face `transformers` models are
`nn.Module`s, fine-tuning (Phase 4) runs this exact training loop, and nanoGPT
(Phase 2) is built from `nn.Linear` + attention. Master this loop now and the rest
of the course is variations on it.

## Common mistakes
- **Forgetting `optimizer.zero_grad()`** → gradients accumulate across steps and
  training goes haywire. (Same trap as micrograd.)
- **Device mismatch** → "Expected all tensors on the same device" — move *both*
  model and data with `.to(device)`.
- **Forgetting `model.eval()` / `torch.no_grad()`** at inference → wrong results
  (dropout still on) and wasted memory.
- **Wrong loss for the task** — `CrossEntropyLoss` expects raw logits, not
  softmaxed probabilities; it applies softmax internally.

---

## 🛠️ Practice Activity
**Goal:** Build and train a real 2-layer MLP in PyTorch that learns XOR — the classic "needs a hidden layer" problem.

**Build it yourself:** Requires `pip install torch` (plus matplotlib). Put the 4 XOR points in tensors (`X = [[0,0],[0,1],[1,0],[1,1]]`, `y = [0,1,1,0]`). Define an `nn.Module` with `nn.Linear(2, hidden)` → a non-linear activation → `nn.Linear(hidden, 1)`. Train with the canonical loop (`zero_grad → forward → loss → backward → step`) for a few thousand epochs, appending each epoch's loss to a list. Finally plot the loss curve with matplotlib and print the model's prediction for all 4 inputs next to the true labels.

**Where:** `practice/phase-1/xor_mlp.py` (do NOT create the file — the learner will).

**Done when:** All 4 predictions, rounded to 0/1, match the XOR truth table, and your loss curve visibly decreases toward zero. (Hint: a hidden width of ~4–8 and `lr` around 0.1 with enough epochs is plenty; if it gets stuck at loss ≈ 0.25, re-run — it landed in a bad init.)

**Stretch (optional):** Delete the activation between the two layers and confirm it can no longer solve XOR — proof that non-linearity is what makes the hidden layer matter.

> Implement it yourself before looking at any reference — the struggle is the point.
