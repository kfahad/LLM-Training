# Phase 2 — NLP & Transformers — Practice

One exercise per sub-topic. Read the linked doc, then implement the stub. Run with the project venv, e.g. `\.venv\Scripts\python.exe practice/phase-2/attention.py`.

| Exercise | Goal | Done when |
|---|---|---|
| [`attention.py`](attention.py) · [doc](../../docs/phase-2/02-transformer-and-attention.md) | Implement scaled dot-product attention in numpy and prove the causal mask works. | Every row of the weight matrix sums to 1 (within floating-point tolerance), and in the masked version the weights are lower-triangular — all future positions are exactly 0. |
| [`bigram.py`](bigram.py) · [doc](../../docs/phase-2/03-building-gpt-nanogpt.md) | Build the data pipeline and train a character-level bigram language model in PyTorch. | Training loss falls noticeably from its random start (~`ln(vocab_size)`), and generated text reflects corpus character statistics (real letter pairs and spacing) rather than uniform noise. |
| [`bpe.py`](bpe.py) · [doc](../../docs/phase-2/00-tokenization.md) | Learn BPE by building it — merge frequent symbol pairs and tokenize an unseen word. | Each merge round visibly lowers the total token count on the corpus, your saved merges contain pieces like `es`/`est`/`lo`, and `slowest` tokenizes into learned subwords (e.g. `s lo w est`) rather than bare characters. |
| [`cooccurrence.py`](cooccurrence.py) · [doc](../../docs/phase-2/01-embeddings.md) | Build embeddings from scratch with a co-occurrence matrix and find a word's nearest neighbors. | For a query like `dog`, semantically related words (`cat`, `animal`) rank above unrelated ones (`bank`, `money`), confirming geometry captures meaning. |
| [`decoding.py`](decoding.py) · [doc](../../docs/phase-2/04-decoding-strategies.md) | Implement greedy, temperature, top-k, and top-p sampling and watch the chosen-token distribution change. | Greedy always returns the same token; raising temperature visibly widens the spread of chosen tokens; and top-k / top-p only ever pick tokens inside the allowed candidate set (everything else has zero count). |
