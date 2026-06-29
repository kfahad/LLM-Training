# 2.1 — Tokenization (BPE / WordPiece)

Before a language model can do any math, your text has to become **numbers**. Tokenization is the bridge: it chops a string into small pieces ("tokens") and maps each piece to an integer ID.

> A model never sees the letter `a` or the word `cat`. It sees integers like `64` and `9246`, looks those up in a table, and works entirely with vectors from there on.

## Why text must become integer token IDs

Neural networks are functions over numbers. Matrix multiplications, [dot products](../phase-0/02-linear-algebra.md), and [softmax](../phase-0/03-probability.md) all need numeric inputs. So every model needs a fixed, finite **vocabulary**: a list of known tokens, each with a stable integer index.

The pipeline is always the same:

```text
"I love RAG"  --tokenize-->  ["I", " love", " RAG"]  --map-->  [40, 1842, 22779]
```

Those IDs are then used to look up rows in an [embedding matrix](01-embeddings.md), which is where the "meaning" lives.

## Characters vs words vs subwords

There are three obvious ways to split text, each with a problem:

| Unit | Vocab size | Sequence length | Main problem |
| --- | --- | --- | --- |
| Characters | Tiny (~100) | Very long | Model must relearn spelling; long sequences are expensive |
| Words | Huge (millions) | Short | Can't handle unseen words ("misunderestimated"); wastes slots on rare words |
| Subwords | Medium (~30k–100k) | Medium | Slightly less intuitive, but the best trade-off |

**Subword** tokenization wins. Common words stay whole (`the`, `dog`), while rare or novel words split into reusable pieces (`token` + `ization`). Nothing is ever truly "out of vocabulary," because in the worst case you can always fall back to single bytes or characters.

## Byte-Pair Encoding (BPE)

BPE *learns* its vocabulary from data by repeatedly merging the most frequent adjacent pair of symbols. You start from characters and grow upward.

### A tiny worked example

Suppose our training corpus (with word frequencies) is:

```text
low      x5
lower    x2
newest   x6
widest   x3
```

Start with characters (using `·` to mark a word boundary so we don't merge across words). Now count adjacent pairs across the whole corpus and merge the most frequent one.

- The pair `e s` appears in `newest` (6) and `widest` (3) = **9 times** → merge into `es`.
- Recount. Now `es t` appears 9 times → merge into `est`.
- Next, `l o` appears in `low` (5) and `lower` (2) = 7 times → merge into `lo`.

After three merges our learned vocabulary includes the subwords `es`, `est`, and `lo`. The **merge rules** are saved in order; at inference time you re-apply the same merges to new text. A brand-new word like `slowest` tokenizes cleanly as `s` + `lo` + `w` + `est`.

The key idea: **frequent sequences become single tokens; rare ones stay split.** This is purely statistical — no linguistics required.

## WordPiece vs BPE vs byte-level BPE

These are close cousins; the differences are small but worth knowing.

- **BPE** (GPT-2 era): merge the most *frequent* pair.
- **WordPiece** (BERT): merge the pair that most increases the *likelihood* of the training corpus — roughly, the pair whose merge is most "surprising" given its parts, not just the most frequent. It marks word-internal pieces with `##`, e.g. `playing → play`, `##ing`.
- **Byte-level BPE** (GPT-2/3/4, used by `tiktoken`): runs BPE over raw **bytes** instead of Unicode characters. Because there are only 256 possible bytes, *any* string — emoji, Chinese, code, corrupted text — is representable with zero unknown tokens. This is why modern models almost never emit a `[UNK]`.

## Vocabulary size trade-offs

Picking the vocab size is a balancing act:

- **Larger vocab** → shorter sequences (cheaper attention, more text per context window) but a bigger embedding matrix and softmax, and rarer tokens get less training signal.
- **Smaller vocab** → tiny embedding table but longer sequences and more compute per sentence.

Typical modern choices land around **30k–100k** tokens (e.g. GPT-2 ≈ 50k, many newer models ≈ 100k+).

## Special tokens (BOS / EOS / PAD)

Tokenizers reserve a few IDs for control, not content:

| Token | Meaning | Why it exists |
| --- | --- | --- |
| `BOS` / `<s>` | Beginning of sequence | Gives the model a clean "start here" signal |
| `EOS` / `</s>` | End of sequence | Lets generation know when to stop |
| `PAD` | Padding | Fills short sequences so a batch is rectangular |
| `UNK` | Unknown | Fallback for unrepresentable text (rare with byte-level BPE) |

When batching, padding tokens are masked out so they don't affect attention or loss.

## Why token counts ≠ word counts

One word is often **more than one token**, and whitespace/punctuation count too. A rough rule of thumb for English: **~1 token ≈ 0.75 words**, or ~4 characters per token. Code, rare names, and other languages tokenize less efficiently.

This matters for real money and real limits:

- **Cost**: API pricing is per token, not per word.
- **Context window**: a model's max length is measured in tokens, so a "4,000-word" document might be 5,000+ tokens.

```python
# Always measure, never guess.
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
print(len(enc.encode("Tokenization is sneaky.")))  # e.g. 5 tokens, 3 words
```

## Code: tiktoken and Hugging Face

`tiktoken` is OpenAI's fast byte-level BPE tokenizer:

```python
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
ids = enc.encode("I love RAG")
print(ids)            # [40, 3021, 432, 1929]  (illustrative)
print(enc.decode(ids))  # "I love RAG"
```

Hugging Face `tokenizers` / `transformers` wrap many schemes behind one API:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
out = tok("I love RAG")
print(out["input_ids"])           # includes [CLS]/[SEP] special tokens
print(tok.convert_ids_to_tokens(out["input_ids"]))
# ['[CLS]', 'i', 'love', 'rag', '[SEP]']
```

Notice BERT auto-adds special tokens and lowercases — different tokenizers make different choices, so always use the one that matches your model.

## Why it matters for LLMs/RAG

Tokenization quietly shapes everything downstream:

- **Chunking for RAG**: when you split documents for retrieval, you should size chunks by **tokens**, not characters or words, so they fit the embedding model and the LLM context budget reliably.
- **Cost & latency**: token count drives both. Trimming prompts is really trimming tokens.
- **Context limits**: knowing that text ≈ 1.3× its word count in tokens prevents silent truncation, where the end of your carefully built prompt gets cut off.
- **Mismatched tokenizers**: your embedding model and your generator may tokenize differently — measure each.

## Common mistakes

- **Counting words instead of tokens** when budgeting context or estimating cost. Always call `.encode()` and measure.
- **Reusing the wrong tokenizer** for a model. The vocab and merge rules are part of the model; a mismatch produces garbage IDs.
- **Forgetting special tokens.** Manually concatenating text without the expected `BOS`/`EOS` (or BERT's `[CLS]`/`[SEP]`) can quietly degrade quality.
- **Assuming one word = one token.** Names, code, numbers, and non-English text often explode into many tokens.
- **Splitting RAG chunks mid-token or by raw `len(string)`**, which makes chunk sizes unpredictable across documents.

---

## 🛠️ Practice Activity
**Goal:** Learn BPE by building it — merge frequent symbol pairs and tokenize an unseen word.

**Build it yourself:** Start from a tiny corpus of word→frequency pairs (e.g. `low x5, lower x2, newest x6, widest x3`), split each word into characters with a boundary marker. Count every adjacent symbol pair across the corpus, merge the single most frequent pair into one symbol, and record the merge rule; repeat for `N` merges (try `N=10`). Then tokenize a new word like `slowest` by re-applying your learned merges in order, and print the resulting token list.

**Where:** `practice/phase-2/bpe.py` (do NOT create the file — the learner will).

**Done when:** Each merge round visibly lowers the total token count on the corpus, your saved merges contain pieces like `es`/`est`/`lo`, and `slowest` tokenizes into learned subwords (e.g. `s lo w est`) rather than bare characters.

**Stretch (optional):** Encode the same string with `tiktoken` (`pip install tiktoken`) and compare its token count to yours.

> Implement it yourself before looking at any reference — the struggle is the point.
