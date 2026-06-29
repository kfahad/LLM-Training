# 5.2 — Ingestion & Chunking

> Before you can retrieve anything, you have to break your documents into bite-sized pieces. How you split text quietly decides how good your RAG system will ever be.

This is the **ingest** step of the [core loop](00-why-rag-and-the-loop.md). It feels like plumbing, but chunking is the highest-leverage knob in most RAG systems — more impactful than swapping models.

## Loading and cleaning sources

Real documents are messy. PDFs have headers, footers, page numbers, and broken line wraps. HTML is buried in nav bars and ads. Your first job is to get clean, readable text.

| Source | Typical extraction | What to clean |
|---|---|---|
| **PDF** | `pypdf`, `pdfplumber`, or a layout-aware parser | De-hyphenate line breaks, drop repeated headers/footers, keep page numbers as metadata |
| **HTML** | `BeautifulSoup`, `trafilatura`, `readability` | Strip nav/ads/scripts, keep main article text and headings |
| **Markdown** | Read as-is | Optionally keep heading structure to inform splitting |

```python
# Conceptual: load -> clean -> normalize
raw = load_pdf("handbook.pdf")          # list of (page_no, text)
text = "\n".join(
    fix_hyphenation(strip_headers(t))   # remove "Page 3 of 40", join "exam-\nple"
    for _, t in raw
)
```

A good rule: **garbage text produces garbage chunks produces garbage retrieval.** Spend time here. If your extracted text reads badly to *you*, it'll embed badly too.

## Why chunk at all?

Three reasons, all concrete:

1. **Embedding limits.** Embedding models accept a bounded input (often a few hundred to a couple thousand tokens). A 50-page PDF won't fit in one vector — and even if it did, one vector for 50 pages is hopelessly blurry. See [tokenization/context window](../phase-2/00-tokenization.md).
2. **Retrieval precision.** You want to retrieve the *paragraph* that answers the question, not the whole document. Smaller, focused chunks let the search zero in.
3. **Prompt budget.** The LLM's context window is finite and costs money per token. You can only stuff a handful of chunks into the prompt, so each one should be dense and relevant.

Think of chunks as the unit of retrieval. The question you're really answering is: *"What's the ideal size of a passage that should be retrieved together?"*

## Chunking strategies

### Fixed-size

Split every N characters (or tokens), e.g. 500 tokens per chunk. Simple and fast, but it slices blindly — sentences and ideas get cut mid-thought.

### Recursive (the workhorse)

Try to split on the **largest natural boundary first**, and only fall back to finer ones if a piece is still too big. A typical separator priority:

```text
"\n\n"  (paragraphs)  ->  "\n"  (lines)  ->  ". "  (sentences)  ->  " "  (words)
```

This keeps related text together far more often than fixed-size, while still guaranteeing a maximum size. It's the sensible default for most projects.

### Sentence / semantic

Split on sentence boundaries, then *group* adjacent sentences while they stay topically similar (often measured with embeddings). When the topic shifts, start a new chunk. More expensive to compute, but boundaries land where meaning actually changes. Worth trying when documents cover many topics densely.

## Overlap

Chunks shouldn't be hard-cut neighbors with nothing shared. **Overlap** repeats a slice of the previous chunk at the start of the next one (e.g. 50 tokens of a 500-token chunk).

```text
Chunk A: [........ sentence 1 ... sentence 8]
Chunk B:                  [sentence 7 ... sentence 14]   <- 7 overlaps
```

Why? A fact that straddles a boundary ("...the refund window is" | "30 days...") would otherwise be split across two chunks and retrievable in neither. Overlap is cheap insurance against losing context at the seams. Typical overlap is 10–20% of chunk size.

## How chunk size affects retrieval quality

This is the trade-off you'll tune more than any other:

| Chunk size | Symptom | Why |
|---|---|---|
| **Too big** | Noisy, diluted retrieval | The chunk covers several topics, so its single vector is an average — it matches loosely and drags irrelevant text into the prompt. |
| **Too small** | Lost context | A chunk like "It expires after that." retrieves cleanly but is meaningless without the sentence before it. |
| **Just right** | Focused, self-contained | One coherent idea per chunk: specific enough to match, complete enough to stand alone. |

There's no universal number. A common starting point is **300–800 tokens with 10–20% overlap**, then adjust based on your content — dense legal text wants smaller chunks; narrative prose tolerates larger ones.

## Metadata to attach

Every chunk should carry context about where it came from. This powers citations and debugging.

```python
chunk = {
    "text": "Employees accrue 1.5 vacation days per month...",
    "metadata": {
        "source": "handbook.pdf",
        "page": 12,
        "section": "Time Off",
        "chunk_id": "handbook-0042",
    },
}
```

Minimum useful set: **source** and **page** (or URL/heading). Add a stable `chunk_id` so you can update or delete specific chunks later without rebuilding the whole index.

## A recursive splitter, conceptually

```python
def recursive_split(text, max_tokens=500, separators=["\n\n", "\n", ". ", " "]):
    if count_tokens(text) <= max_tokens or not separators:
        return [text]

    sep, *rest = separators
    pieces = text.split(sep)

    chunks, current = [], ""
    for piece in pieces:
        if count_tokens(current + sep + piece) <= max_tokens:
            current = (current + sep + piece).strip()
        else:
            if current:
                chunks.append(current)
            # piece itself may still be too big -> recurse with finer separator
            if count_tokens(piece) > max_tokens:
                chunks.extend(recursive_split(piece, max_tokens, rest))
                current = ""
            else:
                current = piece
    if current:
        chunks.append(current)
    return chunks
# (add overlap as a post-processing pass)
```

The point isn't this exact code — it's the idea: **prefer big natural boundaries, fall back to smaller ones only when forced.**

## Experiment-driven tuning

Don't guess your chunk size — measure it. Build a small set of real questions with known correct sources, then try a few configurations and see which retrieves the right chunk most often.

```text
Config A: size=300, overlap=30   -> correct chunk in top-4 for 7/10 questions
Config B: size=600, overlap=60   -> 9/10
Config C: size=1200, overlap=120 -> 6/10  (too diluted)
```

Pick the winner, then re-evaluate whenever your documents change. Chunking is empirical, not theoretical.

## Why it matters for LLMs/RAG

Chunking is the foundation the whole [retrieval loop](00-why-rag-and-the-loop.md) stands on. If chunks are too big, retrieval is vague and prompts get polluted; too small, and answers lose the context needed to make sense. Good chunks — clean text, coherent size, useful metadata — are *why* a RAG system can find the right passage and cite it. No amount of fancy retrieval or a bigger LLM fixes badly chunked data.

## Common mistakes

- **Skipping the cleaning step.** Headers, footers, and broken line wraps embed as noise and pollute matches. Clean text first.
- **Blind fixed-size splitting with no overlap.** Facts get cut mid-sentence and become unretrievable. Use recursive splitting and add overlap.
- **Chasing one "perfect" chunk size from a blog post.** The right size depends on *your* documents — measure it with a small eval set.
- **Chunks too large.** A single vector for many topics is a blurry average that matches everything loosely and dilutes the prompt.
- **Chunks too small.** Pieces retrieve cleanly but mean nothing on their own ("See above for details.").
- **No metadata.** Without source/page you can't cite answers or debug which chunk misfired.
- **Re-chunking everything on every update.** Use stable `chunk_id`s so you can update or delete just the affected chunks.

---

## 🛠️ Practice Activity
**Goal:** Implement and compare two chunkers — fixed-size with overlap, and a recursive splitter — on a real sample.

**Build it yourself:** Paste in (or load) a ~500-word sample text. Write `fixed_chunks(text, size, overlap)` that slices by a fixed length while repeating `overlap` units from the tail of each chunk at the head of the next. Then write `recursive_chunks(text, max_len)` that splits on paragraphs (`"\n\n"`) first, then sentences (`". "`) only when a piece still exceeds `max_len`. Run both on the sample and print, per chunker, the chunk count and each chunk's length.

**Where:** `practice/phase-5/chunkers.py` (do NOT create the file — the learner will).

**Done when:** Printing consecutive fixed chunks shows the overlapping text repeated across the seam, and every recursive chunk is `<= max_len` while avoiding mid-sentence cuts wherever a sentence boundary was available. (Hint: measure length in characters or words to stay offline — no tokenizer needed.)

**Stretch (optional):** Add a small eval — three questions with a known "correct" source sentence — and report which chunker places that sentence in a single retrievable chunk more often.

> Implement it yourself before looking at any reference — the struggle is the point.
