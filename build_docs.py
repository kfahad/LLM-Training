r"""Build a single self-contained HTML page from all docs/ markdown files.

Output: docs/index.html  (open it directly in a browser — no server needed).
Syntax highlighting is baked in via Pygments, so it works fully offline.

Run:  .\.venv\Scripts\python.exe build_docs.py
Deps: pip install markdown pygments   (already in requirements.txt)
"""
from __future__ import annotations

import re
from pathlib import Path

import markdown
from pygments.formatters import HtmlFormatter

DOCS = Path("docs")
OUT = DOCS / "index.html"

# Progress tracker contents: each phase, its topics, and checkpoint(s).
# (label, is_checkpoint). Checkpoints are styled distinctly.
PROGRESS = [
    ("Phase 0 — Foundations", [
        ("0.1 Environment & virtual environments", False),
        ("0.2 Python for ML (numpy/pandas/matplotlib)", False),
        ("0.3 Math: linear algebra, probability, calculus", False),
        ("Checkpoint 0 — Cosine similarity from scratch", True),
    ]),
    ("Phase 1 — ML & Deep Learning", [
        ("1.1 Classic ML: overfitting, loss, metrics", False),
        ("1.2 Neural nets from scratch (micrograd, backprop)", False),
        ("1.3 PyTorch: tensors, autograd, training loop", False),
        ("Checkpoint 1 — IMDB sentiment classifier", True),
    ]),
    ("Phase 2 — NLP & Transformers", [
        ("2.1 Tokenization (BPE / WordPiece)", False),
        ("2.2 The Transformer & self-attention", False),
        ("2.3 Build a GPT from scratch (nanoGPT)", False),
        ("2.4 Pretrain vs fine-tune; decoding strategies", False),
        ("Checkpoint 2 — Train nanoGPT on a custom corpus", True),
    ]),
    ("Phase 3 — LLM APIs & Prompting", [
        ("3.1 LLM APIs: roles, tokens, streaming, cost", False),
        ("3.2 Prompt engineering", False),
        ("3.3 Local models & quantization (Ollama)", False),
        ("Checkpoint 3 — Streaming CLI chatbot", True),
    ]),
    ("Phase 4 — Fine-tuning", [
        ("4.1 When to fine-tune vs RAG", False),
        ("4.2 Data prep & chat templates", False),
        ("4.3 PEFT: LoRA / QLoRA", False),
        ("4.4 Full pipeline: train, merge, push to Hub", False),
        ("4.5 DPO alignment", False),
        ("4.6 Evaluation of fine-tuned models", False),
        ("Checkpoint 4 — QLoRA fine-tune on a domain dataset", True),
    ]),
    ("Phase 5 — RAG Fundamentals", [
        ("5.1 Why RAG; the ingest→retrieve→generate loop", False),
        ("5.2 Ingestion & chunking", False),
        ("5.3 Embeddings & vector stores (FAISS/Chroma)", False),
        ("5.4 Retrieval + generation with citations", False),
        ("Checkpoint 5 — Chat with your documents", True),
    ]),
    ("Phase 6 — Advanced RAG", [
        ("6.1 Hybrid search & re-ranking", False),
        ("6.2 Smarter indexing & metadata filtering", False),
        ("6.3 Agentic RAG & GraphRAG", False),
        ("6.4 RAG evaluation (RAGAS)", False),
        ("Checkpoint 6 — Hybrid + rerank + measured eval", True),
    ]),
    ("Phase 7 — Production & LLMOps", [
        ("7.1 Serving (FastAPI, vLLM, KV-cache)", False),
        ("7.2 Optimization & caching", False),
        ("7.3 Observability & LLM-as-judge", False),
        ("7.4 Safety & guardrails", False),
        ("Checkpoint 7 — Dockerized FastAPI RAG service", True),
    ]),
    ("Phase 8 — Agents & Frontier", [
        ("8.1 Agents: tool use, ReAct, MCP", False),
        ("8.2 Advanced training (RLHF, GRPO, MoE)", False),
        ("8.3 Multimodal models", False),
        ("8.4 Efficient inference internals", False),
        ("Capstone — End-to-end project", True),
    ]),
]


def build_progress() -> tuple[str, str]:
    """Return (section_html, nav_html) for the interactive progress tracker."""
    cards = []
    for phase, items in PROGRESS:
        pid = anchor_id(phase)
        lis = []
        for i, (label, is_cp) in enumerate(items):
            iid = f"{pid}-{i}"
            cls = ' class="cp"' if is_cp else ""
            lis.append(
                f'<li{cls}><label><input type="checkbox" data-progress '
                f'id="{iid}"> {label}</label></li>'
            )
        cards.append(
            f'<div class="phase-card" data-phase="{pid}">'
            f'<div class="phase-head"><h3>{phase}</h3>'
            f'<span class="phase-pct" id="pct-{pid}">0%</span></div>'
            f'<div class="bar"><div class="fill" id="fill-{pid}"></div></div>'
            f'<ul class="checklist">{"".join(lis)}</ul>'
            f'<textarea class="notes" data-notes="{pid}" '
            f'placeholder="Journal — what you built, what broke, what you learned…">'
            f'</textarea></div>'
        )

    section = (
        '<section id="progress">'
        '<h1>📊 Progress Tracker</h1>'
        '<p>Tick off topics and checkpoints as you go. Progress and notes are saved '
        'in <strong>this browser</strong> (localStorage) — no rebuild needed. Use each '
        'phase’s notes box as your learning journal.</p>'
        '<div class="overall-box">'
        '<div class="overall-head"><strong>Overall progress</strong>'
        '<span id="pct-overall">0%</span></div>'
        '<div class="bar big"><div class="fill" id="fill-overall"></div></div>'
        '<div class="overall-meta"><span id="count-overall">0 / 0 complete</span>'
        '<button class="reset" onclick="resetProgress()">Reset all</button></div>'
        '</div>' + "".join(cards) + '</section>'
    )
    nav = ('<p class="nav-group">Tracker</p><ul>'
           '<li><a href="#progress">📊 Progress Tracker</a></li></ul>')
    return section, nav

# Nice display labels for each phase folder; falls back to "Phase N" otherwise.
PHASE_LABELS = {
    "phase-0": "Phase 0 — Foundations",
    "phase-1": "Phase 1 — ML & Deep Learning",
    "phase-2": "Phase 2 — NLP & Transformers",
    "phase-3": "Phase 3 — LLM APIs & Prompting",
    "phase-4": "Phase 4 — Fine-tuning",
    "phase-5": "Phase 5 — RAG Fundamentals",
    "phase-6": "Phase 6 — Advanced RAG",
    "phase-7": "Phase 7 — Production & LLMOps",
    "phase-8": "Phase 8 — Agents & Frontier",
}


def anchor_id(rel: str) -> str:
    """docs-relative path -> stable anchor id. 'phase-0/02-x.md' -> 'phase-0-02-x'."""
    rel = rel.replace("\\", "/")
    rel = re.sub(r"\.md$", "", rel)
    return re.sub(r"[^a-zA-Z0-9]+", "-", rel).strip("-")


def first_h1(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def collect_files() -> list[Path]:
    """README first (as Overview), then each phase folder's docs in order."""
    ordered: list[Path] = []
    readme = DOCS / "README.md"
    if readme.exists():
        ordered.append(readme)
    for phase_dir in sorted(DOCS.glob("phase-*")):
        if phase_dir.is_dir():
            ordered.extend(sorted(phase_dir.glob("*.md")))
    return ordered


def rewrite_md_links(html: str, current: Path) -> str:
    """Turn cross-doc .md links into in-page #anchor links."""
    def repl(m: re.Match) -> str:
        href = m.group(1)
        frag = ""
        if "#" in href:
            href, frag = href.split("#", 1)
        if not href.endswith(".md"):
            return m.group(0)
        target = (current.parent / href).resolve()
        try:
            rel = target.relative_to(DOCS.resolve())
        except ValueError:
            return m.group(0)
        return f'href="#{anchor_id(str(rel))}"'

    return re.sub(r'href="([^"]+)"', repl, html)


def main() -> None:
    files = collect_files()
    if not files:
        raise SystemExit("No docs found under docs/.")

    md = markdown.Markdown(
        extensions=["extra", "codehilite", "sane_lists", "toc"],
        extension_configs={"codehilite": {"guess_lang": False}},
    )

    sections: list[str] = []
    nav_groups: dict[str, list[tuple[str, str]]] = {}

    for f in files:
        rel = f.relative_to(DOCS).as_posix()
        text = f.read_text(encoding="utf-8")
        md.reset()
        body = md.convert(text)
        body = rewrite_md_links(body, f)

        aid = anchor_id(rel)
        title = "Overview & Index" if rel == "README.md" else first_h1(text, rel)
        sections.append(f'<section id="{aid}">\n{body}\n</section>')

        group = "Overview" if rel == "README.md" else PHASE_LABELS.get(
            f.parent.name, f.parent.name
        )
        nav_groups.setdefault(group, []).append((aid, title))

    # Build sidebar nav, preserving insertion order.
    nav_html = []
    for group, items in nav_groups.items():
        nav_html.append(f'<p class="nav-group">{group}</p>')
        nav_html.append("<ul>")
        for aid, title in items:
            nav_html.append(f'<li><a href="#{aid}">{title}</a></li>')
        nav_html.append("</ul>")
    nav = "\n".join(nav_html)

    # Prepend the interactive progress tracker as the landing section.
    progress_section, progress_nav = build_progress()
    nav = progress_nav + "\n" + nav
    sections.insert(0, progress_section)

    pygments_css = HtmlFormatter(style="default").get_style_defs(".codehilite")
    content = "\n".join(sections)
    html = PAGE.replace("/*PYGMENTS*/", pygments_css)
    html = html.replace("<!--NAV-->", nav).replace("<!--CONTENT-->", content)

    OUT.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT}  ({len(files)} docs, {OUT.stat().st_size // 1024} KB)")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM & RAG Course — Concept Docs</title>
<style>
:root{
  --bg:#0d1117; --panel:#161b22; --text:#e6edf3; --muted:#9aa7b4;
  --accent:#58a6ff; --border:#30363d; --code-bg:#161b22;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
  background:var(--bg);color:var(--text);line-height:1.65}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}

.layout{display:flex;min-height:100vh}
.sidebar{width:300px;flex:0 0 300px;border-right:1px solid var(--border);
  background:var(--panel);height:100vh;position:sticky;top:0;overflow-y:auto;padding:20px 16px}
.sidebar h1{font-size:15px;margin:0 0 4px;color:var(--text)}
.sidebar .sub{font-size:12px;color:var(--muted);margin-bottom:18px}
.nav-group{font-size:11px;text-transform:uppercase;letter-spacing:.06em;
  color:var(--muted);margin:18px 0 6px;font-weight:600}
.sidebar ul{list-style:none;margin:0 0 4px;padding:0}
.sidebar li{margin:2px 0}
.sidebar li a{display:block;padding:4px 8px;border-radius:6px;font-size:13px;color:var(--muted)}
.sidebar li a:hover{background:rgba(88,166,255,.08);color:var(--text);text-decoration:none}
.sidebar li a.active{background:rgba(88,166,255,.15);color:var(--accent);font-weight:600}

.content{flex:1;max-width:860px;margin:0 auto;padding:40px 48px 120px}
section{padding-top:24px;border-top:1px solid var(--border);margin-top:40px}
section:first-child{border-top:none;margin-top:0}
h1{font-size:28px;line-height:1.3;margin:.2em 0 .6em}
h2{font-size:21px;margin:1.6em 0 .5em;padding-bottom:.2em;border-bottom:1px solid var(--border)}
h3{font-size:17px;margin:1.3em 0 .4em}
p,li{font-size:15px}
blockquote{border-left:3px solid var(--accent);margin:1em 0;padding:.4em 1em;
  background:rgba(88,166,255,.06);color:var(--muted)}
code{background:var(--code-bg);border:1px solid var(--border);border-radius:5px;
  padding:.12em .4em;font-size:.88em;font-family:Consolas,Menlo,monospace}
pre{background:var(--code-bg);border:1px solid var(--border);border-radius:8px;
  padding:14px 16px;overflow-x:auto}
pre code{background:none;border:none;padding:0;font-size:.85em}
table{border-collapse:collapse;width:100%;margin:1em 0;font-size:14px}
th,td{border:1px solid var(--border);padding:8px 12px;text-align:left}
th{background:rgba(255,255,255,.03)}
hr{border:none;border-top:1px solid var(--border);margin:2em 0}
.codehilite{background:var(--code-bg)!important;border-radius:8px}
.top{font-size:12px;color:var(--muted);margin-top:8px}
.backtop{position:fixed;right:24px;bottom:24px;background:var(--panel);border:1px solid var(--border);
  color:var(--text);padding:8px 12px;border-radius:8px;font-size:13px;opacity:.85}
.backtop:hover{opacity:1;text-decoration:none}
/* Progress tracker */
.overall-box{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px 18px;margin:20px 0}
.overall-head{display:flex;justify-content:space-between;font-size:15px;margin-bottom:8px}
.overall-meta{display:flex;justify-content:space-between;align-items:center;margin-top:10px;font-size:13px;color:var(--muted)}
.bar{background:#21262d;border-radius:6px;height:10px;overflow:hidden}
.bar.big{height:14px}
.fill{height:100%;width:0;background:linear-gradient(90deg,#3fb950,#58a6ff);transition:width .25s ease}
.phase-card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:14px 18px;margin:14px 0}
.phase-head{display:flex;justify-content:space-between;align-items:center}
.phase-head h3{margin:.2em 0;font-size:16px}
.phase-pct{font-size:13px;color:var(--muted);font-variant-numeric:tabular-nums}
.checklist{list-style:none;padding:0;margin:10px 0}
.checklist li{margin:5px 0}
.checklist label{display:flex;align-items:center;gap:9px;cursor:pointer;font-size:14px}
.checklist input{width:16px;height:16px;cursor:pointer;flex:0 0 auto;accent-color:#3fb950}
.checklist li.cp label{font-weight:600;color:#d2a8ff}
.notes{width:100%;min-height:56px;margin-top:10px;background:var(--bg);color:var(--text);
  border:1px solid var(--border);border-radius:8px;padding:8px 10px;font-family:inherit;font-size:13px;resize:vertical}
.reset{background:transparent;border:1px solid var(--border);color:var(--muted);
  padding:5px 11px;border-radius:6px;cursor:pointer;font-size:12px}
.reset:hover{border-color:#f85149;color:#f85149}
/* Pygments (baked in, offline) */
/*PYGMENTS*/
</style>
</head>
<body>
<div class="layout">
  <nav class="sidebar">
    <h1>📚 Concept Docs</h1>
    <div class="sub">LLM &amp; RAG Course — read, then implement</div>
    <!--NAV-->
  </nav>
  <main class="content">
    <!--CONTENT-->
  </main>
</div>
<a href="#" class="backtop">↑ Top</a>
<script>
// Highlight the nav link of the section currently in view.
const links = [...document.querySelectorAll('.sidebar a[href^="#"]')];
const map = new Map(links.map(a => [a.getAttribute('href').slice(1), a]));
const obs = new IntersectionObserver((entries) => {
  entries.forEach(e => {
    if (e.isIntersecting) {
      links.forEach(a => a.classList.remove('active'));
      const a = map.get(e.target.id);
      if (a) a.classList.add('active');
    }
  });
}, { rootMargin: '-10% 0px -80% 0px' });
document.querySelectorAll('section[id]').forEach(s => obs.observe(s));

// --- Progress tracker: persist checkboxes + notes in localStorage ---
const PKEY = 'llmcourse_v1:';
function setBar(pid, done, total){
  const pct = total ? Math.round(done / total * 100) : 0;
  const fill = document.getElementById('fill-' + pid);
  const lab  = document.getElementById('pct-' + pid);
  if (fill) fill.style.width = pct + '%';
  if (lab)  lab.textContent = pct + '%';
}
function recompute(){
  const all  = [...document.querySelectorAll('input[data-progress]')];
  const done = all.filter(c => c.checked).length;
  setBar('overall', done, all.length);
  const c = document.getElementById('count-overall');
  if (c) c.textContent = done + ' / ' + all.length + ' complete';
  document.querySelectorAll('.phase-card').forEach(card => {
    const items = [...card.querySelectorAll('input[data-progress]')];
    setBar(card.dataset.phase, items.filter(x => x.checked).length, items.length);
  });
}
function resetProgress(){
  if (!confirm('Reset all progress and notes? This cannot be undone.')) return;
  Object.keys(localStorage).filter(k => k.indexOf(PKEY) === 0)
        .forEach(k => localStorage.removeItem(k));
  document.querySelectorAll('input[data-progress]').forEach(c => c.checked = false);
  document.querySelectorAll('textarea[data-notes]').forEach(t => t.value = '');
  recompute();
}
(function initProgress(){
  document.querySelectorAll('input[data-progress]').forEach(cb => {
    cb.checked = localStorage.getItem(PKEY + cb.id) === '1';
    cb.addEventListener('change', () => {
      localStorage.setItem(PKEY + cb.id, cb.checked ? '1' : '0');
      recompute();
    });
  });
  document.querySelectorAll('textarea[data-notes]').forEach(ta => {
    const k = PKEY + 'notes:' + ta.dataset.notes;
    ta.value = localStorage.getItem(k) || '';
    ta.addEventListener('input', () => localStorage.setItem(k, ta.value));
  });
  recompute();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
