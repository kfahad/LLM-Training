"""Seed Postgres from the on-disk course content (docs/ + practice/).

Idempotent: phases and docs are upserted by slug on every startup so content edits
propagate, but user data (progress, saved code, notes) is never touched.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import Doc, Phase

CONTENT_DIR = Path(os.getenv("CONTENT_DIR", "/content"))

PHASE_LABELS = {
    0: "Phase 0 — Foundations",
    1: "Phase 1 — ML & Deep Learning",
    2: "Phase 2 — NLP & Transformers",
    3: "Phase 3 — LLM APIs & Prompting",
    4: "Phase 4 — Fine-tuning",
    5: "Phase 5 — RAG Fundamentals",
    6: "Phase 6 — Advanced RAG",
    7: "Phase 7 — Production & LLMOps",
    8: "Phase 8 — Agents & Frontier",
}

ACTIVITY_MARKER = "## 🛠️ Practice Activity"
PATH_RE = re.compile(r"practice/phase-(\d)/([A-Za-z0-9_-]+\.py)")

# Activities that genuinely need libraries / hardware / APIs beyond the
# numpy+pandas+matplotlib sandbox (PyTorch, Ollama, FastAPI, peft, a vector DB, a
# live LLM API, .env secrets). These are read-only in-browser and surface the
# "Copy & open Colab" button. Keyed by (phase_number, doc_slug); everything else
# is runnable. Curated because the stubs are empty skeletons with no imports yet.
READONLY = {
    (0, "00-environment-setup"),          # python-dotenv + a real .env
    (1, "02-pytorch"),                     # torch
    (2, "03-building-gpt-nanogpt"),        # torch
    (3, "00-llm-apis"),                    # live LLM API
    (3, "02-local-models-and-quantization"),  # Ollama
    (4, "02-lora-qlora-peft"),             # transformers + peft (+GPU)
    (5, "02-embeddings-and-vector-stores"),   # chromadb / faiss
    (6, "00-hybrid-search-and-reranking"),    # rank_bm25 / cross-encoder
    (7, "00-serving"),                     # fastapi + uvicorn server
}


def _first_h1(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return ""


def _field(activity: str, name: str) -> str:
    m = re.search(
        r"\*\*" + re.escape(name) + r":\*\*\s*(.+?)(?=\n\*\*|\n---|\n>|\Z)",
        activity,
        re.DOTALL,
    )
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def _parse_doc(md_path: Path):
    text = md_path.read_text(encoding="utf-8")
    title = _first_h1(text) or md_path.stem
    idx = text.find(ACTIVITY_MARKER)
    body = text[:idx].rstrip() if idx != -1 else text
    activity = text[idx:] if idx != -1 else ""

    info = {
        "title": title,
        "body_md": body,
        "has_activity": bool(activity),
        "activity_goal": _field(activity, "Goal"),
        "activity_task": _field(activity, "Build it yourself"),
        "activity_done_when": _field(activity, "Done when"),
        "activity_stretch": _field(activity, "Stretch (optional)"),
        "stub_path": "",
        "stub_code": "",
        "runnable": True,
    }
    try:
        phase_n = int(md_path.parent.name.split("-")[1])
    except (IndexError, ValueError):
        phase_n = -1
    info["runnable"] = bool(activity) and (phase_n, md_path.stem) not in READONLY
    pm = PATH_RE.search(activity)
    if pm:
        rel = f"phase-{pm.group(1)}/{pm.group(2)}"
        info["stub_path"] = f"practice/{rel}"
        stub_file = CONTENT_DIR / "practice" / rel
        if stub_file.exists():
            info["stub_code"] = stub_file.read_text(encoding="utf-8")
    return info


def seed(db: Session) -> int:
    docs_root = CONTENT_DIR / "docs"
    if not docs_root.exists():
        return 0

    count = 0
    for phase_dir in sorted(docs_root.glob("phase-*")):
        if not phase_dir.is_dir():
            continue
        try:
            number = int(phase_dir.name.split("-")[1])
        except (IndexError, ValueError):
            continue

        phase = db.scalar(select(Phase).where(Phase.number == number))
        if phase is None:
            phase = Phase(number=number, slug=phase_dir.name,
                          title=PHASE_LABELS.get(number, phase_dir.name))
            db.add(phase)
            db.flush()
        else:
            phase.title = PHASE_LABELS.get(number, phase.title)

        for order_idx, md_path in enumerate(sorted(phase_dir.glob("*.md"))):
            slug = md_path.stem
            info = _parse_doc(md_path)
            doc = db.scalar(
                select(Doc).where(Doc.phase_id == phase.id, Doc.slug == slug)
            )
            if doc is None:
                doc = Doc(phase_id=phase.id, slug=slug)
                db.add(doc)
            doc.order_idx = order_idx
            for k, v in info.items():
                setattr(doc, k, v)
            count += 1

    db.commit()
    return count
