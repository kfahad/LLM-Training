from __future__ import annotations

import os
import time

import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from starlette.requests import Request
from starlette.responses import JSONResponse

from . import auth, models, schemas
from .db import Base, SessionLocal, engine, get_db
from .seed import seed

RUNNER_URL = os.getenv("RUNNER_URL", "http://runner:8001")

# /api paths reachable without a token (everything else needs one when auth is on).
OPEN_PATHS = {"/api/health", "/api/auth/status", "/api/login"}

app = FastAPI(title="LLM Course API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def require_auth(request: Request, call_next):
    path = request.url.path
    if (
        auth.AUTH_ENABLED
        and request.method != "OPTIONS"
        and path.startswith("/api")
        and path not in OPEN_PATHS
    ):
        token = request.headers.get("Authorization", "")
        if token.startswith("Bearer "):
            token = token[7:]
        if not auth.verify_token(token):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
    return await call_next(request)


@app.on_event("startup")
def startup() -> None:
    # Wait for Postgres, create tables, then seed from disk.
    for attempt in range(30):
        try:
            Base.metadata.create_all(bind=engine)
            break
        except OperationalError:
            time.sleep(1)
    else:
        raise RuntimeError("Database never became available")

    # Lightweight migration for the runnable column (added after first deploy).
    with engine.begin() as conn:
        conn.execute(text(
            "ALTER TABLE docs ADD COLUMN IF NOT EXISTS runnable boolean NOT NULL DEFAULT true"
        ))

    db = SessionLocal()
    try:
        n = seed(db)
        print(f"[seed] upserted {n} docs (auth {'on' if auth.AUTH_ENABLED else 'off'})")
    finally:
        db.close()


@app.get("/api/auth/status")
def auth_status():
    return {"auth_required": auth.AUTH_ENABLED}


@app.post("/api/login")
def login(body: schemas.LoginIn):
    if not auth.AUTH_ENABLED:
        return {"token": ""}
    if not auth.verify_password(body.password):
        raise HTTPException(401, "Incorrect password")
    return {"token": auth.expected_token()}


# ---- helpers ----------------------------------------------------------------

def _doc_or_404(db: Session, phase: int, slug: str) -> models.Doc:
    doc = db.scalar(
        select(models.Doc)
        .join(models.Phase)
        .where(models.Phase.number == phase, models.Doc.slug == slug)
    )
    if doc is None:
        raise HTTPException(404, "Doc not found")
    return doc


def _is_done(doc: models.Doc) -> bool:
    return bool(doc.progress and doc.progress.done)


# ---- content ----------------------------------------------------------------

@app.get("/api/phases", response_model=list[schemas.PhaseSummary])
def list_phases(db: Session = Depends(get_db)):
    phases = db.scalars(select(models.Phase).order_by(models.Phase.number)).all()
    out = []
    for p in phases:
        docs = [
            schemas.DocSummary(
                slug=d.slug, title=d.title, order_idx=d.order_idx,
                has_activity=d.has_activity, done=_is_done(d),
            )
            for d in p.docs
        ]
        done = sum(1 for d in p.docs if d.has_activity and _is_done(d))
        total = sum(1 for d in p.docs if d.has_activity)
        out.append(schemas.PhaseSummary(
            number=p.number, slug=p.slug, title=p.title, docs=docs,
            done_count=done, total_count=total,
        ))
    return out


@app.get("/api/docs/{phase}/{slug}", response_model=schemas.DocDetail)
def get_doc(phase: int, slug: str, db: Session = Depends(get_db)):
    doc = _doc_or_404(db, phase, slug)
    activity = None
    if doc.has_activity:
        activity = schemas.Activity(
            goal=doc.activity_goal, task=doc.activity_task,
            done_when=doc.activity_done_when, stretch=doc.activity_stretch,
            stub_code=doc.stub_code, stub_path=doc.stub_path,
        )
    return schemas.DocDetail(
        phase_number=doc.phase.number, phase_title=doc.phase.title,
        slug=doc.slug, title=doc.title, body_md=doc.body_md,
        has_activity=doc.has_activity, runnable=doc.runnable, activity=activity,
        saved_code=doc.saved.code if doc.saved else None,
        done=_is_done(doc),
    )


# ---- progress / code / notes ------------------------------------------------

@app.put("/api/progress/{phase}/{slug}")
def set_progress(phase: int, slug: str, body: schemas.ProgressIn,
                 db: Session = Depends(get_db)):
    doc = _doc_or_404(db, phase, slug)
    if doc.progress is None:
        doc.progress = models.Progress(doc_id=doc.id, done=body.done)
        db.add(doc.progress)
    else:
        doc.progress.done = body.done
    db.commit()
    return {"done": body.done}


@app.put("/api/code/{phase}/{slug}")
def save_code(phase: int, slug: str, body: schemas.CodeIn,
              db: Session = Depends(get_db)):
    doc = _doc_or_404(db, phase, slug)
    if doc.saved is None:
        doc.saved = models.SavedCode(doc_id=doc.id, code=body.code)
        db.add(doc.saved)
    else:
        doc.saved.code = body.code
    db.commit()
    return {"saved": True}


@app.get("/api/notes/{phase}")
def get_note(phase: int, db: Session = Depends(get_db)):
    p = db.scalar(select(models.Phase).where(models.Phase.number == phase))
    if p is None:
        raise HTTPException(404, "Phase not found")
    return {"content": p.note.content if p.note else ""}


@app.put("/api/notes/{phase}")
def set_note(phase: int, body: schemas.NoteIn, db: Session = Depends(get_db)):
    p = db.scalar(select(models.Phase).where(models.Phase.number == phase))
    if p is None:
        raise HTTPException(404, "Phase not found")
    if p.note is None:
        p.note = models.Note(phase_id=p.id, content=body.content)
        db.add(p.note)
    else:
        p.note.content = body.content
    db.commit()
    return {"saved": True}


# ---- dashboard --------------------------------------------------------------

@app.get("/api/dashboard", response_model=schemas.Dashboard)
def dashboard(db: Session = Depends(get_db)):
    phases = db.scalars(select(models.Phase).order_by(models.Phase.number)).all()
    stats, od, ot = [], 0, 0
    for p in phases:
        total = sum(1 for d in p.docs if d.has_activity)
        done = sum(1 for d in p.docs if d.has_activity and _is_done(d))
        od += done
        ot += total
        stats.append(schemas.PhaseStat(
            number=p.number, title=p.title, done=done, total=total,
            note=p.note.content if p.note else "",
        ))
    return schemas.Dashboard(overall_done=od, overall_total=ot, phases=stats)


# ---- code execution (proxy to the isolated runner) --------------------------

@app.post("/api/run", response_model=schemas.RunOut)
def run_code(body: schemas.RunIn):
    try:
        resp = httpx.post(f"{RUNNER_URL}/run", json={"code": body.code}, timeout=30)
        resp.raise_for_status()
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Runner unavailable: {e}")
    return resp.json()


@app.get("/api/health")
def health():
    return {"ok": True}
