# LLM & RAG Course — Web App

A single Dockerized learning app: **read** the course docs, **run** Phase 0–2
practice exercises in the browser (executed in an isolated server sandbox), and
**track** your progress, notes, and code in Postgres.

Stack: **React (Vite)** · **FastAPI** · **PostgreSQL** · **Docker Compose**, plus
an isolated **runner** service for code execution.

## Run it

From this `webapp/` folder:

```bash
cp .env.example .env        # optional; defaults work
docker compose up --build
```

Then open **http://localhost:5173**.

The backend seeds Postgres from `../docs` and `../practice` on startup, so all 36
docs and 35 practice activities appear automatically. Edit a markdown doc and
restart the backend to re-seed (your progress/notes/code are preserved).

## Services

| Service | Port | Role |
|---|---|---|
| `frontend` | 5173 | React build served by **nginx**, which proxies `/api` → backend |
| `backend` | 8000 | FastAPI: content, progress, notes, code, auth, `/api/run` proxy |
| `runner` | — | Isolated Python sandbox (no published port, internal network only) |
| `db` | — | PostgreSQL 16 (named volume `pgdata`) |

API docs: http://localhost:8000/docs

## Authentication (optional)

By default the app is **open** (no login) for local use. To require a password —
e.g. if you expose it beyond your machine — set these in `.env` and restart:

```bash
APP_PASSWORD=your-strong-password
APP_SECRET=some-long-random-string
```

The frontend then shows a login screen; the backend issues a bearer token and
rejects unauthenticated `/api` calls. This is lightweight single-user auth — for
real multi-user accounts you'd add a users table and per-user data.

## Running exercises: in-browser vs Colab

Each activity is flagged `runnable` at seed time. Exercises needing only
numpy/pandas/matplotlib run in the sandbox via **▶ Run**. Exercises needing
PyTorch, a live API, a GPU, or extra libraries are read-only here and show a
**📋 Copy & open Colab** button (it copies your code and opens a fresh Colab
notebook). The Colab button is available on every exercise as a secondary action.

## How code execution is sandboxed

User code is **not** run in the backend. It's forwarded to the `runner` service,
which executes each snippet in a subprocess with:

- a wall-clock timeout (~12s) and POSIX limits (CPU, 384 MB memory, file size, pids);
- **no internet** — `runner` sits on a Docker network marked `internal: true`;
- non-root user, `no-new-privileges`, container memory/CPU/pids caps;
- matplotlib figures captured and returned as PNGs.

> This is sized for a **local, single-user** learning app. It is not a hardened
> multi-tenant sandbox — don't expose the runner to untrusted users without
> stronger isolation (gVisor / microVMs / seccomp).

Only numpy / pandas / matplotlib are installed in the runner, matching the Phase
0–2 activities. PyTorch and live-LLM-API exercises are read-only here by design —
do those on Google Colab.

## Data model (Postgres)

`phases` → `docs` (one practice activity folded in per doc) → `progress`,
`saved_code` (per doc) and `notes` (per phase). Single implicit user; no auth.

## Reset everything

```bash
docker compose down -v     # also drops the Postgres volume
```
