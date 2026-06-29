# 0.1 — Environment & Virtual Environments

## What it is
A **virtual environment** (`venv`) is an isolated, project-specific copy of Python
and its packages. Instead of installing libraries globally (where versions clash
between projects), each project gets its own sandbox.

## Intuition
Think of it like a separate toolbox per project. Project A can use numpy 1.x and
Project B numpy 2.x without fighting. Delete the `.venv` folder and the project is
"uninstalled" cleanly — nothing leaks into your system Python.

## In code
```powershell
# create an isolated environment in a folder called .venv
py -3.13 -m venv .venv

# "activate" it = make `python` and `pip` point inside .venv for this terminal
.\.venv\Scripts\Activate.ps1

# or call the venv's python directly without activating (what we've been doing):
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### The supporting files (already set up for you)
| File | Role |
|---|---|
| `requirements.txt` | The list of packages → reproducible installs (`pip install -r`). |
| `.env` | Your secret API keys. **Git-ignored.** Never commit it. |
| `.env.example` | A safe template (no real keys) so others know what's needed. |
| `.gitignore` | Tells git what NOT to track (`.venv/`, `.env`, model weights…). |

### Secrets pattern
```python
from dotenv import load_dotenv
import os
load_dotenv()                      # reads .env into the environment
key = os.getenv("ANTHROPIC_API_KEY")   # never hard-code keys in source
```

## Why it matters for LLMs/RAG
You'll install heavy, version-sensitive libraries (PyTorch, transformers, vLLM).
A clean venv per project is the difference between "it works" and a day lost to
dependency hell. And leaked API keys cost real money — `.env` + `.gitignore` is
your seatbelt.

## Common mistakes
- **Committing `.env`** → keys leak publicly. (Our `.gitignore` prevents this.)
- **Forgetting to activate** → you install into the wrong Python and imports fail.
  Tell-tale sign: `pip list` doesn't show what you just installed.
- **Mixing Python versions** → we standardized on **3.13** for ML wheel support.

---

## 🛠️ Practice Activity
**Goal:** Prove your environment and secrets are wired up — without ever leaking a key.

**Build it yourself:** Write a script that uses `python-dotenv` to `load_dotenv()` your `.env`, then prints the Python version (`sys.version`) and the active interpreter path (`sys.executable`, i.e. your venv's python). For each of `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and `HF_TOKEN`, print only whether it is set (e.g. `ANTHROPIC_API_KEY: set` / `not set`) — never the value itself. Hint: check `os.getenv(name)` for `None`/empty; the secret string must never reach `print`.

**Where:** `practice/phase-0/hello_env.py` (do NOT create the file — the learner will).

**Done when:** It runs, shows your venv path and Python 3.13, reports set/not-set for all three keys, and a careful scan of the output reveals zero actual key characters.

**Stretch (optional):** Also print a masked fingerprint like `sk-...` showing only the first 3 and last 2 chars, so you can tell two keys apart without exposing them.

> Implement it yourself before looking at any reference — the struggle is the point.
