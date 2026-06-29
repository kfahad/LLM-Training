"""Isolated code-execution sandbox.

Runs a single Python snippet in a subprocess with a wall-clock timeout and POSIX
resource limits (CPU, memory, file size, process count), captures stdout/stderr,
and returns any matplotlib figures as base64 PNGs.

Defense in depth: this service runs as a non-root user on an internal-only Docker
network (no internet), with container-level memory/CPU/pids caps. That's adequate
for a LOCAL single-user learning app. It is NOT a hardened multi-tenant sandbox —
do not expose it to untrusted users without stronger isolation (gVisor, per-run
microVMs, seccomp, etc.).
"""
from __future__ import annotations

import base64
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Code Runner")

WALL_TIMEOUT = 12          # seconds of real time before we kill the process
CPU_SECONDS = 8            # RLIMIT_CPU
FSIZE_BYTES = 25 * 1024 * 1024  # RLIMIT_FSIZE (max file write, incl. figures)
MAX_OUTPUT = 20_000        # chars of stdout/stderr returned
# Note: real memory is capped by the container's cgroup (mem_limit in compose),
# NOT RLIMIT_AS — an address-space limit breaks numpy/pandas/matplotlib imports,
# which reserve large virtual memory far above their actual RSS.

PREAMBLE = (
    "import matplotlib\n"
    "matplotlib.use('Agg')\n"
    "import os as _os\n"
)

EPILOGUE = (
    "\n\n# --- runner: capture figures ---\n"
    "try:\n"
    "    import matplotlib.pyplot as _plt\n"
    "    _figdir = _os.environ['FIGDIR']\n"
    "    for _i, _n in enumerate(_plt.get_fignums()):\n"
    "        _plt.figure(_n).savefig(_os.path.join(_figdir, f'fig_{_i}.png'),\n"
    "                                dpi=110, bbox_inches='tight')\n"
    "except Exception:\n"
    "    pass\n"
)


class RunRequest(BaseModel):
    code: str = Field(..., max_length=100_000)


class RunResult(BaseModel):
    stdout: str
    stderr: str
    images: list[str]
    timed_out: bool
    duration_ms: int
    exit_code: int | None


def _set_limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FSIZE_BYTES, FSIZE_BYTES))
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    except (ValueError, OSError):
        pass


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/run", response_model=RunResult)
def run(req: RunRequest) -> RunResult:
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "snippet.py"
        script.write_text(PREAMBLE + req.code + EPILOGUE, encoding="utf-8")

        env = {
            "FIGDIR": tmp,
            "PATH": os.environ.get("PATH", ""),
            "HOME": tmp,
            "MPLCONFIGDIR": tmp,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        timed_out = False
        exit_code: int | None = None
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=WALL_TIMEOUT,
                preexec_fn=_set_limits,
            )
            stdout, stderr, exit_code = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as e:
            timed_out = True
            stdout = e.stdout or ""
            stderr = (e.stderr or "") + f"\n[runner] Killed: exceeded {WALL_TIMEOUT}s time limit."
            if isinstance(stdout, bytes):
                stdout = stdout.decode(errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode(errors="replace")

        images: list[str] = []
        for png in sorted(Path(tmp).glob("fig_*.png")):
            images.append(base64.b64encode(png.read_bytes()).decode())

    return RunResult(
        stdout=stdout[:MAX_OUTPUT],
        stderr=stderr[:MAX_OUTPUT],
        images=images,
        timed_out=timed_out,
        duration_ms=int((time.monotonic() - started) * 1000),
        exit_code=exit_code,
    )
