r"""Scaffold the practice/ folder from the Practice Activity sections in docs/.

For each doc with a "## 🛠️ Practice Activity" section, create the stub .py file
it references (with the task baked in as a docstring + a TODO), plus a README per
phase and a top-level practice/README.md.

Idempotent for READMEs, but it will NOT overwrite a stub that already has your work
in it (see SKIP logic). Run:  .\.venv\Scripts\python.exe generate_practice.py
"""
from __future__ import annotations

import re
from pathlib import Path

DOCS = Path("docs")
PRACTICE = Path("practice")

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

PATH_RE = re.compile(r"practice/phase-(\d)/([A-Za-z0-9_-]+\.py)")


def field(activity: str, name: str) -> str:
    """Pull a **Name:** value out of the activity section (until next bold/---)."""
    m = re.search(
        r"\*\*" + re.escape(name) + r":\*\*\s*(.+?)(?=\n\*\*|\n---|\n>|\Z)",
        activity,
        re.DOTALL,
    )
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def first_h1(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return ""


def stub_body(goal, title, doc_rel, task, done, stretch) -> str:
    def clean(s: str) -> str:
        return s.replace("\\", "/").rstrip("/").strip() or "(see the doc)"

    lines = [
        'r"""' + (goal or "Practice activity"),
        "",
        f"Practice for: {doc_rel}  ({title})",
        "Read that doc's Practice Activity section, then implement below.",
        "",
        "TASK",
        "----",
        clean(task),
        "",
        "DONE WHEN",
        "---------",
        clean(done),
    ]
    if stretch:
        lines += ["", "STRETCH (optional)", "------------------", clean(stretch)]
    lines += [
        "",
        "Implement it yourself first — no peeking at a reference solution.",
        '"""',
        "",
        "",
        "def main() -> None:",
        "    # TODO: implement the activity described above.",
        '    raise NotImplementedError("Delete this and write your solution.")',
        "",
        "",
        'if __name__ == "__main__":',
        "    main()",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    phases: dict[int, list[dict]] = {}

    for doc in sorted(DOCS.glob("phase-*/*.md")):
        text = doc.read_text(encoding="utf-8")
        idx = text.find("Practice Activity")
        if idx == -1:
            continue
        activity = text[idx:]
        pm = PATH_RE.search(activity)
        if not pm:
            continue
        phase_n, fname = int(pm.group(1)), pm.group(2)
        doc_rel = f"../../docs/{doc.parent.name}/{doc.name}"

        info = {
            "fname": fname,
            "goal": field(activity, "Goal"),
            "task": field(activity, "Build it yourself"),
            "done": field(activity, "Done when"),
            "stretch": field(activity, "Stretch (optional)"),
            "title": first_h1(text),
            "doc_rel": doc_rel,
            "doc_name": doc.name,
        }
        phases.setdefault(phase_n, []).append(info)

    created, skipped = 0, 0
    for phase_n in sorted(phases):
        pdir = PRACTICE / f"phase-{phase_n}"
        pdir.mkdir(parents=True, exist_ok=True)
        items = sorted(phases[phase_n], key=lambda d: d["fname"])

        for it in items:
            stub = pdir / it["fname"]
            body = stub_body(it["goal"], it["title"], it["doc_rel"],
                             it["task"], it["done"], it["stretch"])
            if stub.exists() and "NotImplementedError" not in stub.read_text(encoding="utf-8"):
                skipped += 1  # learner has started this one — don't clobber
                continue
            stub.write_text(body, encoding="utf-8")
            created += 1

        # Per-phase README
        rows = ["# " + PHASE_LABELS[phase_n] + " — Practice", "",
                f"One exercise per sub-topic. Read the linked doc, then implement the stub. "
                f"Run with the project venv, e.g. `\\.venv\\Scripts\\python.exe practice/phase-{phase_n}/{items[0]['fname']}`.",
                "", "| Exercise | Goal | Done when |", "|---|---|---|"]
        for it in items:
            goal = (it["goal"] or "").replace("|", "\\|")
            done = (it["done"] or "").replace("|", "\\|")
            rows.append(f"| [`{it['fname']}`]({it['fname']}) · [doc]({it['doc_rel']}) | {goal} | {done} |")
        rows.append("")
        (pdir / "README.md").write_text("\n".join(rows), encoding="utf-8")

    # Top-level README
    top = ["# 🛠️ Practice", "",
           "One runnable exercise per course sub-topic (35 total). Each stub references its "
           "concept doc and states the task + a self-checkable finish line. Nothing is filled "
           "in — implementing it yourself is the point.", "",
           "```powershell",
           "# run any exercise with the project venv:",
           ".\\.venv\\Scripts\\python.exe practice/phase-0/hello_env.py",
           "```", "", "## Phases", ""]
    for phase_n in sorted(phases):
        n = len(phases[phase_n])
        top.append(f"- [{PHASE_LABELS[phase_n]}](phase-{phase_n}/) — {n} exercise{'s' if n != 1 else ''}")
    top += ["", "> Re-running `generate_practice.py` refreshes stubs you haven't started "
            "and never overwrites a file you've begun working in."]
    (PRACTICE / "README.md").write_text("\n".join(top), encoding="utf-8")

    total = sum(len(v) for v in phases.values())
    print(f"Practice scaffold: {total} activities across {len(phases)} phases.")
    print(f"  stubs written: {created}, skipped (already started): {skipped}")
    print(f"  READMEs: {len(phases)} phase + 1 top-level")


if __name__ == "__main__":
    main()
