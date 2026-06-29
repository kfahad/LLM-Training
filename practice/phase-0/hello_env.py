r"""Prove your environment and secrets are wired up — without ever leaking a key.

Practice for: ../../docs/phase-0/00-environment-setup.md  (0.1 — Environment & Virtual Environments)
Read that doc's Practice Activity section, then implement below.

TASK
----
Write a script that uses `python-dotenv` to `load_dotenv()` your `.env`, then prints the Python version (`sys.version`) and the active interpreter path (`sys.executable`, i.e. your venv's python). For each of `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and `HF_TOKEN`, print only whether it is set (e.g. `ANTHROPIC_API_KEY: set` / `not set`) — never the value itself. Hint: check `os.getenv(name)` for `None`/empty; the secret string must never reach `print`.

DONE WHEN
---------
It runs, shows your venv path and Python 3.13, reports set/not-set for all three keys, and a careful scan of the output reveals zero actual key characters.

STRETCH (optional)
------------------
Also print a masked fingerprint like `sk-...` showing only the first 3 and last 2 chars, so you can tell two keys apart without exposing them.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
