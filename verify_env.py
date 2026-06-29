r"""Phase 0 sanity check: confirm the environment is ready.

Run:  .\.venv\Scripts\python.exe verify_env.py
"""
import sys


def main() -> int:
    print(f"Python: {sys.version.split()[0]}  ({sys.executable})")

    ok = True
    for mod in ("numpy", "pandas", "matplotlib", "jupyter"):
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "installed")
            print(f"  [ok] {mod:<12} {ver}")
        except ImportError:
            print(f"  [--] {mod:<12} NOT installed")
            ok = False

    # Optional: report whether secrets are wired up (without printing them).
    try:
        from dotenv import load_dotenv
        load_dotenv()
        import os
        for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "HF_TOKEN"):
            print(f"  [env] {key:<18} {'set' if os.getenv(key) else 'empty'}")
    except ImportError:
        print("  [--] python-dotenv not installed (optional)")

    print("\nAll core packages present." if ok else "\nSome packages missing — run the install step.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
