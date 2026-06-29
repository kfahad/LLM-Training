r"""Run a small model fully offline with Ollama and measure its generation throughput in tokens/sec.

Practice for: ../../docs/phase-3/02-local-models-and-quantization.md  (3.3 — Local Models & Quantization)
Read that doc's Practice Activity section, then implement below.

TASK
----
Install Ollama and `ollama pull` a small model (e.g. `llama3.2` or `phi3`). Write a Python loop that sends 3–5 prompts to the local endpoint (`http://localhost:11434`), prints each coherent reply, and times generation. For each call, divide the response's output-token count by wall-clock seconds to get tokens/sec, then print a per-prompt number and the average. Use the streaming or `eval_count` / `eval_duration` fields Ollama returns to get an honest token count rather than guessing from words.

DONE WHEN
---------
You get a coherent reply with no internet/API key involved and print a real tokens/sec figure (per prompt and averaged).

STRETCH (optional)
------------------
Pull the same model at two quantization levels (or two model sizes) and chart how tokens/sec and answer quality shift.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
