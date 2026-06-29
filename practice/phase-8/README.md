# Phase 8 — Agents & Frontier — Practice

One exercise per sub-topic. Read the linked doc, then implement the stub. Run with the project venv, e.g. `\.venv\Scripts\python.exe practice/phase-8/agent_loop.py`.

| Exercise | Goal | Done when |
|---|---|---|
| [`agent_loop.py`](agent_loop.py) · [doc](../../docs/phase-8/00-agents-tools-mcp.md) | Build a minimal tool-calling agent loop — no real LLM required. | Asking "what is 12*9?" routes to `calculator`, the loop executes it, and the final answer contains `108`; asking "what time is it?" routes to `current_time` and returns a timestamp. Both paths flow through the same perceive → decide → act → observe loop. |
| [`reward_ranking.py`](reward_ranking.py) · [doc](../../docs/phase-8/01-advanced-training.md) | Build a toy reward model and use it to rank candidate responses, mirroring what RLHF/DPO optimize. | The ranking matches your own intuition of "best" for your 5 candidates, the top pick contains the keyword and no banned words, and you can explain in a sentence how this score maps to the reward model that RL optimization (or DPO's preference signal) pushes the policy toward. |
| [`spec_decoding.py`](spec_decoding.py) · [doc](../../docs/phase-8/02-efficient-inference.md) | Simulate speculative decoding and measure the speedup over one-token-at-a-time generation. | You generate a fixed target sequence both ways, report a speedup factor (baseline target-calls ÷ speculative target-calls), and a rejected draft token is handled correctly — accepted tokens before it are kept, the verifier's corrected token replaces the rejection, and the final sequence is identical to the one-at-a-time output. |
