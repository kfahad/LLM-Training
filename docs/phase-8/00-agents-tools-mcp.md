# 8.1 — Agents, Tool Use & MCP

> An LLM on its own is a text predictor. An *agent* is that same model wrapped in a loop that lets it act on the world, see what happened, and decide what to do next.

This doc covers what turns a model into an agent, how tool calling works, the ReAct pattern, planning and multi-agent setups, and the Model Context Protocol (MCP) — the emerging standard for connecting models to tools and data.

## What makes an LLM an "agent"?

A plain chat completion is one-shot: prompt in, text out. An agent runs a loop:

1. **Perceive** — read the goal and the current state (conversation, tool results, files).
2. **Reason** — decide the next step. Often "I need information X" or "I should do action Y."
3. **Act** — emit a structured action (a tool call), which *your code* executes.
4. **Observe** — feed the result back into the context and loop.

The loop ends when the model decides it is done (it stops asking for tools and returns a final answer) or when you hit a safety limit on iterations.

```text
        ┌─────────── observe (tool result) ───────────┐
        ▼                                              │
   [perceive] → [reason] → [act: emit tool call] → [your code runs it]
        ▲                                              │
        └──────────── done? → return final answer ─────┘
```

The model never executes anything itself. It *requests* actions; the harness around it decides whether and how to run them. That separation is the whole security story: you choose which tools exist, validate their inputs, and gate the dangerous ones.

## Tool / function calling

Tool calling is the mechanism that lets a model "do" things. The flow has three parts:

1. You give the model a **tool definition**: a name, a description, and a JSON Schema for its inputs.
2. When the model wants to use it, it emits a **structured call** (tool name + arguments) instead of plain text.
3. **You execute** the function and feed the result back as a tool result. The model continues with that new information.

The model does not run code or hit the network — it produces a structured request, and your code carries it out. This is the same idea introduced for single-turn prompts in [tool calling](../phase-3/01-prompt-engineering.md); an agent just repeats it in a loop.

A small tool definition:

```json
{
  "name": "get_weather",
  "description": "Get the current weather for a city. Call this when the user asks about weather or temperature.",
  "input_schema": {
    "type": "object",
    "properties": {
      "city": { "type": "string", "description": "City name, e.g. 'Paris'" }
    },
    "required": ["city"]
  }
}
```

A good description matters as much as the schema: the model decides *when* to call based on the description, so say what the tool does **and** when to reach for it.

## The agent loop in pseudocode

```python
messages = [{"role": "user", "content": user_goal}]

while True:
    response = model.generate(messages, tools=tools)

    if response.wants_tool:                  # model emitted a structured call
        result = run_tool(response.tool_name, response.tool_args)  # YOU run it
        messages.append(response.as_assistant_turn())
        messages.append({"role": "tool", "content": result})
        continue                             # observe → loop again

    break                                    # no tool requested → done

final_answer = response.text
```

Two details that bite beginners: always append the model's tool-call turn *and* the tool result before looping (the model needs to see both), and set a max-iterations cap so a confused agent can't loop forever.

## The ReAct pattern

**ReAct** ("Reason + Act") interleaves thinking and doing. Instead of planning everything up front, the model alternates short reasoning steps with tool calls, using each observation to inform the next thought.

```text
Thought: I need the user's current city to answer this.
Action: get_location()
Observation: "Berlin"
Thought: Now I can look up the weather there.
Action: get_weather(city="Berlin")
Observation: "12°C, rain"
Thought: I have what I need.
Answer: It's 12°C and raining in Berlin.
```

Why it works: grounding each step in a real observation keeps the model from hallucinating facts it could have looked up, and the visible "Thought" trace makes the agent's behavior easier to debug. Modern models do this naturally through tool calling and built-in reasoning, but the ReAct framing is still the clearest mental model for *why* the loop exists.

## Planning and multi-agent systems

ReAct is reactive — it decides one step at a time. For longer tasks, two extensions help:

- **Planning.** The agent first drafts a plan ("1. find the file, 2. edit it, 3. run tests"), then executes step by step, re-planning when something fails. This keeps long tasks coherent instead of drifting.
- **Multi-agent systems.** Split work across specialized agents. A common shape is an *orchestrator* that delegates subtasks to *sub-agents* (e.g. a "researcher" and a "writer"), then combines their results. Sub-agents get their own focused context, which keeps each one's prompt small and on-task.

| Shape | When it helps | Cost |
|---|---|---|
| Single ReAct agent | Most tasks; quick to build | Can lose the thread on long jobs |
| Planner + executor | Long, multi-step tasks | More tokens, more latency |
| Orchestrator + sub-agents | Parallel or independent workstreams | Coordination overhead; harder to debug |

Reach for multi-agent setups only when the task genuinely fans out. A single well-prompted agent handles more than people expect, and every extra agent adds coordination cost. Retrieval-heavy agents that plan their own searches are covered in [agentic RAG](../phase-6/02-agentic-and-graph-rag.md).

## The Model Context Protocol (MCP)

Every tool you wire up by hand is custom glue: a schema, an executor, error handling. If every app re-implements "connect to GitHub" or "query this database," that work is duplicated everywhere.

**MCP (Model Context Protocol)** is an open standard, introduced by Anthropic, that fixes this. An **MCP server** exposes tools, data (resources), and prompt templates over a uniform protocol; any **MCP client** (an agent, an IDE, a chat app) can connect and discover what's available — no bespoke integration per pairing.

```text
   ┌──────────────┐         MCP          ┌────────────────────┐
   │  Agent /     │ ◄──────────────────► │  MCP server        │
   │  MCP client  │   (tools, resources, │  (GitHub, Postgres,│
   └──────────────┘    prompts)          │   filesystem, ...) │
                                         └────────────────────┘
```

The win is the same "USB-C for tools" idea: write a server once, and any MCP-aware model can use it. Build a Postgres MCP server and every MCP client gets database access for free. It cleanly separates *what a capability is* from *which model uses it*.

## Frameworks

You rarely write the loop from scratch. Common building blocks:

- **LangGraph** — models agents as graphs of nodes and edges, giving explicit control over state, branching, and cycles. Good when you want the control flow to be visible and testable.
- **Claude Agent SDK / OpenAI Agents SDK** — provider SDKs that handle the tool-call loop, tool definitions, and MCP connections for you, so you focus on tools and prompts rather than plumbing.

Pick the lightest thing that does the job: an SDK's built-in tool runner for straightforward agents, a graph framework when control flow gets genuinely complex.

## Why it matters for LLMs/RAG

Agents are how an LLM stops being a text box and starts being a system that *retrieves, acts, and verifies*. In RAG specifically, an agentic loop lets the model decide *what* to search for, read the results, and search again — instead of relying on one fixed retrieval pass. Tool calling is the bridge from "knows about the world" to "can change the world," and MCP makes those tools portable across every model and app you build. Get the loop and the tool surface right and most of agent quality follows.

## Common mistakes

- **Letting the model "run" tools.** The model only *requests* actions; your harness executes them. Forgetting this is where security holes appear — always validate inputs and gate destructive tools (sending email, deleting data) behind confirmation.
- **No iteration cap.** A confused agent will loop forever. Always bound the loop and surface a clear failure when the cap is hit.
- **Dropping turns from context.** You must append both the model's tool-call turn and the tool result before looping; skip either and the model loses track of what it did.
- **Vague tool descriptions.** "weather" tells the model nothing about *when* to call. Be prescriptive: "Call this when the user asks about current temperature or conditions."
- **Reaching for multi-agent too early.** Coordination overhead is real. Start with one agent and split only when the task truly fans out.
- **Treating MCP as a vendor feature.** It's an open protocol — a server you write works across MCP-aware clients, not just one app.

---

## 🛠️ Practice Activity
**Goal:** Build a minimal tool-calling agent loop — no real LLM required.

**Build it yourself:** Define two Python tools, `calculator(expr)` and `current_time()`, then write a tiny mock "router" that reads a question string and decides which tool to call using simple rules (e.g. digits or math symbols → calculator, the word "time" → current_time). Run the chosen tool, feed its result back into the loop as an observation, and emit a final natural-language answer. The router stands in for the model's decision so no API key or GPU is needed.

**Where:** `practice/phase-8/agent_loop.py` (do NOT create the file — the learner will).

**Done when:** Asking "what is 12*9?" routes to `calculator`, the loop executes it, and the final answer contains `108`; asking "what time is it?" routes to `current_time` and returns a timestamp. Both paths flow through the same perceive → decide → act → observe loop.

**Stretch (optional):** Replace the mock router with a real tool-calling model so the model — not your `if`/`else` rules — chooses the tool, keeping the same tool functions and loop.

> Implement it yourself before looking at any reference — the struggle is the point.
