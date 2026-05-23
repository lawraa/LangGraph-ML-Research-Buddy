# LangGraph ML Experiment & Code Review Agent

A production-style **LangGraph** agent that reads an ML/RL experiment repo
(code + training logs + paper draft / README) and produces an engineering /
research review with citations, issue detection, a reward-hacking audit, and a
human-in-the-loop approval checkpoint.

This is not a chatbot. It is a stateful multi-agent workflow that demonstrates
the LangGraph features companies actually care about:

| LangGraph feature              | Where it's used                                      |
| ------------------------------ | ---------------------------------------------------- |
| `StateGraph` + typed state     | `agent/state.py`, `agent/graph.py`                   |
| Conditional edges              | route on missing logs, severe issues, critic verdict |
| Tool calling                   | `agent/tools/` (repo + CSV log tools)                |
| Multi-agent workflow           | planner / log analyst / claim checker / RH auditor / critic / writer |
| Checkpointing & durable exec   | `SqliteSaver` in `agent/graph.py`                    |
| Human-in-the-loop              | `interrupt()` in `agent/nodes/human_review.py`       |
| Retry / reflection loop        | critic → claim_checker loop (bounded)                |
| Structured outputs             | Pydantic models in every analyst node                |
| Streaming progress updates     | `cli.py` and `/review/.../stream` SSE endpoint       |
| Pluggable LLM provider         | Anthropic / OpenAI / Ollama via `agent/llm.py`        |
| Full prompt+response tracing   | `agent/tracing.py` → `traces/<thread>/` per run       |

## Architecture

```
            ┌──────────┐
            │ planner  │
            └────┬─────┘
                 ▼
          ┌─────────────┐
          │ repo_reader │
          └──────┬──────┘
                 │ (conditional: has logs?)
        ┌────────┴────────┐
        ▼                 ▼
 ┌──────────────┐    ┌──────────────┐
 │ log_analyzer │    │ claim_checker │◀──────────┐
 └──────┬───────┘    └──────┬───────┘            │
        └─────► claim_checker                    │
                       ▼                         │
            ┌─────────────────────────┐          │
            │ reward_hacking_auditor  │          │
            └────────────┬────────────┘          │
                         ▼                       │
                   ┌──────────┐                  │
                   │  critic  │──── needs more ──┘
                   └────┬─────┘
                        ▼
              ┌──────────────────┐
              │  human_review    │  ← interrupt()
              └────┬──────┬──────┘
       approved   │      │  edit            reject ──► END
                  ▼      └─► critic
          ┌──────────────┐
          │ final_report │ ──► END
          └──────────────┘
```

> A live Mermaid version of this graph, including every node's actual prompts
> and responses, is generated on every run — see [Tracing](#tracing) below.

## Setup

```bash
# 1. Install
python3 -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# edit .env and pick a provider (anthropic / openai / ollama)
```

### Switching LLM providers

The agent supports **Anthropic**, **OpenAI** (including any OpenAI-compatible
endpoint — Azure OpenAI, Together, Groq, OpenRouter, local vLLM, etc.), and
**Ollama** (local, no API key). Set `LLM_PROVIDER` in your `.env`:

```ini
# --- Anthropic (default) ---
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-sonnet-4-5

# --- OpenAI ---
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
# Optional override for OpenAI-compatible endpoints:
# OPENAI_BASE_URL=https://api.together.xyz/v1

# --- Ollama (runs locally; no API key needed) ---
# Install Ollama from https://ollama.com, then:
#   ollama pull llama3.1:8b      # or any model that supports tool calling
#   ollama serve                 # if not already running
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.1:8b
OLLAMA_BASE_URL=http://localhost:11434
```

> **Ollama note:** the agent uses `with_structured_output(...)` for most nodes,
> which depends on the model supporting tool/function calling. Pick a model
> that does — `llama3.1`, `qwen2.5`, `mistral-nemo`, etc. Tiny models without
> tool-calling support (`gemma:2b`, etc.) will fail at the structured-output
> step.

No other code changes are required — all three providers go through
`agent/llm.py` and expose the same `.invoke()` / `.with_structured_output()`
interface.

## Run on the included sample experiment

The repo ships with a fake but realistic experiment in
`sample_data/example_experiment/` containing:

- a paper/README that claims "100% success rate", "25% sample efficiency gain",
  trained with a **single seed**
- a `train.py` with a reward-shaping function that is **unbounded** (textbook
  reward-hacking risk)
- a `results.csv` where `mean_reward` explodes while `episode_length` collapses
  (a typical reward-hacking footprint)

```bash
python cli.py \
    --repo sample_data/example_experiment \
    --request "Review this RL experiment for reward hacking, unsupported claims, unstable runs, and missing baselines." \
    --thread demo-001
```

You'll see streaming node updates. When severe issues are found, the run pauses
at the `human_review` node and prints something like:

```
=== HUMAN REVIEW REQUIRED ===
{
  "stage": "human_review",
  "summary": "Found 6 total issues (4 severe).",
  "issues": [ ... ],
  "question": "Approve final report? Reply with one of: approved / edit / reject"
}
=============================
Decision [approved / edit / reject] (default: approved):
```

Pick `approved` to generate the final report, `edit` to run another critic
pass with extra feedback, or `reject` to stop here.

### Resume an interrupted run

The graph is checkpointed in `checkpoints.sqlite`. If you kill the process or
disconnect, just re-run with the same `--thread`:

```bash
python cli.py --repo sample_data/example_experiment --thread demo-001
# [resuming thread demo-001 at: ('human_review',)]
```

## Tracing

Every CLI run writes four artifacts into `traces/<thread_id>/`:

| File          | What's in it                                                                 |
| ------------- | ---------------------------------------------------------------------------- |
| `trace.json`  | Every LLM call: system + human messages, the assistant response, structured `tool_calls` (for structured-output nodes), the LangGraph node that issued it, step number, duration, model. |
| `report.md`   | Human-readable run report with the **Mermaid graph embedded** and a **"LLM calls per node"** section showing prompts & responses inline. |
| `graph.mmd`   | Raw Mermaid source for the workflow graph.                                   |
| `graph.png`   | PNG render of the graph (best-effort via mermaid.ink).                       |

Open `traces/<thread_id>/report.md` in any Mermaid-aware markdown viewer
(VS Code, GitHub, Obsidian) and you'll see the diagram with each node's
actual prompts and responses for that run.

The tracer (`agent/tracing.py`) is a `BaseCallbackHandler` attached via
`RunnableConfig.callbacks`, so it captures real calls from `ChatAnthropic`,
`ChatOpenAI`, and `ChatOllama` automatically.

Pass `--trace-dir <path>` to change the output location.

## Run as a FastAPI service

```bash
uvicorn api.server:app --reload --port 8000
```

Endpoints:

| Method | Path                              | Purpose                                   |
| ------ | --------------------------------- | ----------------------------------------- |
| POST   | `/review`                         | start a new review                        |
| GET    | `/review/{thread_id}/state`       | inspect current state + pending interrupt |
| POST   | `/review/{thread_id}/approve`     | submit human-review decision, resume      |
| GET    | `/review/{thread_id}/stream`      | SSE replay of checkpoint history          |

Example:

```bash
curl -X POST http://localhost:8000/review \
  -H 'content-type: application/json' \
  -d '{"repo_path": "sample_data/example_experiment"}'
# -> {"thread_id": "run-ab12cd34", "interrupted": true, ...}

curl http://localhost:8000/review/run-ab12cd34/state | jq

curl -X POST http://localhost:8000/review/run-ab12cd34/approve \
  -H 'content-type: application/json' \
  -d '{"status": "approved"}'
# -> {"interrupted": false, "final_report": "# Experiment Review\n..."}
```

## Use it on your own repo

```bash
python cli.py \
    --repo /path/to/your/experiment \
    --request "Audit this experiment for X, Y, Z" \
    --thread my-real-run
```

The agent expects to find one or more of: `.md` / `.tex` papers or READMEs,
`.csv` training logs, and Python source. It will gracefully skip any kind that
isn't present.

## What the planted sample is designed to surface

Run the demo and the agent should flag, in order of severity:

1. **Reward hacking risk** — `triggered_correction` adds an unbounded bonus
   when advantage exceeds a threshold; the policy can learn to inflate value
   estimates to harvest it. The CSV shows reward exploding from ~200 to ~480
   while `episode_length` collapses from ~170 to ~25 — classic specification
   gaming.
2. **Single-seed claim** — paper claims "100% success rate" and "25% sample
   efficiency gain" from one seed (seed=42).
3. **Unfair baseline** — vanilla PPO with no tuning compared against a tuned
   TC-PPO.
4. **No variance reporting** — only one CSV; std across runs is unknown.

## Verification

Two scripts run the full graph without burning API credits:

```bash
# End-to-end smoke test (graph topology + HITL interrupt + resume + final node)
python scripts/smoke_test.py

# Same, but invokes the actual cli.run() function and emits trace artifacts
python scripts/verify_trace.py
```

Both use a stubbed LLM so they pass with no API key. The trace recorder is
additionally verified against a real `BaseChatModel` (`FakeListChatModel`) to
confirm the LangChain callback path captures messages, responses, and the
LangGraph node attribution.

## Layout

```
agent/
  state.py            # TypedDict AgentState + Pydantic schemas
  graph.py            # StateGraph wiring + SqliteSaver helper
  llm.py              # provider dispatch: anthropic / openai / ollama
  tracing.py          # TraceRecorder callback + report writer
  nodes/              # one file per graph node
  tools/              # @tool-decorated file + CSV utilities
api/
  server.py           # FastAPI surface for the same graph
sample_data/
  example_experiment/ # fake repo with planted issues
scripts/
  smoke_test.py       # graph-topology verification (no API key)
  verify_trace.py     # exercise cli.run() and inspect trace output
cli.py                # streaming CLI w/ HITL prompt + resume + tracing
requirements.txt
.env.example
traces/               # per-run trace.json + report.md + graph.{mmd,png}  (gitignored)
checkpoints.sqlite    # durable graph state                                (gitignored)
```
