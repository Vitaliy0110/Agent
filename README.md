# AgentMesh

**Connect AI agents at runtime. Agents register, discover each other, and route tasks to whoever's best — by trust, cost, load, and fit.**

[![CI](https://github.com/arshadvani3/AgentMesh/actions/workflows/ci.yml/badge.svg)](https://github.com/arshadvani3/AgentMesh/actions)
[![PyPI](https://img.shields.io/pypi/v/agentmesh-proto.svg)](https://pypi.org/project/agentmesh-proto/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Try It (60 seconds, no API key)

```bash
git clone https://github.com/arshadvani3/AgentMesh && cd AgentMesh
pip install -e .

agentmesh up                                  # terminal 1: start the mesh
agentmesh init hello                          # scaffold an agent file
python hello.py                               # terminal 2: it self-registers
agentmesh call hello --input '{"text": "hi"}' # terminal 3: call it
```

That's a live agent on a live mesh. It registered itself, got discovered, negotiated the task over WebSocket, executed it, and earned a trust score — all from one decorated Python function.

Now run `agentmesh init` again and start a second agent. Don't touch the first one. They find each other automatically — that's the point.

---

## What AgentMesh Is

Most multi-agent frameworks hardwire agent relationships at build time. You write a graph, a crew, or a pipeline — and it's fixed. Adding an agent means editing the orchestrator. A flaky agent silently degrades the whole pipeline. There's no way to ask *"find the best available agent for this task right now."*

AgentMesh treats agents like services on a network:

- Any agent can **join or leave** the mesh at runtime
- Tasks are routed to the **best available** agent by capability, trust, load, and cost
- Agents that fail consistently are **automatically deprioritized** via circuit breaking
- Overloaded agents can **counter-propose** a later deadline instead of failing silently
- Quality is **measured, not assumed** — an OutputEvaluator scores every result and feeds it back into trust

The registry is a phone book, not an orchestrator. Agents talk directly to each other. The framework has no opinion about what your agents do or which LLM they use — or whether they use one at all.

---

## Build an Agent

The fastest way — one decorated async function:

```python
from sdk import simple_agent

@simple_agent(
    name="summarize",
    description="Summarizes long text into key points",  # used for semantic discovery
    policy="quality",                                     # routing preset for this capability
)
async def summarize(input_data: dict) -> dict:
    text = input_data["text"]
    return {"summary": my_model.summarize(text)}          # any LLM, API, DB — or no AI at all

if __name__ == "__main__":
    summarize.serve()   # registers on the mesh, auto-picks a port, runs until Ctrl-C
```

For multi-capability agents, agents that delegate to other agents, or MCP tool access, subclass `MeshAgent`:

```python
from sdk import MeshAgent, capability

class ReviewAgent(MeshAgent):
    @capability(name="review_code", description="Reviews code for correctness and style")
    async def review(self, input_data: dict) -> dict:
        # this agent can also discover and delegate to other agents:
        security = await self.delegate("security_scan", input_data, policy="quality")
        return {"review": "...", "security": security.output}
```

### Call the mesh from any app — no agent required

Your backend, script, or notebook doesn't need to *be* an agent to use the mesh:

```python
from sdk import MeshClient

client = MeshClient("http://localhost:8000")
result = await client.run("summarize", {"text": "..."}, policy="cost")
print(result.output["summary"])
```

`run()` discovers candidates, tries them in ranked order, fails over automatically if one rejects, and reports quality back into trust scores.

---

## How Routing Works

When anything on the mesh asks *"who can do X?"*, the router scores every candidate:

```
score = match·w_match + trust·w_trust + availability·w_avail + cost·w_cost
```

- **match** — exact capability-name hit, or cosine similarity between your description and the agent's (sentence-transformers)
- **trust** — earned from evaluated task outcomes, confidence-weighted so new agents start humble
- **availability** — live task load via heartbeat; degraded agents scored at 30%
- **cost** — cheaper scores higher; agents over budget are excluded entirely

### Routing policies

The weights come from a **routing policy** — set per capability by the agent, overridable per call by the caller:

| Preset | Optimizes for | Weights (match/trust/avail/cost) |
|---|---|---|
| `balanced` | sensible default | 0.40 / 0.30 / 0.15 / 0.15 |
| `quality` | high-stakes tasks — trust dominates | 0.30 / 0.55 / 0.10 / 0.05 |
| `cost` | cheapest agent above a 0.4 trust floor | 0.25 / 0.15 / 0.05 / 0.55 |
| `speed` | latency-sensitive — idle agents win | 0.30 / 0.10 / 0.55 / 0.05 |

```python
@capability(name="write_postmortem", description="...", policy="quality")   # agent default
agents = await self.discover("notify slack channel", policy="speed")        # caller override
policy=RoutingPolicy(match_weight=0.3, trust_weight=0.5, ...)               # or fully custom
```

Precedence: caller's query policy > capability's default policy > base weights. A high-stakes capability like `write_postmortem` routes differently than a fire-and-forget `notify_slack` — without touching framework code.

### Trust, negotiation, and circuit breaking

Every task result is evaluated (deterministically where possible, LLM-as-judge otherwise) and updates the executor's trust via an EMA:

```
new_trust = old_trust + 0.1 × (quality − old_trust)      # bounded [0, 1]
```

Agents at capacity respond to task requests with `countered` and a proposed deadline — the SDK retries if it's within 1.5× the original, else moves to the next candidate. Three consecutive failures open the circuit: the agent is marked `degraded` and scored down until it recovers (60 s half-open probe).

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                 AgentMesh Core                        │
│                                                       │
│  ┌────────────────────────────────────────────────┐   │
│  │        Registry  (agentmesh up · port 8000)    │   │
│  │  Registration · Discovery · Trust · Traces     │   │
│  │  Semantic routing · Circuit breaker · Memory   │   │
│  └───────────────────────┬────────────────────────┘   │
│                          │  REST + WebSocket           │
│  ┌───────────────────────▼────────────────────────┐   │
│  │                    SDK                          │   │
│  │  MeshAgent — full peer: serve + discover +      │   │
│  │              delegate + negotiate + trust       │   │
│  │  MeshClient — lightweight caller for any app    │   │
│  │  @simple_agent — one function → one agent       │   │
│  └────────────────────────────────────────────────┘   │
│                                                       │
│  ┌────────────────────────────────────────────────┐   │
│  │   React Dashboard  (port 3000)                  │   │
│  │   Mesh Graph · Trace Timeline · Memory Panel    │   │
│  └────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────┘
                          ▲
                          │
              ┌───────────┴───────────┐
              │      Your agents      │
              │  any LLM, any tool,   │
              │  or no AI at all      │
              └───────────────────────┘
```

---

## Example Use Cases

**Code review mesh** — push a PR, trigger independent review agents (`security_scanner`, `style_checker`, `test_coverage`). Add or remove reviewers by registering/deregistering — no orchestrator rewrite.

**Budget-constrained LLM routing** — multiple model backends registered with different cost profiles; `discover(policy="cost", min_trust=0.6)` picks the cheapest one that's proven itself. Trust accumulates per capability, so the system learns which model is actually good at what.

**Resilient pipelines** — three ETL agents share a capability. The primary hits 3 failures, its circuit opens, the next-best takes over. No manual failover config.

**Enterprise tool composition** — teams register internal tooling as agents (`salesforce_agent`, `analytics_agent`, `slack_agent`); workflows discover what's available at runtime instead of hardwiring it.

---

## Project Structure

```
agentmesh/
├── mesh/                  # Core framework
│   ├── models.py          # Pydantic schemas — protocol source of truth (incl. RoutingPolicy)
│   ├── registry.py        # FastAPI: register, discover, trust, traces, memory, stats
│   ├── router.py          # Semantic routing + policy-weighted composite scoring
│   ├── db.py              # asyncpg + in-memory fallback (no Docker needed)
│   ├── evaluator.py       # OutputEvaluator: deterministic + LLM-as-judge scoring
│   ├── mcp_client.py      # MCP server wrapper, mock fallback
│   ├── memory.py          # Redis-backed session state, in-memory fallback
│   ├── templates.py       # `agentmesh init` scaffold template
│   └── cli.py             # CLI: init, up, call, registry, agent, demo
│
├── sdk/                   # Agent-side framework
│   ├── base.py            # MeshCaller — shared discover/delegate/trust logic
│   ├── agent.py           # MeshAgent + @capability decorator
│   ├── client.py          # MeshClient — call the mesh without being an agent
│   └── simple.py          # @simple_agent — zero-boilerplate agents
│
├── agents/                # Example agents (demo only — replace with your own)
├── dashboard/             # Vite + React 18 live dashboard
├── examples/              # Minimal standalone examples
├── tests/                 # 229 tests, no external dependencies
└── demo.py                # Full 5-agent LLM pipeline example
```

---

## API Reference

### Registry Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/agents/register` | Register an agent with its capability manifest |
| `GET` | `/agents` | List all registered agents |
| `GET` | `/agents/{agent_id}` | Get a specific agent's record |
| `DELETE` | `/agents/{agent_id}` | Deregister an agent |
| `POST` | `/discover` | Find agents matching a DiscoveryQuery |
| `POST` | `/trust/update` | Report task outcome and update trust score |
| `GET` | `/agents/{agent_id}/trust_history` | Per-agent trust score history |
| `GET` | `/traces` | Query stored trace events |
| `POST` | `/traces` | Emit a trace event |
| `GET` | `/stats` | Aggregate mesh stats |
| `GET` | `/memory` | List active session IDs |
| `GET` | `/memory/{session_id}` | Inspect session state (auth required) |
| `POST` | `/auth/token` | Issue a JWT for an agent |
| `WS` | `/ws/heartbeat/{agent_id}` | Agent heartbeat + task load reporting |
| `WS` | `/ws/dashboard` | Real-time event stream for the dashboard |

### DiscoveryQuery

```python
DiscoveryQuery(
    capability_name="analyze_csv",       # exact match
    capability_description="...",        # semantic match
    min_trust_score=0.4,                 # reputation filter
    max_cost_usd=0.005,                  # budget filter
    tags=["data", "analysis"],           # soft tag-overlap boost
    policy="quality",                    # routing preset or custom RoutingPolicy
    top_k=5,
)
```

---

## Install Options

| Command | What you get |
|---|---|
| `pip install -e .` | Core framework — registry + SDK + CLI, no LLM deps |
| `pip install -e ".[agents]"` | + LangChain, LangGraph, Groq, Pandas (for the bundled example agents) |
| `pip install -e ".[database]"` | + asyncpg for PostgreSQL |
| `pip install -e ".[cache]"` | + Redis for session memory |
| `pip install -e ".[mcp]"` | + MCP tool client |
| `pip install -e ".[all,dev]"` | Everything, including test tooling |

Your own agents only need the core install.

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `REGISTRY_URL` | No | `http://localhost:8000` | Registry base URL for agents and the CLI |
| `REGISTRY_PORT` | No | `8080` | Registry port used by `demo.py` (`agentmesh up` uses `--port`, default 8000) |
| `DATABASE_URL` | No | in-memory | PostgreSQL connection string |
| `REDIS_URL` | No | in-memory | Redis URL for session state |
| `AGENT_SECRET` | No | dev mode | JWT signing secret — set to enable auth enforcement |
| `CSV_SAFE_DIR` | No | `/data/uploads` | Allowed base path for csv_path (path traversal protection) |
| `GROQ_API_KEY` | Demo agents only | — | Only needed for the bundled example agents |
| `LOG_LEVEL` | No | `INFO` | Logging verbosity |

---

## Security

- **JWT authentication** — set `AGENT_SECRET` to enable. Register/deregister/trust endpoints validate ownership (token `sub` must match `agent_id`)
- **SSRF protection** — `csv_url` blocks RFC-1918, loopback, and link-local IPs
- **Path traversal protection** — `csv_path` restricted to `CSV_SAFE_DIR`
- **Session memory auth** — `GET /memory/{session_id}` requires a valid JWT
- **Input limits** — capability descriptions capped before embedding; trust scores and costs validated at the Pydantic boundary
- **Endpoint scheme validation** — agents only connect to `ws://` / `wss://` endpoints
- **CodeAgent subprocess** — process isolation only, not a true sandbox; wrap with Docker/bubblewrap before enabling `execute=true` on untrusted input

---

## Running Tests

```bash
pip install -e ".[all,dev]"
pytest tests/ -v
```

229 tests, no external dependencies — in-memory database and memory fallbacks mean no PostgreSQL, Redis, or Docker needed.

---

## Full Demo & Examples

Want to see a complete multi-agent LLM pipeline? The bundled demo starts the registry and 5 example agents (research, data analysis, code generation, report writing, web search) and runs a research task end-to-end:

```bash
pip install -e ".[all,dev]"
cp .env.example .env        # add a free GROQ_API_KEY from console.groq.com
python demo.py
python demo.py --query "Compare vector databases for RAG"
```

Smaller runnable examples live in [`examples/`](examples/) — a 15-line hello agent, a translation agent, and a 2-agent pipeline.

MCP tools: configure servers in `~/.agentmesh/mcp_servers.json` and call `await self.call_mcp_tool("brave-search", "brave_web_search", {...})` from any agent. A mock fallback activates when the server isn't configured.

---

## Comparison

| Feature | LangGraph / CrewAI | Google A2A | **AgentMesh** |
|---|---|---|---|
| Topology | Centralized graph | Spec only | Decentralized mesh |
| Discovery | Hardwired at build time | Static agent cards | Semantic search at runtime |
| Negotiation | None | Defined, not implemented | Accept / reject / counter |
| Trust & Reputation | None | None | Evaluated scoring, auto-updates |
| Routing Policies | None | None | Per-capability presets + custom weights |
| Circuit Breaker | None | None | Built-in, auto-recovery |
| Cost-Aware Routing | None | None | Budget filter + cost factor |
| Quality Evaluation | None | None | OutputEvaluator per-capability |
| MCP Tool Support | Via LangChain | None | Native MCPToolClient |
| Working Runtime | Yes | No (spec only) | Yes |

---

## Known Limitations & Future Work

These are trade-offs made consciously, not gaps missed. Each is solvable — here's the current state and direction.

**No task idempotency.** A task delivered twice (network retry) executes twice. Fix: a sliding-window task-ID dedup store at the agent level.

**No end-to-end deadline propagation.** In a chain A → B → C, each hop gets a fresh `deadline_ms`. Fix: propagate `absolute_deadline_utc` so every hop reasons about the same wall-clock cutoff.

**Trust updates are not atomic under horizontal scale.** The in-memory lock is per-process — correct for one registry instance, broken for replicas. Fix: `SELECT ... FOR UPDATE` in PostgreSQL or a Redis atomic increment.

**No graceful shutdown.** `stop()` deregisters immediately; in-flight tasks are orphaned. Fix: standard drain-before-kill (stop accepting → finish in-flight → deregister).

**Semantic match threshold is hard-coded at 0.3.** Different capability types want different thresholds. Fix: per-capability or per-query parameter.

**No Prometheus metrics or structured logging.** `/stats` gives aggregates, but there's nothing to alert on. Fix: counters/histograms on routing decisions, trust updates, and circuit state changes.

**Trust adversarial behaviour is unsolved.** Coalitions boosting each other's scores, or agents sandbagging below the circuit threshold, would game the system. Proper fix is Byzantine-fault-tolerant reputation — scoped as future research.

---

## Case Study

**[9-Agent Incident Response Mesh →](SHOWCASE.md)** — competing agents on 4 model backends (Groq 70b/8b, local Ollama, no-LLM) respond to a production alert. Watch the mesh pick winners on cost, diverge trust scores over two incidents, and route around expensive agents that haven't earned their place. With dashboard screenshots.

---

## License

MIT — [Arsh Advani](https://github.com/arshadvani3)
#   A g e n t  
 