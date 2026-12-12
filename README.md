# agno-mind

[![CI](https://github.com/theastraway/agno-mind/actions/workflows/ci.yml/badge.svg)](https://github.com/theastraway/agno-mind/actions/workflows/ci.yml)

Long-term memory for [Agno](https://github.com/agno-agi/agno) agents, backed by
[MIND](https://m-i-n-d.ai), a persistent memory and knowledge graph for AI agents.

What an Agno agent learns in MIND is also there for every other agent and app connected to the
same MIND account, such as Claude, Cursor or an n8n workflow. The reverse is true too.

The package has two parts:

- **`MindTools`**, an Agno `Toolkit` with `mind_query`, `mind_remember` and `mind_context`.
  Agents use them to read from and write to the MIND knowledge graph. Each tool has a native
  async variant for `agent.arun()`.
- **`MindKnowledge`**, an Agno knowledge source (it implements `KnowledgeProtocol`). Pass it as
  `knowledge=` and the agent's built-in knowledge search, or `add_knowledge_to_context`, reads
  from MIND.

## Install

```bash
pip install agno-mind
```

It needs `agno>=2.5` and Python 3.10 to 3.13. You also need a MIND API key, which starts with
`mind_`. Create one at [m-i-n-d.ai/developer](https://m-i-n-d.ai/developer)
(Settings → Developer → API Keys).

```bash
export MIND_API_KEY=mind_...
```

## Quickstart

```python
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno_mind import MindTools

agent = Agent(
    model=OpenAIChat(id="gpt-4o"),
    tools=[MindTools()],  # mind_query, mind_remember, mind_context
    instructions="Check MIND before you answer and save what you learn.",
    markdown=True,
)

agent.print_response("What do we know about Dana's renewal? Save any new decision to MIND.")
```

| Tool | What it does | MIND endpoint |
| --- | --- | --- |
| `mind_query` | Searches the knowledge graph and returns the retrieved context with sources. It is retrieve-only, so it uses no MIND credits. | `POST /developer/v1/query` |
| `mind_context` | Loads the user's identity, rules, priorities and recent activity. | `POST /developer/v1/context` |
| `mind_remember` | Stores a private entry. | `POST /developer/v1/entries` |

`MindTools` options:

| Option | Default | What it does |
| --- | --- | --- |
| `api_key` / `base_url` / `client` | `MIND_API_KEY` env | How to reach MIND. `base_url` falls back to `MIND_BASE_URL`, then `https://m-i-n-d.ai`. |
| `enable_query` / `enable_remember` / `enable_context` / `all` | all on | Which tools the agent gets. `MindTools(enable_remember=False)` gives a read-only agent. |
| `default_tags` | `["agno"]` | Tags added to every entry `mind_remember` stores. |
| `folder` | MIND files it | The MIND folder for entries, as an id, a name or a `Parent/Child` path. |
| `max_context_tokens` | `8000` | Retrieval ceiling for `mind_query`. |
| `add_instructions` | `True` | Adds a short guide on when to call each tool to the system prompt. |

Tool errors (a bad key, MIND unreachable) come back to the model as an `Error: ...` string, so a
run does not crash.

## MIND as the agent's knowledge

```python
from agno.agent import Agent
from agno_mind import MindKnowledge

agent = Agent(
    knowledge=MindKnowledge(),
    search_knowledge=True,  # the agent calls search_knowledge_base, which queries MIND
)

# Or inject MIND context into every user message instead of letting the agent decide:
agent = Agent(knowledge=MindKnowledge(), add_knowledge_to_context=True, search_knowledge=False)
```

Each search is one retrieve-only MIND query. MIND returns one assembled context block from its
graph and document store, so a search yields a single `Document` whose `meta_data["sources"]` lists
the MIND sources. `MindKnowledge` is read-only; add `MindTools` to let the agent save memories.

| `MindKnowledge` option | Default | What it does |
| --- | --- | --- |
| `api_key` / `base_url` / `client` | `MIND_API_KEY` env | How to reach MIND. |
| `mode` | server default | MIND search mode: `mix`, `hybrid`, `global`, `local` or `naive`. |
| `max_context_tokens` | `6000` | Retrieval ceiling per search. |
| `instructions` | a short guide | Text added to the system prompt when `search_knowledge` is on. |
| `fail_open` | `True` | If MIND is unreachable, return no documents instead of raising. |

`MindKnowledge()` is also a plain callable, so `Agent(knowledge_retriever=MindKnowledge())` works
too.

## Development

```bash
uv sync --group test --group lint
uv run ruff check . && uv run ruff format --check .
uv run pytest tests/unit_tests --disable-socket --allow-unix-socket
MIND_TEST_API_KEY=mind_... uv run pytest tests/integration_tests -v   # live API
```

## License

MIT. MIND is built by Astra AI. Related packages:
[crewai-mind](https://github.com/theastraway/crewai-mind),
[langchain-mind](https://github.com/theastraway/langchain-mind),
[llama-index-memory-mind](https://github.com/theastraway/llama-index-memory-mind) and the
[MIND MCP server](https://github.com/theastraway/MIND_mcp).

## Release

Releases are published to PyPI from a maintainer's machine, not from GitHub Actions (Actions is turned off on theastraway repos).

1. Bump the version and merge to `main`.
2. Run `~/.claude/scripts/pypi-publish-all.sh agno-mind` on the release Mac. It builds the sdist and wheel, runs `twine check --strict`, uploads with an account-scoped PyPI API token, and confirms the new version on PyPI. A version already on PyPI is skipped.
