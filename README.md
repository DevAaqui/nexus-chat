# Nexus Chat

**A production-shaped AI chat app: one provider-agnostic backend for Claude, OpenAI and local Ollama models, with token streaming, tool use, RAG with citations, memory, structured output, vision, guardrails and cost tracking.**

[![CI](https://github.com/DevAaqui/nexus-chat/actions/workflows/ci.yml/badge.svg)](https://github.com/DevAaqui/nexus-chat/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg?logo=python&logoColor=white)](api/pyproject.toml)
[![Next.js 16](https://img.shields.io/badge/next.js-16-black.svg?logo=next.js)](web/package.json)

Nexus Chat is a full-stack reference implementation of the pieces most LLM products end up needing. The FastAPI backend owns the AI logic behind one `LLMProvider` interface. The Next.js frontend renders the stream as it arrives: tool calls, citations, and per-message latency, token and cost figures.

It runs **with no API keys**. A deterministic `FakeProvider` and a local hashing embedder drive the whole pipeline offline, and the test suite uses them. To get real answers, set `LLM_PROVIDER` to `anthropic`, `openai` or `ollama`.

---

## Concepts demonstrated

| Concept | What it does here | Where |
|---|---|---|
| Provider-agnostic LLM layer | `LLMProvider` ABC with normalized messages, tool calls, usage and stream events. Adapters convert to and from each vendor's wire format | [`api/app/llm/base.py`](api/app/llm/base.py), [`factory.py`](api/app/llm/factory.py) |
| Anthropic (Claude) adapter | Official `anthropic` SDK streaming. Effort control, eager tool-input streaming, server-side refusal fallback, thinking blocks replayed within a tool loop | [`api/app/llm/anthropic_provider.py`](api/app/llm/anthropic_provider.py) |
| OpenAI adapter | Chat Completions streaming that reassembles tool-call fragments; `parse()` for structured output | [`api/app/llm/openai_provider.py`](api/app/llm/openai_provider.py) |
| Ollama (local) adapter | Native `/api/chat` NDJSON streaming, tools, images, and JSON-schema `format` | [`api/app/llm/ollama_provider.py`](api/app/llm/ollama_provider.py) |
| Offline fake model | Deterministic provider that triggers tools, streams words, summarizes and labels conversations | [`api/app/llm/fake_provider.py`](api/app/llm/fake_provider.py) |
| End-to-end token streaming | SSE from FastAPI → `fetch` stream reader → incremental render. Stop button aborts; the partial reply is saved as `stopped` | [`api/app/routers/chat.py`](api/app/routers/chat.py), [`web/src/lib/sse.ts`](web/src/lib/sse.ts), [`web/src/components/ChatApp.tsx`](web/src/components/ChatApp.tsx) |
| Conversation memory | Token-budgeted sliding window. Older turns are folded into a rolling summary by the cheap model, and the cut point only moves forward | [`api/app/memory.py`](api/app/memory.py) |
| Token counting | Fast local estimator for budgeting; authoritative counts come from each provider's usage fields | [`api/app/llm/base.py`](api/app/llm/base.py) (`estimate_tokens`), [`memory.py`](api/app/memory.py) |
| Tool calling + agent loop | Pydantic-typed tools with generated JSON Schema and validated inputs. Parallel execution, iteration cap, errors returned to the model | [`api/app/services/agent.py`](api/app/services/agent.py), [`api/app/tools/`](api/app/tools/) |
| Built-in tools | AST-whitelisted calculator (no `eval`), timezone-aware clock, unit converter, `search_documents` | [`api/app/tools/builtin.py`](api/app/tools/builtin.py), [`search.py`](api/app/tools/search.py) |
| RAG | PDF/TXT/MD loading, sentence-aware chunking with overlap, pluggable embeddings, SQLite + numpy cosine search | [`api/app/rag/`](api/app/rag/) |
| Embeddings (provider-agnostic) | Local feature-hashing embedder (default), OpenAI, Ollama, or sentence-transformers | [`api/app/rag/embeddings.py`](api/app/rag/embeddings.py) |
| Citations | Numbered excerpts with file, page and score, streamed to the UI and shown as expandable sources | [`api/app/rag/retriever.py`](api/app/rag/retriever.py), [`web/src/components/MessageView.tsx`](web/src/components/MessageView.tsx) |
| Structured output | Pydantic `ConversationMeta` (title + tags) via each provider's native structured-output mode, normalized by validators | [`api/app/services/titles.py`](api/app/services/titles.py) |
| Multimodal input | Image upload/paste → base64 → vision content blocks for each provider; stored as attachments | [`api/app/routers/chat.py`](api/app/routers/chat.py), [`web/src/components/Composer.tsx`](web/src/components/Composer.tsx) |
| Personas + temperature | System-prompt presets with default temperatures. The temperature slider is disabled for providers that don't accept it | [`api/app/personas.py`](api/app/personas.py) |
| Guardrails | Input/image/upload limits, a prompt-injection heuristic on retrieved chunks (flagged and wrapped, XML-escaped), per-client token-bucket rate limiting | [`api/app/guardrails.py`](api/app/guardrails.py) |
| Persistence | Conversations, messages, attachments, documents, chunks and request logs in SQLite via SQLModel | [`api/app/models.py`](api/app/models.py), [`api/app/db.py`](api/app/db.py) |
| Observability | Per-request latency, time to first token, tokens and estimated cost. Logged, stored, streamed to the UI, and summarized at `/api/metrics/summary` | [`api/app/observability.py`](api/app/observability.py), [`api/app/routers/meta.py`](api/app/routers/meta.py) |

## Architecture

```mermaid
flowchart LR
    subgraph Browser["Next.js UI (web/)"]
        UI[ChatApp<br/>Composer · MessageView<br/>Documents & usage]
    end

    subgraph API["FastAPI (api/)"]
        R[Routers<br/>/api/chat SSE · /api/documents<br/>/api/conversations · /api/metrics]
        G[Guardrails<br/>limits · rate limit]
        CS[ChatService]
        MEM[Memory<br/>window + rolling summary]
        AG[Agent loop]
        TR[Tool registry<br/>calculator · time · units]
        SD[search_documents]
        RET[Retriever<br/>chunk · embed · screen]
        OBS[Metrics<br/>latency · tokens · cost]
        P{{LLMProvider}}
    end

    subgraph Providers
        A[Anthropic<br/>Claude]
        O[OpenAI]
        L[Ollama<br/>local]
        F[Fake<br/>offline]
    end

    DB[(SQLite<br/>conversations · messages<br/>chunks + vectors · request logs)]

    UI -- "POST /api/chat (JSON)" --> R
    R -- "text/event-stream" --> UI
    R --> G --> CS
    CS --> MEM --> P
    CS --> AG --> P
    AG --> TR
    AG --> SD --> RET --> DB
    CS --> OBS --> DB
    CS --> DB
    P --> A & O & L & F
```

**Request lifecycle (`POST /api/chat`):** validate limits and rate limit, then persist the user turn and its images. Next the memory step plans a context window, summarizing overflow with the cheap model. The agent loop then streams model turns, runs requested tools in parallel, and feeds the results back until the model answers. When it does, citations are emitted and usage and cost recorded; on the first exchange a structured title and tags are generated. Each step is streamed to the UI as an SSE event: `meta`, `memory`, `token`, `tool_call`, `tool_result`, `citations`, `usage`, `title`, `error`, `done`.

For a deeper walkthrough, see **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**. It covers:

- component and dependency diagrams
- sequence diagrams for chat, ingestion and stop/cancel
- the full SSE event protocol and the data model
- the provider abstraction and how to add a provider
- design decisions (ADRs), the production scaling path, and security notes

## Quickstart

### Docker Compose

```bash
cp .env.example .env          # optional: set LLM_PROVIDER and an API key
docker compose up --build
```

Open http://localhost:3000. The API runs on http://localhost:8000 (OpenAPI docs at `/docs`). With no `.env`, it runs in offline demo mode using the fake provider. To use a local Ollama server on the host, set `LLM_PROVIDER=ollama`; compose points `OLLAMA_BASE_URL` at `host.docker.internal`.

### Local development

Requirements: [uv](https://docs.astral.sh/uv/) and Node.js 22.18+.

```bash
# Backend
cd api
uv python install 3.12
uv sync
cp ../.env.example .env        # optional
uv run uvicorn app.main:create_app --factory --reload --port 8000

# Frontend (second terminal)
cd web
npm install
npm run dev                    # http://localhost:3000
```

Try it with the offline provider: *"calculate (12.5 * 4) ^ 2"*, *"convert 10 km to miles"*, *"what time is it in Asia/Kolkata"*. Or upload a document from **Documents & usage** and ask *"according to my documents, …"*.

To use Claude:

```bash
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

## Configuration

All settings are environment variables; see [`.env.example`](.env.example) for the full list.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `fake` | `anthropic`, `openai`, `ollama` or `fake` |
| `ANTHROPIC_API_KEY` | – | Claude API key (the SDK also resolves other standard Anthropic credentials) |
| `ANTHROPIC_CHAT_MODEL` / `ANTHROPIC_FAST_MODEL` | `claude-sonnet-5-5` / `claude-haiku-5-5` | Chat model / model for titles and summaries |
| `ANTHROPIC_EFFORT` | `low` | Reasoning effort for chat turns (`low`…`max`) |
| `ANTHROPIC_REFUSAL_FALLBACK` | `true` | Server-side refusal fallback for the chat model (beta) |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | – | OpenAI or any compatible endpoint |
| `OPENAI_CHAT_MODEL` / `OPENAI_FAST_MODEL` | `gpt-4o-mini` | Any Chat Completions model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_CHAT_MODEL` / `OLLAMA_FAST_MODEL` | `llama3.2` | Use a vision model (e.g. `llama3.2-vision`) for images |
| `EMBEDDING_PROVIDER` | `hashing` | `hashing`, `openai`, `ollama` or `sentence-transformers` |
| `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_TOKENS` | `300` / `50` | Chunking parameters |
| `RAG_TOP_K` / `RAG_MIN_SCORE` | `4` / `0.05` | Retrieval breadth and cosine cut-off |
| `CONTEXT_TOKEN_BUDGET` | `6000` | Token budget for system prompt + summary + window |
| `MEMORY_MIN_RECENT_MESSAGES` | `4` | Messages always kept verbatim |
| `MAX_INPUT_CHARS` / `MAX_UPLOAD_MB` / `MAX_IMAGE_MB` | `16000` / `10` / `5` | Input limits |
| `RATE_LIMIT_PER_MINUTE` / `RATE_LIMIT_BURST` | `30` / `10` | Token bucket per client IP for chat and uploads |
| `DATABASE_URL` | `sqlite:///./data/nexus.db` | Any SQLAlchemy URL |
| `MODEL_PRICING_JSON` | – | Price overrides, `{"model": [input_per_M, output_per_M]}` |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | API base URL baked into the web build |

### Design notes

- **Temperature and Claude.** Current Claude models don't accept sampling parameters, so the Anthropic adapter never sends `temperature`. It exposes `ANTHROPIC_EFFORT` instead, and `/api/config` reports `supports_temperature: false`, which disables the slider in the UI. OpenAI and Ollama honour the slider.
- **Tool history across turns.** Inside one request, the exact provider-native assistant turns are replayed, including Claude's thinking blocks. Across requests, earlier tool calls are stored with the message and fed back as a compact text trailer. This keeps persisted history provider-neutral, so you can switch providers mid-conversation.
- **Untrusted retrieval.** Retrieved text is XML-escaped inside `<search_results>`, and the system prompt marks it as data. Chunks matching injection patterns at ingest time carry a warning attribute and show as *flagged* in the UI. The heuristic is a first line of defence, not a guarantee.
- **Vector store.** Brute-force cosine similarity over an in-memory numpy matrix cached from SQLite. Search is exact and needs no extra infrastructure, which suits a personal document library. Vectors are tagged with the embedder that produced them, so switching embedders never mixes vector spaces.
- **Cost.** Estimates use a built-in price table for the default Claude models plus `MODEL_PRICING_JSON`. Unknown models report "cost n/a" rather than a guess, and local Ollama models are $0.

## Project structure

```
nexus-chat/
├── api/                         FastAPI backend (Python 3.12, uv)
│   ├── app/
│   │   ├── llm/                 LLMProvider + Anthropic / OpenAI / Ollama / Fake adapters
│   │   ├── rag/                 loaders, chunking, embeddings, vector store, retriever
│   │   ├── tools/               tool registry, built-in tools, search_documents
│   │   ├── services/            agent loop, chat orchestration, structured titles
│   │   ├── routers/             chat (SSE), conversations, documents, meta/metrics
│   │   ├── memory.py            sliding window + rolling summary
│   │   ├── guardrails.py        limits, injection heuristic, rate limiting
│   │   ├── observability.py     latency, TTFT, tokens, cost
│   │   ├── personas.py          system-prompt presets
│   │   ├── models.py, db.py     SQLModel tables and engine
│   │   └── main.py              app factory
│   ├── tests/                   offline pytest suite
│   └── Dockerfile
├── web/                         Next.js App Router + Tailwind frontend
│   ├── src/app/                 layout and page
│   ├── src/components/          ChatApp, Sidebar, MessageView, Composer, DocumentsPanel
│   ├── src/lib/                 typed API client, SSE parser, formatters (+ node:test tests)
│   └── Dockerfile
├── docs/ARCHITECTURE.md         architecture deep dive (diagrams, protocol, ADRs)
├── docker-compose.yml
├── .env.example
└── .github/workflows/ci.yml
```

## Testing

Everything runs offline; no API keys or model downloads are needed.

```bash
cd api
uv run ruff check . && uv run ruff format --check .
uv run pytest -q                 # 76 tests

cd ../web
npm run lint && npm run typecheck
npm test                         # node:test unit tests for the SSE parser and formatters
npm run build
```

The backend suite covers:

- tools, including attempts to escape the calculator
- chunking, the PDF loader, embeddings and vector search
- the injection heuristic and the rate limiter
- the memory planner and summaries
- the agent loop (parallel calls, iteration cap)
- structured titles
- HTTP tests of the full SSE chat flow: RAG citations with PDF page numbers, images, limits, rate limiting, rolling summaries, and stopping mid-stream

Each adapter is tested against mocked HTTP transports that replay realistic streaming payloads. This checks request shape (no `temperature` for Claude, the fallback beta header, eager tool streaming) and response parsing (text deltas, tool-call reassembly, usage) without network access.

**Not covered by automated tests:** live calls to Anthropic, OpenAI or Ollama, and browser-level UI tests.

## Roadmap

- Ingest documents in the background, with progress reporting
- Hybrid retrieval (BM25 + vectors) and a reranking step
- Prompt caching for long system prompts and document context on Anthropic
- Per-user auth with conversation and document isolation
- Redis-backed rate limiting for multi-instance deployments
- Playwright end-to-end tests for the UI
- An eval harness for retrieval quality and answer faithfulness

## License

[MIT](LICENSE) © 2026 Aaquib
