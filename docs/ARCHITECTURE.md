# Nexus Chat Architecture

This document describes how Nexus Chat is built, based on the code in this repository. File paths are relative to the repository root. For setup and configuration, see the [README](../README.md).

## Contents

1. [Overview and system context](#1-overview-and-system-context)
2. [Component breakdown](#2-component-breakdown)
3. [Request lifecycles](#3-request-lifecycles)
4. [SSE event protocol](#4-sse-event-protocol)
5. [Data model and storage](#5-data-model-and-storage)
6. [LLM provider abstraction](#6-llm-provider-abstraction)
7. [Design decisions and trade-offs](#7-design-decisions-and-trade-offs)
8. [Scaling and production path](#8-scaling-and-production-path)
9. [Security considerations and known limitations](#9-security-considerations-and-known-limitations)

---

## 1. Overview and system context

Nexus Chat has two deployable parts:

- **`web/`**: a Next.js App Router frontend. The page is one client component tree, and the browser talks to the API directly; Next.js only serves the UI bundle.
- **`api/`**: a FastAPI backend that owns all AI logic: provider calls, memory, the tool loop, retrieval, guardrails, persistence and metrics.

All state lives in a single SQLite database: conversations, messages, image attachments, documents, chunk vectors and request logs. There is no separate vector database. Chunk embeddings are stored as BLOBs in the same database and searched in-process with numpy.

```mermaid
flowchart LR
    user(["User"])
    browser["Browser<br/>React client components"]
    next["Next.js server<br/>serves UI bundle"]
    api["FastAPI backend<br/>api/app"]
    db[("SQLite database<br/>conversations, messages,<br/>attachments, request logs")]
    vec[("Vector store<br/>chunk table in SQLite<br/>plus in-memory numpy matrix")]
    anthropic["Anthropic API<br/>Claude models"]
    openai["OpenAI API<br/>or compatible endpoint"]
    ollama["Ollama server<br/>local models"]
    fake["FakeProvider<br/>in-process, offline"]

    user --> browser
    browser -- "GET page and assets" --> next
    browser -- "REST JSON and POST /api/chat as SSE" --> api
    api --> db
    api --> vec
    api -- "LLM_PROVIDER selects one" --> anthropic
    api --> openai
    api --> ollama
    api --> fake
```

Only one chat provider is active per process, chosen by `LLM_PROVIDER` in `api/app/llm/factory.py`. The embedding provider is chosen separately by `EMBEDDING_PROVIDER` in `api/app/rag/embeddings.py`. It can call OpenAI or Ollama, or run fully locally with hashing or sentence-transformers.

## 2. Component breakdown

### Backend (`api/app/`)

| Module | Responsibility | Depends on |
|---|---|---|
| `main.py` | App factory `create_app()`. Builds the engine, provider, embedder, vector store, retriever, tool registry, rate limiter and `ChatService`, stores them on `app.state`, and mounts CORS and routers. Run with `uvicorn app.main:create_app --factory`. | config, db, llm, rag, tools, services, guardrails, routers |
| `config.py` | `Settings` (pydantic-settings): every environment variable, with blank-value handling and comma-separated CORS parsing | – |
| `deps.py` | FastAPI dependencies that read shared services from `app.state` | services.chat, rag.retriever |
| `routers/chat.py` | `POST /api/chat`: request validation, image decoding, SSE framing via `StreamingResponse` | guardrails, services.chat |
| `routers/conversations.py` | Conversation CRUD and `GET /api/attachments/{id}` | models, personas |
| `routers/documents.py` | Upload, list, delete, and ad-hoc search of documents | rag.retriever, guardrails |
| `routers/meta.py` | `/api/health`, `/api/config` (capabilities for the UI), `/api/metrics/summary` | models, personas |
| `schemas.py` | Request and response Pydantic models for the HTTP API | – |
| `services/chat.py` | `ChatService.stream()`: orchestrates one chat turn (persistence → memory → agent loop → citations → title → metrics) and yields `(event, data)` pairs | memory, services.agent, services.titles, observability, personas, models, tools.registry |
| `services/agent.py` | `run_agent()`: provider-agnostic loop that streams a turn, runs requested tools concurrently, and repeats up to `MAX_TOOL_ITERATIONS` | llm.base, tools.registry |
| `services/titles.py` | `ConversationMeta` schema and `generate_title()` (structured output on the fast model) | llm.base |
| `memory.py` | `plan_context()` sliding window, `update_summary()` rolling summary, `system_with_summary()` | llm.base |
| `llm/` | `LLMProvider` interface and normalized types (`base.py`); adapters for Anthropic, OpenAI, Ollama and Fake; `factory.py` | config |
| `tools/` | `Tool` base and `ToolRegistry` (`tools/registry.py`), built-in tools (`tools/builtin.py`), `search_documents` (`tools/search.py`) | llm.base, rag.retriever |
| `rag/loaders.py` | Extension check and PDF/TXT/MD text extraction into `Page`s | pypdf |
| `rag/chunking.py` | Sentence-aware chunking with overlap; chunks never span PDF pages | llm.base |
| `rag/embeddings.py` | `Embedder` ABC plus hashing, OpenAI, Ollama and sentence-transformers implementations | config |
| `rag/store.py` | `VectorStore`: writes documents and chunks to SQLite and runs cosine search over a cached numpy matrix | models |
| `rag/retriever.py` | `Retriever.ingest()` and `retrieve()`; `format_hits()` renders escaped, numbered excerpts | guardrails, rag.* |
| `guardrails.py` | Prompt-injection heuristic, text and image limits, `TokenBucketLimiter`, `rate_limit` dependency | – |
| `observability.py` | `RequestTimer`, `RequestMetrics`, `estimate_cost()` with the price table | llm.base |
| `personas.py` | Base system prompt and persona presets | – |
| `models.py`, `db.py` | SQLModel tables; engine creation (SQLite pragmas, `create_all`) | – |

```mermaid
flowchart TB
    subgraph http["HTTP layer"]
        main["main.py<br/>create_app"]
        rchat["routers/chat.py"]
        rconv["routers/conversations.py"]
        rdocs["routers/documents.py"]
        rmeta["routers/meta.py"]
        deps["deps.py"]
    end

    subgraph svc["Services"]
        chatsvc["services/chat.py<br/>ChatService"]
        agent["services/agent.py<br/>run_agent"]
        titles["services/titles.py"]
        memory["memory.py"]
        obs["observability.py"]
        personas["personas.py"]
        guard["guardrails.py"]
    end

    subgraph llm["LLM layer"]
        base["llm/base.py<br/>LLMProvider and types"]
        factory["llm/factory.py"]
        adapters["Anthropic, OpenAI,<br/>Ollama, Fake adapters"]
    end

    subgraph tools["Tools"]
        registry["tools/registry.py"]
        builtin["tools/builtin.py"]
        search["tools/search.py"]
    end

    subgraph rag["RAG"]
        retriever["rag/retriever.py"]
        loaders["rag/loaders.py"]
        chunking["rag/chunking.py"]
        embeddings["rag/embeddings.py"]
        store["rag/store.py"]
    end

    models["models.py and db.py<br/>SQLite via SQLModel"]

    main --> factory
    main --> retriever
    main --> registry
    main --> chatsvc
    main --> guard
    rchat --> deps
    rdocs --> deps
    deps --> chatsvc
    deps --> retriever
    rchat --> guard
    rdocs --> guard
    rconv --> models
    rmeta --> models
    chatsvc --> memory
    chatsvc --> agent
    chatsvc --> titles
    chatsvc --> obs
    chatsvc --> personas
    chatsvc --> models
    agent --> base
    agent --> registry
    memory --> base
    titles --> base
    factory --> adapters
    adapters --> base
    registry --> builtin
    registry --> search
    search --> retriever
    retriever --> loaders
    retriever --> chunking
    retriever --> embeddings
    retriever --> store
    retriever --> guard
    store --> models
```

`ChatService` never calls the retriever directly. It puts the retriever into a per-request `ToolContext` (`api/app/tools/registry.py`), and retrieval happens only when the model calls `search_documents`.

### Frontend (`web/src/`)

| File | Responsibility |
|---|---|
| `app/layout.tsx`, `app/page.tsx` | Root layout and the single page, which renders `ChatApp` |
| `components/ChatApp.tsx` | State container: config, conversation list, messages, persona and temperature, streaming state. `send()` calls `streamChat`, and `applyEvent()` folds each SSE event into the in-progress message. Holds the `AbortController` behind the stop button. |
| `components/Composer.tsx` | Textarea, image attach/paste with client-side type, size and count checks, Send/Stop button, character counter |
| `components/MessageView.tsx` | Renders user bubbles and assistant Markdown (react-markdown + remark-gfm), tool-call cards, sources/citations and the metrics footer |
| `components/Sidebar.tsx` | Conversation list with title and tags; new/delete; entry point to the documents panel |
| `components/DocumentsPanel.tsx` | Upload by drag-drop or picker, document list and delete, usage summary from `/api/metrics/summary` |
| `components/types.ts` | `UIMessage` and `fromStored()` mapping from API messages |
| `lib/api.ts` | Typed REST client, the `ChatEvent` union type, and `streamChat()` |
| `lib/sse.ts` | `SSEParser` and `readSSE()` for reading SSE from a `fetch` body (`EventSource` cannot POST) |
| `lib/format.ts` | Cost, duration and byte formatting; file → base64 |

```mermaid
flowchart LR
    page["app/page.tsx"] --> chatapp["ChatApp"]
    chatapp --> sidebar["Sidebar"]
    chatapp --> composer["Composer"]
    chatapp --> messageview["MessageView"]
    chatapp --> docs["DocumentsPanel"]
    chatapp --> apilib["lib/api.ts"]
    docs --> apilib
    apilib --> sselib["lib/sse.ts"]
    messageview --> fmt["lib/format.ts"]
    docs --> fmt
    chatapp --> fmt
```

## 3. Request lifecycles

### 3a. Sending a chat message

This flow is implemented by `api/app/routers/chat.py`, `ChatService.stream()` in `api/app/services/chat.py`, and `run_agent()` in `api/app/services/agent.py`. Retrieval is driven by tools: it runs only when the model calls `search_documents`.

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser ChatApp
    participant R as routers/chat.py
    participant G as guardrails.py
    participant S as ChatService
    participant DB as SQLite
    participant M as memory.py
    participant A as run_agent
    participant P as LLMProvider
    participant T as ToolRegistry
    participant RT as Retriever

    B->>R: POST /api/chat with message, images, persona, temperature
    R->>G: rate_limit dependency, token bucket per client IP
    G-->>R: allowed, or HTTP 429 with Retry-After
    R->>G: enforce_text_limit and enforce_image_limits
    Note over R: 413, 415, 422 or 404 are returned as plain HTTP errors before any streaming
    R->>S: stream(...) wrapped in StreamingResponse
    S->>DB: get or create Conversation, insert user ChatMessage and Attachments
    S->>DB: load full history
    S-->>B: event meta
    S->>M: plan_context with token budget
    alt older messages overflow the budget
        S->>P: update_summary on fast model
        S->>DB: save summary and summarized_count
        S-->>B: event memory
    end
    S->>A: run_agent with window, system prompt plus summary, tools
    loop until no tool calls or MAX_TOOL_ITERATIONS
        A->>P: stream_chat
        P-->>A: TextDelta chunks
        A-->>S: TextDelta
        S-->>B: event token, repeated
        P-->>A: TurnComplete with tool calls and usage
        opt model requested tools
            A-->>S: ToolCallStarted
            S-->>B: event tool_call
            A->>T: execute all calls concurrently
            T->>RT: search_documents retrieves top-k chunks
            RT-->>T: hits, citations appended to ToolContext
            T-->>A: ToolResults, validated and truncated
            A-->>S: ToolCallFinished
            S-->>B: event tool_result
        end
    end
    A-->>S: AgentDone with text, usage, model calls
    S-->>B: event citations, if any
    opt first exchange
        S->>P: generate_structured ConversationMeta on fast model
        S->>DB: save title and tags
    end
    S->>DB: insert RequestLog and assistant ChatMessage with metrics
    S-->>B: event usage with latency, TTFT, tokens, cost
    S-->>B: event title, if generated
    S-->>B: event done with assistant_message_id
```

Notes from the code:

- **TTFT.** `RequestTimer.mark_first_token()` fires on the first text token or the first tool call, whichever comes first.
- **What `usage` covers.** `usage` includes every model call in the request: the summary, each agent-loop turn, and the title. `input_tokens` in `RequestMetrics` is uncached input plus cache reads plus cache writes. `estimate_cost()` applies the cache multipliers.
- **Provider errors mid-stream.** A `ProviderError` (for example a refusal or authentication failure) becomes an `error` event. Any partial text is saved with `stopped=True`, a `RequestLog` row is written with `status="error"`, and `done` follows with `assistant_message_id: null`.
- **Title latency.** Title generation runs before `usage` and `done`, so on the first exchange `done` arrives after one extra fast-model call.

### 3b. Document upload and ingestion

Ingestion runs synchronously inside the upload request (`api/app/routers/documents.py` → `Retriever.ingest()` in `api/app/rag/retriever.py`).

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser DocumentsPanel
    participant R as routers/documents.py
    participant RT as Retriever
    participant L as rag/loaders.py
    participant C as rag/chunking.py
    participant G as guardrails.py
    participant E as Embedder
    participant VS as VectorStore
    participant DB as SQLite

    B->>R: POST /api/documents multipart file
    R->>R: rate_limit, read at most MAX_UPLOAD_MB plus 1 byte
    Note over R: 413 if too large, filename slashes replaced
    R->>RT: ingest(filename, bytes)
    RT->>L: detect_media_type and load_pages
    Note over L: PDF via pypdf, one Page per page. TXT and MD decoded as UTF-8. Unsupported or empty input gives 415
    RT->>C: chunk_pages with CHUNK_SIZE_TOKENS and CHUNK_OVERLAP_TOKENS
    loop each chunk
        RT->>G: scan_for_injection
        G-->>RT: flagged true or false
    end
    RT->>E: embed all chunk texts
    E-->>RT: L2-normalised float32 matrix
    RT->>VS: add_document with chunks and vectors
    VS->>DB: insert Document and Chunk rows in one transaction
    VS->>VS: invalidate cached matrices
    R-->>B: 201 DocumentOut with num_chunks and searchable
```

At query time, `VectorStore.search()` rebuilds the numpy matrix from the chunks of documents whose `embedder` matches the active embedder (a cache miss after an invalidation). It scores chunks with a dot product, takes the top-k with `argpartition`, drops hits below `RAG_MIN_SCORE`, and loads the matching chunk rows.

### 3c. Stopping or cancelling mid-stream

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant B as ChatApp
    participant SR as Starlette StreamingResponse
    participant S as ChatService.stream
    participant P as Provider stream
    participant DB as SQLite

    U->>B: click Stop
    B->>B: AbortController.abort
    B--xSR: fetch aborted, connection closed
    B->>B: catch AbortError, mark message stopped in UI
    SR->>SR: detects client disconnect
    SR->>S: cancels the response task
    Note over S,P: CancelledError or GeneratorExit is raised at the current await or yield
    S->>P: exiting async with closes the upstream provider stream
    S->>DB: save partial assistant ChatMessage with stopped true
    S->>DB: insert RequestLog with status stopped
    S-->>SR: exception re-raised, stream ends
```

The partial message is replayed to the model on the next turn with the suffix `[Response interrupted by the user]` (see `_to_llm_message` in `api/app/services/chat.py`). `test_stop_saves_partial_reply` in `api/tests/test_api.py` covers this path by closing the stream generator mid-reply.

## 4. SSE event protocol

`POST /api/chat` responds with `Content-Type: text/event-stream`, plus the headers `Cache-Control: no-cache` and `X-Accel-Buffering: no`. Each frame is `event: <name>\ndata: <json>\n\n`, produced by `format_sse()` in `api/app/routers/chat.py`. Payloads below are taken from `api/app/services/chat.py`; the TypeScript union `ChatEvent` in `web/src/lib/api.ts` mirrors them.

| Event | When | Payload |
|---|---|---|
| `meta` | Always first, after the user message is persisted | `{conversation_id: str, user_message_id: str, provider: str, model: str}` |
| `memory` | Only when older messages were folded into the summary on this request | `{summarized_messages: int, total_summarized: int, window_messages: int}` |
| `token` | Each streamed text delta | `{text: str}` |
| `tool_call` | When the model requests a tool, before it runs | `{id: str, name: str, arguments: object}` |
| `tool_result` | After each tool finishes | `{id: str, name: str, arguments: object, result: str, is_error: bool}` |
| `citations` | After the agent loop, if `search_documents` returned passages | `{citations: [{index: int, chunk_id: str, document_id: str, filename: str, page: int or null, score: float, snippet: str, flagged: bool}]}` |
| `error` | A `ProviderError` during the agent loop | `{message: str}` |
| `usage` | On success, after persistence | `{provider: str, model: str, latency_ms: int, ttft_ms: int or null, input_tokens: int, output_tokens: int, cost_usd: float or null, tool_calls: int, model_calls: int}` |
| `title` | On the first exchange, if structured output succeeded | `{title: str, tags: [str]}` |
| `done` | Always last on a completed stream | `{assistant_message_id: str or null}` (`null` after an `error`) |

Ordering on success: `meta` → `memory`? → (`token` | `tool_call` | `tool_result`)* → `citations`? → `usage` → `title`? → `done`.

Validation, rate-limit and not-found failures (HTTP 404, 413, 415, 422, 429) happen before the stream starts and return ordinary JSON error responses. Exceptions other than `ProviderError` raised mid-stream are not converted to an `error` event; the connection just ends (see §9). The frontend parser also ignores `:` comment lines, so heartbeat comments could be added without client changes.

## 5. Data model and storage

Tables are defined in `api/app/models.py`. Tables are created at startup by `SQLModel.metadata.create_all()` in `api/app/db.py`; there is no migration tool yet. Foreign keys are declared, and SQLite enforcement is enabled with `PRAGMA foreign_keys=ON`. No ORM relationships are defined, so cascades are done by hand in `routers/conversations.py` and `rag/store.py`.

```mermaid
erDiagram
    CONVERSATION ||--o{ MESSAGE : contains
    MESSAGE ||--o{ ATTACHMENT : has
    DOCUMENT ||--o{ CHUNK : split_into
    CONVERSATION ||..o{ REQUESTLOG : "logged as (no FK)"

    CONVERSATION {
        string id PK
        string title
        json tags
        string persona
        float temperature
        string summary
        int summarized_count
        datetime created_at
        datetime updated_at
    }
    MESSAGE {
        string id PK
        string conversation_id FK
        string role
        string content
        json tool_calls
        json citations
        json metrics
        bool stopped
        datetime created_at
    }
    ATTACHMENT {
        string id PK
        string message_id FK
        string media_type
        blob data
    }
    DOCUMENT {
        string id PK
        string filename
        string media_type
        int size_bytes
        int num_chunks
        string embedder
        datetime created_at
    }
    CHUNK {
        string id PK
        string document_id FK
        int ordinal
        string text
        int page
        blob embedding
        bool flagged
    }
    REQUESTLOG {
        string id PK
        string conversation_id
        string provider
        string model
        int input_tokens
        int output_tokens
        float cost_usd
        int latency_ms
        int ttft_ms
        int tool_calls
        string status
        datetime created_at
    }
```

Column notes:

- **`message`** (the `ChatMessage` class). Only `user` and `assistant` rows are persisted. Each assistant row stores its tool runs (`arguments`, `result`, `is_error`), its citations and its `RequestMetrics` as JSON.
- **`conversation.summarized_count`** is the cut point of the rolling summary: the number of oldest messages already folded into `summary`. It only increases.
- **`chunk.embedding`** holds float32 vector bytes, L2-normalised (`np.ndarray.tobytes()`).
- **`document.embedder`** records which embedder produced the vectors, for example `hashing-512` or `openai:text-embedding-3-small`. Search only considers chunks whose embedder matches the active one, and the UI flags other documents as "different embedder".
- **`requestlog.status`** is `ok`, `error` or `stopped`. Rows are kept when a conversation is deleted.

Where data lives on disk:

| Data | Location |
|---|---|
| Database file | `DATABASE_URL`, default `sqlite:///./data/nexus.db` (relative to the API working directory). WAL mode adds `nexus.db-wal` and `nexus.db-shm` beside it. `data/` and `*.db` are gitignored. |
| Docker | `docker-compose.yml` sets `DATABASE_URL=sqlite:////app/data/nexus.db` on the named volume `nexus-data` |
| Uploaded images | BLOBs in `attachment.data`, served by `GET /api/attachments/{id}` |
| Uploaded documents | **The original file is not kept.** Only the extracted chunk text and vectors are stored in `chunk`. |
| Vectors at query time | An in-process numpy matrix per embedder, cached in `VectorStore._cache` and rebuilt after any add or delete |

## 6. LLM provider abstraction

The contract lives in `api/app/llm/base.py`. The rest of the app imports only these types. No vendor SDK is imported outside its adapter module, and `factory.py` defers each adapter import until that provider is selected.

```mermaid
classDiagram
    class LLMProvider {
        <<abstract>>
        +str name
        +bool supports_vision
        +bool supports_temperature
        +str chat_model
        +str fast_model
        +model_for(request) str
        +stream_chat(request) AsyncIterator
        +complete(request) TurnComplete
        +generate_structured(request, schema) StructuredResult
        +count_tokens(text) int
        +aclose()
    }
    class AnthropicProvider
    class OpenAIProvider
    class OllamaProvider
    class FakeProvider
    LLMProvider <|-- AnthropicProvider
    LLMProvider <|-- OpenAIProvider
    LLMProvider <|-- OllamaProvider
    LLMProvider <|-- FakeProvider

    class ChatRequest {
        +list~Message~ messages
        +str system
        +list~ToolSpec~ tools
        +float temperature
        +int max_tokens
        +bool fast
    }
    class Message {
        +str role
        +str content
        +list~ImagePart~ images
        +list~ToolCall~ tool_calls
        +list~ToolResult~ tool_results
        +any provider_state
    }
    class TurnComplete {
        +str text
        +list~ToolCall~ tool_calls
        +str stop_reason
        +Usage usage
        +str model
        +any provider_state
    }
    ChatRequest --> Message
    LLMProvider ..> ChatRequest
    LLMProvider ..> TurnComplete
```

**Contract**

- **`stream_chat()`** is an async generator that yields zero or more `TextDelta`s and then exactly one `TurnComplete`. The final event carries the full text, the parsed `ToolCall`s, the stop reason, `Usage` and the served model id.
- **Errors.** Adapters raise `ProviderError` for anything the user should see: authentication, rate limits, connection failures, refusals, and truncated tool calls.
- **`provider_state`** is an opaque payload the agent loop copies from `TurnComplete` onto the assistant `Message` it appends. It is never persisted. Only the Anthropic adapter uses it: it replays the raw content blocks so thinking blocks go back unchanged within one tool loop.
- **`fast=True`** on a `ChatRequest` selects the cheaper model (`model_for()`). Summaries and titles use it.
- **Tool results** travel as a `Message(role="tool")` holding every result of one model turn.

**How each adapter maps the normalized types**

| Concern | Anthropic (`anthropic_provider.py`) | OpenAI (`openai_provider.py`) | Ollama (`ollama_provider.py`) |
|---|---|---|---|
| Transport | Official `anthropic` SDK. Uses `messages.stream()`, or `beta.messages.stream()` with `fallbacks="default"` when `ANTHROPIC_REFUSAL_FALLBACK` is on for the chat model | Official `openai` SDK, `chat.completions.create(stream=True, stream_options={"include_usage": True})` | `httpx` to native `/api/chat`, newline-delimited JSON |
| System prompt | Top-level `system` | First message with role `system` | First message with role `system` |
| Images | `image` blocks with base64 source, before the text block | `image_url` parts with `data:` URLs | `images: [base64]` on the user message |
| Tool definitions | `input_schema` from Pydantic, `eager_input_streaming: true` | `type: function` with `parameters` | `type: function` with `parameters` |
| Tool calls out | `tool_use` blocks read from the final message | Fragments accumulated by `index` (id, name, argument string), then parsed as JSON | `message.tool_calls` with dict arguments; an id is generated if missing |
| Tool results in | One user message with `tool_result` blocks | One `role: tool` message per result | One `role: tool` message per result, with `tool_name` |
| Temperature | Not sent (`supports_temperature = False`); `output_config.effort` instead | `temperature` | `options.temperature` |
| Structured output | `messages.parse(output_format=Schema)` | `chat.completions.parse(response_format=Schema)` | `format` set to the JSON Schema, then `model_validate_json` |
| Usage | `input_tokens`, `output_tokens`, cache read and creation tokens | `prompt_tokens`, `completion_tokens` from the final usage chunk | `prompt_eval_count`, `eval_count` |
| Safety stops | `stop_reason == "refusal"` raises `ProviderError`; `max_tokens` with a pending tool call raises | `finish_reason == "length"` with a pending tool call raises | – |

`FakeProvider` (`fake_provider.py`) is a deterministic test double, not a model. Regexes on the latest user message decide whether to call `calculator`, `unit_converter`, `current_time` or `search_documents`. Otherwise it streams a templated reply word by word. It also produces summaries and fills structured schemas generically from field names.

Token counting is `count_tokens()`, which defaults to `estimate_tokens()` (`ceil(len(text) / 4)`). The memory module uses it for budgeting. Billed counts come from each provider's `Usage`.

### Adding a provider

1. Create `api/app/llm/<name>_provider.py` with a subclass of `LLMProvider`. Set `name`, `supports_vision` and `supports_temperature`. Implement `stream_chat()` (yield `TextDelta`s and then one `TurnComplete`) and `generate_structured()`. Optionally override `count_tokens()` and `aclose()`.
2. Write pure conversion functions (`to_<name>_messages`, `to_<name>_tools`), like the existing adapters, so they can be unit-tested without a network.
3. Add the name to `ProviderName` and add model and credential fields in `api/app/config.py`, including the `chat_model` and `fast_model` property maps.
4. Add a `case` in `create_provider()` in `api/app/llm/factory.py`, with the import inside the branch.
5. Add prices to `DEFAULT_PRICING` in `api/app/observability.py`, or document `MODEL_PRICING_JSON`. Without prices, cost is reported as unknown.
6. Add tests modelled on `api/tests/test_providers.py`: one for the conversion functions and one for streaming against a mocked HTTP transport.
7. Document the new environment variables in `.env.example` and the README configuration table.

## 7. Design decisions and trade-offs

### ADR-1: Own provider layer instead of LangChain or LiteLLM
- **Context.** The app needs streaming, tool calls, vision, structured output and usage reporting from three vendors plus an offline double.
- **Decision.** A small `LLMProvider` ABC with normalized dataclasses, and one adapter per vendor on the official SDK or plain HTTP.
- **Consequences.**
  - Each adapter is a single readable module with no framework abstractions to debug.
  - Vendor-specific features stay possible (Claude effort, refusal fallback, thinking-block replay).
  - The cost is maintenance: new vendor features have to be mapped by hand.

### ADR-2: SQLite plus numpy instead of a dedicated vector database
- **Context.** Zero-infrastructure local development and a personal-scale document library.
- **Decision.** Store vectors as BLOBs in the `chunk` table and run exact brute-force cosine search over an in-memory matrix.
- **Consequences.**
  - One file holds all state, and search is exact.
  - Memory and query time grow linearly with the number of chunks.
  - The cache lives in each process, so multiple workers need the change in §8.
  - `VectorStore` is the only class that would change for pgvector.

### ADR-3: SSE over POST instead of WebSockets
- **Context.** Chat streaming flows one way, server to client, per request.
- **Decision.** A `StreamingResponse` with `text/event-stream`. The browser reads it with `fetch` and a small parser (`web/src/lib/sse.ts`), because `EventSource` cannot send a POST body.
- **Consequences.**
  - Plain HTTP that works through standard proxies, with no connection state to manage.
  - Stop is just closing the connection.
  - No built-in reconnect or resume; an interrupted stream is persisted as `stopped` and not resumed.

### ADR-4: Hashing embedder as the default
- **Context.** Tests and first-run demos must work without keys or model downloads.
- **Decision.** Feature hashing of unigrams and bigrams with signed buckets and sublinear term frequency (`HashingEmbedder`), switchable through `EMBEDDING_PROVIDER`.
- **Consequences.**
  - Deterministic and instant.
  - Retrieval is lexical: it does not match synonyms or paraphrases.
  - Production deployments should switch to a semantic embedder and re-upload documents, since vectors are tagged by embedder.

### ADR-5: Rough token estimation for context budgeting
- **Context.** The memory planner checks the budget on every request. Exact counts would mean a network call (Claude `count_tokens`) or a vendor-specific tokenizer.
- **Decision.** `estimate_tokens()` at about 4 characters per token, a flat 800 tokens per image and 4 tokens of overhead per message. `count_tokens()` is a hook adapters can override.
- **Consequences.**
  - Fast and the same across providers.
  - The budget is approximate, so `CONTEXT_TOKEN_BUDGET` should keep headroom below the real context window.
  - Reported usage and cost come from provider responses, not from the estimate.

### ADR-6: Per-process token-bucket rate limiting
- **Context.** Basic abuse protection without extra infrastructure.
- **Decision.** In-memory `TokenBucketLimiter` keyed by peer IP. `X-Forwarded-For` is deliberately ignored because clients can set it themselves.
- **Consequences.**
  - Correct for a single process.
  - With N workers the effective limit is N times higher.
  - Behind a reverse proxy, every client shares the proxy's IP.

### ADR-7: Retrieval through a tool instead of before every message
- **Context.** Many messages don't need documents, and an unconditional retrieval step adds noise and tokens.
- **Decision.** Expose retrieval as the `search_documents` tool and let the model decide when to search, possibly more than once.
- **Consequences.**
  - Context stays clean, multi-hop search is possible, and citations appear only when used.
  - Recall depends on the model choosing to search. The base prompt in `api/app/personas.py` tells it to.

### ADR-8: Provider-neutral persisted history
- **Context.** Native transcripts (thinking blocks, `tool_use` ids) are vendor-specific and model-bound.
- **Decision.** Persist only user and assistant text, plus tool runs and citations as JSON. Within one request the adapter's native turn is replayed through `provider_state`. Across requests, earlier tool runs are summarized into a short text trailer.
- **Consequences.**
  - `LLM_PROVIDER` can change between turns of the same conversation.
  - Later turns see tool outputs only in abbreviated form, about 300 characters.

### ADR-9: Rolling summary on top of the sliding window
- **Context.** Long conversations must fit a budget without losing early facts.
- **Decision.** Messages that fall out of the window are folded once into `conversation.summary` by the fast model and injected into the system prompt.
- **Consequences.**
  - Bounded prompt size, at the cost of one extra fast-model call whenever the window slides.
  - Summaries are lossy. If summarization fails, the request continues with the window alone.

## 8. Scaling and production path

These are the changes a multi-user, multi-instance deployment would need. None are implemented yet.

| Area | Today | Production change |
|---|---|---|
| Database | SQLite file, synchronous SQLAlchemy sessions inside async handlers | Postgres with an async driver (SQLAlchemy async + asyncpg) so DB I/O no longer blocks the event loop. Introduce Alembic migrations in place of `create_all()`. |
| Vector search | BLOB column + numpy matrix cached per process | **pgvector**: a `vector(d)` column on `chunk`, an HNSW or IVFFlat index, and `ORDER BY embedding <=> :query LIMIT k` inside `VectorStore.search()`. This removes the per-process cache and its cross-worker staleness. |
| Attachments | Image bytes in SQLite | Object storage (S3-compatible). Keep a key and media type in `attachment`, and serve images through signed URLs. |
| Ingestion | Synchronous in the upload request | Upload returns `202` with a `document.status` (`queued`, `processing`, `ready`, `failed`). A worker (Celery, RQ, Arq or similar) runs load, chunk, scan and embed with batching and retries. The UI polls or subscribes for status. |
| Rate limiting | In-memory token bucket | The same algorithm in Redis (an atomic Lua script or a GCRA library), keyed by authenticated user instead of IP, with separate budgets for chat and uploads and optional per-user token or cost quotas. |
| Observability | `RequestMetrics` logged and stored in `requestlog` | OpenTelemetry: a span per request, with child spans for memory planning, each model call, each tool execution and retrieval. Record tokens, cost, model and stop reason as span attributes, and export through an OTLP collector. Keep `requestlog` for product analytics, or replace it with metrics (latency histograms, token counters). |
| Auth and tenancy | None; every client sees all data | OIDC or session auth. Add `user_id` columns to `conversation`, `document` and `requestlog`, and scope every query and every retrieval by the user. Protect `/api/attachments/{id}` with the same check. |
| Horizontal scaling | One process | The API becomes stateless once vectors and rate limits move out of process; run N uvicorn workers or pods behind a load balancer. |
| SSE behind a load balancer | Direct connection | Turn off proxy buffering (the API already sends `X-Accel-Buffering: no` and `Cache-Control: no-cache`). Set idle timeouts above the longest expected generation, and add periodic `:` heartbeat comments (the client parser already ignores them). Prefer HTTP/2 to avoid per-origin connection limits. No sticky sessions are needed, since each stream is one request. Drain in-flight streams on shutdown. |
| Provider resilience | SDK default retries; refusal fallback on Claude | Per-provider timeouts and circuit breakers, an optional fallback provider on `ProviderError`, and prompt caching for the stable system prompt and tool definitions. |
| Frontend config | `NEXT_PUBLIC_API_URL` is inlined at build time | Serve the API under the same origin through the ingress, so one image works in every environment and CORS is unnecessary. |

## 9. Security considerations and known limitations

### Security

- **No authentication.** Anyone who can reach the API can list, read and delete every conversation, attachment and document. Expose it only on trusted networks until auth exists (§8).
- **CORS** is an allowlist (`CORS_ORIGINS`), but CORS is not access control.
- **Prompt injection.**
  - Retrieved text is XML-escaped inside `<search_results>`, so a chunk cannot close its own tag (`format_hits()` in `api/app/rag/retriever.py`).
  - The base system prompt marks it as untrusted data.
  - Chunks matching the regex heuristics in `api/app/guardrails.py` are flagged at ingest and carry a warning attribute.
  - This is a heuristic first line of defence. It does not detect paraphrased or obfuscated injections.
  - Tool outputs and user messages are not scanned.
- **Tool safety.**
  - The calculator walks a whitelisted AST: only numeric literals, arithmetic operators, the constants `pi`, `e` and `tau`, and a fixed set of math functions. There is no attribute access, exponents are capped, and factorial is bounded.
  - Tool inputs are validated against Pydantic models before execution.
  - Each tool has a 15-second timeout, and output is truncated to 8,000 characters.
  - No tool touches the network or filesystem.
- **Uploads.** Size limits apply to documents and images. Document type is decided by file extension, not content sniffing. PDFs are parsed with pypdf, which handles untrusted input but is a parsing attack surface. Filenames have path separators replaced.
- **Images.** The declared `media_type` is checked against an allowlist and the size is checked after base64 decoding, but the bytes are not verified to be a real image.
- **Rendering.** Assistant Markdown is rendered by react-markdown without raw HTML (no `rehype-raw`), so model output cannot inject HTML. Links go through react-markdown's default URL sanitization.
- **Secrets** come only from environment variables. `.env` files are gitignored, and blank values are treated as unset.
- **Containers.** Both Docker images run as non-root users.
- **Data at rest.** The SQLite file is unencrypted and contains full conversation text, images and document excerpts.

### Known limitations

- **Blocking work in async code.** Synchronous SQLAlchemy calls and CPU work (hashing embeddings, numpy search, PDF parsing) run on the event loop, which limits concurrency under load.
- **Stale caches with multiple workers.** The vector matrix cache and the rate limiter are per process. With more than one worker, one worker's cache does not see documents another worker ingested, because invalidation is local.
- **Unhandled mid-stream exceptions.** Exceptions other than `ProviderError` raised after streaming starts end the connection without an `error` event or a `RequestLog` row.
- **Title latency.** Title generation delays `done` on the first exchange.
- **Lexical retrieval by default.** The hashing embedder does not match synonyms or paraphrases, and the system has no hybrid search or reranking.
- **Approximate budgeting.** Token budgeting is approximate (ADR-5), and the per-image estimate does not depend on resolution.
- **Abbreviated tool history.** Earlier turns' tool outputs come back to the model as a truncated text trailer (ADR-8).
- **Model-dependent retrieval.** Retrieval happens only if the model calls `search_documents` (ADR-7).
- **No schema migrations.** Changing `models.py` requires a fresh database or manual migration.
- **Test coverage gaps.**
  - The test suite never calls the live Anthropic, OpenAI or Ollama APIs; adapters are tested against mocked HTTP transports.
  - There are no browser end-to-end tests of the UI.
