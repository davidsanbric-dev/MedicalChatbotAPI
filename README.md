# Medical Chatbot · Agent API

**Stations 3 and 4 of 5** in a data pipeline that turns public health-condition pages into the knowledge behind a chatbot. This repository owns the shared PostgreSQL + pgvector database, and serves the AI agent that answers questions from it, along with the classic RAG chat it grew from.

▶ **See it explained, with a 3D walkthrough of the agent loop, real re-rank scores and live data:** [/api](https://medicalchatbot.demos.davieldev.com/api) · [/database](https://medicalchatbot.demos.davieldev.com/database) · [try the chat](https://medicalchatbot.demos.davieldev.com/chat)

```mermaid
flowchart LR
    site([patients.amwell.com]) --> scraper[1 · Scraper] --> worker[2 · Worker] --> db[(3 · Database)] --> api[4 · Agent API] --> web[5 · Web app]
    style db fill:#199e70,stroke:#199e70,color:#fff
    style api fill:#c98500,stroke:#c98500,color:#fff
```

## One chat turn (classic mode)

```mermaid
sequenceDiagram
    participant V as Visitor
    participant A as API
    participant L as LLM (OpenRouter → Gemini)
    participant D as Postgres + pgvector
    V->>A: POST /chat/stream {query, session_id}
    A->>L: 1 · rephrase with the conversation so far
    A->>D: 2 · 20 nearest passages (cosine)
    A->>A: 3 · cross-encoder re-rank, keep ≤ 5 above −3.0
    A->>L: 4 · answer from those passages
    L-->>V: tokens, streamed as Server-Sent Events
```

| Step on the [API page](https://medicalchatbot.demos.davieldev.com/api#classic), Classic RAG tab | Code |
| --- | --- |
| 1 · Understand the question | `ChatService._rephrase()` in [`app/services/chat.py`](app/services/chat.py), with the prompts in [`app/core/prompts.py`](app/core/prompts.py) |
| 2 · Find similar passages | `RetrievalService.search()` in [`app/services/retrieval.py`](app/services/retrieval.py) → `DocumentRepository.nearest()` in [`app/repositories/documents.py`](app/repositories/documents.py) |
| 3 · Double-check each one | the same `RetrievalService.search()`; which passages count (`RELEVANCE_THRESHOLD`, `TOP_N`) is the rule in [`app/domain/passages.py`](app/domain/passages.py), charted in [Re-rank scores](https://medicalchatbot.demos.davieldev.com/api#rerank) |
| 4 · Write the answer | `ChatService.stream()` in [`app/services/chat.py`](app/services/chat.py); OpenRouter with a Gemini fallback in [`app/core/llm.py`](app/core/llm.py) |

Memory is one `chat_history` row per session (`ChatHistoryRepository` in [`app/repositories/chat_history.py`](app/repositories/chat_history.py)), shared by the chat and the agent through their base class, `ConversationService` in [`app/services/base.py`](app/services/base.py). The four pipeline tables and how they link are on the [database page](https://medicalchatbot.demos.davieldev.com/database#schema); the agent adds a fifth, `handoff_requests`. The API creates them at startup ([`app/core/database.py`](app/core/database.py)), along with the HNSW vector index, and upgrades older databases in place.

## The agent: tool calling and human handoff

`/agent` answers the same questions, but the model chooses its own steps instead of following the fixed four. Each turn it may call tools, read their results and call more (at most 4 model calls), then answer:

```mermaid
flowchart LR
    q([Visitor message]) --> g{Emergency wording?}
    g -- yes --> e[Open an emergency handoff,<br/>reply with safety advice]
    g -- no --> m[LLM with tools]
    m -- tool call --> t[search_knowledge_base<br/>list_conditions<br/>request_human_handoff]
    t -- result --> m
    m -- text --> a([Answer + sources])
```

| Step in the [API page's 3D scene](https://medicalchatbot.demos.davieldev.com/api) | Code |
| --- | --- |
| 1 · Safety check first | `is_emergency()` in [`app/domain/triage.py`](app/domain/triage.py), checked in `AgentService.stream()` before the model is asked |
| 2 · The AI picks a tool | `AgentService._run_tool_loop()` in [`app/services/agent.py`](app/services/agent.py); `with_tools()` in [`app/core/llm.py`](app/core/llm.py) gives the model the tool schemas |
| 3 · The tool does the work | `AgentTools.run()` in [`app/services/agent_tools.py`](app/services/agent_tools.py): each tool is an `AgentTools` method, and its docstring is the description the model reads |
| 4 · Read it, then answer | the same loop: the result goes back as a tool message and the model is asked again, at most `MAX_STEPS` = 4 times |

| Tool | What it does |
| --- | --- |
| `search_knowledge_base` | Steps 2 and 3 of the classic chat (vector search, re-rank, threshold); the passages come back labelled with their condition, which the answer cites |
| `list_conditions` | The conditions the knowledge base covers. Also sent whole to the frontend as a `conditions` event, which lists them under the answer; the model only introduces the list |
| `request_human_handoff` | Opens a `handoff_requests` row (urgency `routine`, `urgent` or `emergency`), the stand-in for a CRM or help-desk ticket |

Guardrails: emergency wording in English or Spanish (chest pain, can't breathe, suicide…) escalates before the model is asked, so a model mistake cannot miss it, and the fixed safety advice comes back in the same language; tool arguments are validated by their schemas, and a failing tool returns an error the model can react to instead of ending the turn. The prompt forbids diagnoses, prescriptions and dosages. Code: [`app/services/agent.py`](app/services/agent.py) and its tools in [`app/services/agent_tools.py`](app/services/agent_tools.py), with the emergency wording in [`app/domain/triage.py`](app/domain/triage.py) and the handoff in [`app/domain/handoff.py`](app/domain/handoff.py); tests with a scripted model in [`tests/test_agent.py`](tests/test_agent.py).

## Evaluation

Two offline evaluations measure what the pipeline does, rather than how it looks in a demo. Results are committed in [`evals/results/`](evals/results/).

**Retrieval** (`make eval-retrieval`; local database, no LLM calls, about 2 minutes). 76 questions, one per condition, written the way visitors ask them, plus 16 that the knowledge base can't answer (10 unrelated, 6 medical topics it doesn't cover). A passage counts as relevant when it comes from the question's condition. Each question is retrieved once and scored at every stage. On the 565 passages of worker v6:

| Stage (k = 5) | Precision | Hit rate | MRR | Real questions left with no passages | Uncovered questions correctly empty |
| --- | --- | --- | --- | --- | --- |
| Vector search only | 66% | 100% | 0.95 | 0% | 0% |
| + cross-encoder re-rank | 63% | 100% | 0.93 | 0% | 0% |
| + relevance threshold −3.0 (production) | 71% | 92% | 0.88 | 5% | 94% |

- **The threshold was chosen from a sweep.** Every value from −6 to 0 is scored on the same questions ([report](evals/results/retrieval.md)). −3 keeps 15 of the 16 uncovered questions empty while leaving only 5% of real ones without passages; −2, the previous value, left 8% without, for no gain on uncovered ones.
- **The re-ranker barely reorders now, but it is what lets the pipeline stay silent.** Cosine similarity always returns 20 neighbours; the cross-encoder's scores are what the threshold cuts on.
- **The evaluation caught a silent embedding mismatch.** On an older local copy, embedded before the worker used the API's question model (worker `e27bc47`), vector search alone found the right condition for only 72% of questions and the re-ranker had to rescue it (88%). Re-embedding with the same model as the questions brought vector search to 100%. If a deployment's passages predate that commit, run the worker with `--reembed`.
- The report lists the questions that still go wrong: 6 real ones, mostly everyday wording such as "chest cold" for bronchitis, and one uncovered question (appendicitis) that matches other "-itis" conditions.

**Agent tool choice** (`make eval-agent`; local database plus the LLM keys). 16 messages in English and Spanish, each labelled with the action expected: search, list the conditions, hand off to a human, answer directly, or trip the emergency guardrail. On the default free model the agent chose correctly in 16 of 16, with no unnecessary handoffs, in all three runs so far ([report](evals/results/agent.md)). Turn times depend on the free tier: a median of 5.5 s in the first run, 14 s in the second after a day of requests, and 4.6 s in the latest (2026-11-21). The run deletes the sessions and handoff requests it creates.

The website shows both results on its [API page](https://medicalchatbot.demos.davieldev.com/api), from the JSON files written next to each report.

## Code layout

Each layer imports only from the layers above it in this table.

| Folder | Holds | Example |
|---|---|---|
| [`app/domain/`](app/domain/) | The rules, in plain Python with no I/O | which passages are relevant, emergency wording, a handoff |
| [`app/core/`](app/core/) | Settings and the clients for the database and the models, plus the prompts | `llm.py`, `embedding.py`, `models.py` |
| [`app/repositories/`](app/repositories/) | SQL: one `…Repository` class per table, on a shared `BaseRepository` (sessions, transactions) | `DocumentRepository.nearest()` |
| [`app/services/`](app/services/) | The chat, the agent and retrieval as `…Service` classes, built from the layers above; chat and agent share `ConversationService` | `ChatService.stream()` |
| [`app/routes/`](app/routes/) | HTTP: endpoints, Server-Sent Events, rate limits; services arrive through `Depends`, built once in [`app/dependencies.py`](app/dependencies.py) | `POST /chat/stream` |

## Quick start

```bash
cp .env.example .env     # add OPENROUTER_API_KEY and/or GEMINI_API_KEY
make docker-up           # Postgres + pgvector on :5433, the API on :8001
curl -N -X POST localhost:8001/chat/stream -H 'Content-Type: application/json' \
  -d '{"query": "How is acne treated?", "session_id": "demo"}'
```

To develop with auto-reload, run `make api`: it starts only Postgres in Docker and runs the API with `uv`. `make test` runs the unit tests, which need no database or API keys. The knowledge base comes from the [scraper](https://github.com/davidsanbric-dev/MedicalChatbotScraper) and the [worker](https://github.com/davidsanbric-dev/MedicalChatbotWorker), which write to this Postgres. Interactive docs are at `/docs`.

## Endpoints

| Endpoint | Returns |
| --- | --- |
| `POST /chat/stream` | Server-Sent Events: `{"stage": …}`, `{"token": …}`, then `{"answer": …}`, or `{"error": …}` |
| `POST /chat/` | `{"response": …}`, the same pipeline without streaming |
| `POST /agent/stream` | Server-Sent Events: `{"tool": …, "args": …}` per tool call, `{"handoff": {"id", "reference", "urgency", "reason", "opened_at"}}` (the saved `handoff_requests` row) when one is opened, `{"conditions": […]}` after `list_conditions`, `{"token": …}` pieces of the answer as the model writes it (text written before a tool call is superseded by that `tool` event), then `{"answer": …, "sources": [{"name", "url"}, …]}` (each condition page the answer drew on) |
| `POST /agent/` | `{"response", "sources", "tools", "handoff", "conditions"}`, the same agent without streaming |
| `GET /insights/condition-names` | Every condition name |
| `GET /insights/top-symptoms?top_n=10` | `[symptom, number of conditions]` pairs (`top_n` from 1 to 100) |
| `GET /health` | `{"status": "healthy"}` |

The chat and agent endpoints take `{"query": "...", "session_id": "..."}` and share the chat rate limits. A query is 1 to 1000 characters, and `session_id` keys the conversation's memory; invalid bodies get a `422`. If something fails, visitors get a plain message, and details such as database errors stay in the server log.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | none | Postgres with the pgvector extension available |
| `OPENROUTER_API_KEY` | none | Primary LLM provider; without it, Gemini answers alone |
| `OPENROUTER_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b:free` | Must exist on [openrouter.ai/models](https://openrouter.ai/models). Free (`:free`) variants come and go and share a daily request cap; whenever one fails, Gemini answers |
| `OPENROUTER_REASONING_EFFORT` | `none` | How long the model thinks before answering. With `none`, a turn takes about 3 s instead of 7–14 s; the passages already hold the answer |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | none, `gemini-2.5-flash` | Fallback provider, used whenever an OpenRouter call fails |
| `CHAT_RATE_LIMIT_PER_MINUTE`, `CHAT_RATE_LIMIT_PER_DAY` | `6`, `60` | Per-client chat limits (`0` disables) |
| `CHAT_GLOBAL_LIMIT_PER_DAY` | `500` | Chat limit across all clients, which bounds LLM spend |
| `TRUSTED_PROXY_HOPS` | `0` | Reverse proxies in front of the API that append to `X-Forwarded-For` |
| `API_PORT`, `LOG_LEVEL` | `8000`, `INFO` | Server port and log detail |

### Rate limiting behind proxies

Each chat turn costs two LLM calls, so the chat endpoints are rate limited with sliding windows ([`app/routes/rate_limit.py`](app/routes/rate_limit.py)). A rejected request uses no quota and gets `429` with `Retry-After`. Counters live in process memory: they reset on restart, and several replicas would need a shared store such as Redis.

A client is identified by its address. Behind reverse proxies, that address is the proxy's, so every visitor would share one bucket. To avoid this, set `TRUSTED_PROXY_HOPS` to the number of proxies that append to `X-Forwarded-For`. The client is then read that many entries from the right, so anything a caller forges on the left is ignored.

- **The web app reaches the API over the internal Docker network** (browser → Traefik → nginx → API): set `2`. This is only sound if the API has no shorter public path, since a caller could then pad the header.
- **The web app reaches the API through its public URL**: Traefik replaces the forwarded headers on that second pass, so the API can't tell visitors apart. Keep `0`, and either use the internal URL or set the per-client limits to `0`. The web app's nginx enforces its own per-visitor limits either way.

The global daily cap bounds cost in every setup.

## The whole pipeline

| Station | Repository | Walkthrough |
| --- | --- | --- |
| 1 · Scraper | [MedicalChatbotScraper](https://github.com/davidsanbric-dev/MedicalChatbotScraper) | [/scraper](https://medicalchatbot.demos.davieldev.com/scraper) |
| 2 · Worker | [MedicalChatbotWorker](https://github.com/davidsanbric-dev/MedicalChatbotWorker) | [/worker](https://medicalchatbot.demos.davieldev.com/worker) |
| 3 · Database | **MedicalChatbotAPI** (this one) | [/database](https://medicalchatbot.demos.davieldev.com/database) |
| 4 · Agent API | **MedicalChatbotAPI** (this one) | [/api](https://medicalchatbot.demos.davieldev.com/api) |
| 5 · Web app | [MedicalChatbotWeb](https://github.com/davidsanbric-dev/MedicalChatbotWeb) | [/interface](https://medicalchatbot.demos.davieldev.com/interface) · [chat](https://medicalchatbot.demos.davieldev.com/chat) |

Educational demo: the content comes from a public telehealth site and is not medical advice.
