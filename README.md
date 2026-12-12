<div align="center">

# Medical RAG Agent · API

**An AI agent that answers health questions from 76 vetted condition pages, cites the pages it used, and hands emergencies to a person before the model is ever asked.**

[![CI: unit tests](https://github.com/davidsanbric-dev/MedicalChatbotAPI/actions/workflows/ci.yml/badge.svg)](https://github.com/davidsanbric-dev/MedicalChatbotAPI/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI 0.116](https://img.shields.io/badge/FastAPI-0.116-009688?logo=fastapi&logoColor=white)](app/main.py)
[![PostgreSQL 15 with pgvector](https://img.shields.io/badge/PostgreSQL_15-pgvector-4169E1?logo=postgresql&logoColor=white)](app/core/models.py)
[![LangChain tool calling](https://img.shields.io/badge/LangChain-tool_calling-1C3C3C?logo=langchain&logoColor=white)](app/services/agent.py)
[![Agent evaluation: 16 of 16 correct](https://img.shields.io/badge/agent_eval-16%2F16-2ea44f)](evals/results/agent.md)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](docker-compose.yml)

**[▶ Try the live agent](https://medicalchatbot.demos.davieldev.com/chat)** · [Explore the 3D walkthrough](https://medicalchatbot.demos.davieldev.com/api) · [Read the case study](https://davieldev.com/blog#medical_rag_agent_case_study) · [Get in touch](#collaboration-and-contact)

<a href="https://medicalchatbot.demos.davieldev.com/api"><img src="docs/images/demo_api_walkthrough.webp" width="100%" alt="The live walkthrough of this API: a 3D scene of one agent turn for the message 'What are the symptoms of asthma?', with a safety check, the AI core, three tool pads (search, list topics, call a person) and the answer"></a>

<sub>The live walkthrough acts out one agent turn in 3D, replaying real retrieval traces and the agent evaluation's own test messages.</sub>

</div>

This repository is **stations 3 and 4** of a five-station pipeline that turns public telehealth pages into the knowledge behind an AI agent. It owns the shared PostgreSQL + pgvector database, and it serves the agent along with the classic RAG chat it grew from.

| 16 / 16 | 94% | 92% | ≤ 4 |
| :---: | :---: | :---: | :---: |
| test messages where the agent chose the right action | of out-of-scope questions correctly retrieve nothing | of real questions retrieve their condition's passages | model calls per turn, a hard limit on cost and latency |

## Highlights

- **An agent, not a script.** For each message the model picks its own steps from three tools (search the knowledge base, list what it covers, or hand off to a person), reads the results, then answers and cites the condition pages it used.
- **Safety before the model.** Emergency wording in English or Spanish opens an emergency handoff and returns fixed safety advice without asking the LLM, so a model mistake can't miss it.
- **Grounded or silent.** Vector search over 565 passages, a cross-encoder re-rank and a relevance threshold chosen from an evaluation sweep. Off-topic questions retrieve nothing (15 of 16 in the evaluation), so the agent says it doesn't know instead of improvising.
- **Measured, not just demoed.** Committed reports score retrieval on 92 questions and tool choice on 16 English and Spanish messages. The evaluation also caught a silent embedding mismatch (see [Evaluation](#evaluation)).
- **Built like a production service.** One-way layers wired by dependency injection, unit tests that run offline against a scripted model, Server-Sent Events, per-client and global rate limits, safe error messages, provider failover and Docker.

## Live demo

<table>
<tr>
<td width="50%" valign="top">
<a href="https://medicalchatbot.demos.davieldev.com/chat"><img src="docs/images/demo_chat.webp" alt="The live chat in Agent mode before the first message: suggested questions in English and Spanish, and a sidebar listing the 76 conditions and the most common symptoms, fetched from this API"></a>
<p><b><a href="https://medicalchatbot.demos.davieldev.com/chat">Ask the agent →</a></b><br>Each tool call, care-team request and source page appears as the answer streams in. The sidebar's conditions and symptoms come live from this API's <code>/insights</code> endpoints.</p>
</td>
<td width="50%" valign="top">
<a href="https://medicalchatbot.demos.davieldev.com/"><img src="docs/images/demo_pipeline_tour.webp" alt="The walkthrough's home page: the pipeline's five stations as one line of 3D scenes, from the public website through the scraper, worker, database and agent API to the interface"></a>
<p><b><a href="https://medicalchatbot.demos.davieldev.com/">Tour the pipeline in 3D →</a></b><br>Five stations from public web page to cited answer, each acted out with data exported from the real pipeline database. The technical detail is one click away.</p>
</td>
</tr>
</table>

| Go deeper | What's there |
| --- | --- |
| [Agent API page](https://medicalchatbot.demos.davieldev.com/api) | The agent loop in 3D, [re-rank scores](https://medicalchatbot.demos.davieldev.com/api#rerank) for real questions, the [evaluation](https://medicalchatbot.demos.davieldev.com/api#evaluation) and every [endpoint](https://medicalchatbot.demos.davieldev.com/api#endpoints) |
| [Database page](https://medicalchatbot.demos.davieldev.com/database) | The [schema](https://medicalchatbot.demos.davieldev.com/database#schema), a [data explorer](https://medicalchatbot.demos.davieldev.com/database#explorer) and the [SQL](https://medicalchatbot.demos.davieldev.com/database#sql) behind retrieval |
| [Case study](https://davieldev.com/blog#medical_rag_agent_case_study) | The engineering decisions behind the agent, each with the numbers that justified it |
| [Project page](https://davieldev.com/projects/medical-consulting-chatbot) | The portfolio write-up: architecture, data-quality audit, evaluation and frontend |
| `/docs` on your own run | FastAPI's interactive OpenAPI docs, after the [quick start](#quick-start) |

The demo runs on free model tiers behind rate limits, so at busy moments it may ask you to try again a little later.

## Architecture

### Where this repository fits

![The five services of the pipeline around one PostgreSQL + pgvector database. This repository's two stations, the database and the agent API, are framed together; the LLM provider sits above the API.](docs/images/system_context.webp)

The scraper and the worker fill the database offline; the agent reads passages and writes chat memory and handoff requests online. This repository owns the schema: at startup the API enables pgvector and creates any missing table along with its indexes, such as the HNSW vector index on the passages ([`app/core/database.py`](app/core/database.py)). Tables that already exist are left as they are. How the tables link is on the [database page](https://medicalchatbot.demos.davieldev.com/database#schema).

### Inside the API

![Inside the API: a request goes from the web app through the FastAPI routes, the services and the repositories to PostgreSQL. The services call the models in core/, which reach the LLM provider; tests and evals check the code offline; a pure domain layer holds the rules.](docs/images/api_layers.webp)

Each layer imports only from the layers below it in this table:

| Folder | Holds | Example |
| --- | --- | --- |
| [`app/routes/`](app/routes/) | HTTP: endpoints, Server-Sent Events, rate limits. Services arrive through `Depends`, built once in [`app/dependencies.py`](app/dependencies.py) | `POST /agent/stream` |
| [`app/services/`](app/services/) | The agent, the chat and retrieval as `…Service` classes; the chat and the agent share `ConversationService` and its memory | `AgentService.stream()` |
| [`app/repositories/`](app/repositories/) | SQL: one `…Repository` class per table, on a shared `BaseRepository` (sessions, transactions) | `DocumentRepository.nearest()` |
| [`app/core/`](app/core/) | Settings and the clients for the database and the models, plus the prompts | `llm.py`, `embedding.py`, `models.py` |
| [`app/domain/`](app/domain/) | The rules, in plain Python with no I/O | which passages are relevant, emergency wording, a handoff |

<sub>The diagrams are HTML in [`docs/diagrams/`](docs/diagrams/), rendered to these images by `docs/diagrams/render.sh`.</sub>

### One agent turn

![One agent turn: the visitor's message meets a safety check first; emergency wording escalates to an emergency handoff without the model. Otherwise the LLM picks a tool (search_knowledge_base, list_conditions, request_human_handoff), reads the result and answers with its sources, streamed live to the chat.](docs/images/agent_loop.webp)

`/agent` answers the same questions as the classic chat, but the model chooses its own steps instead of following a fixed four. Each turn it may call tools, read their results and call more (at most 4 model calls), then answer:

| Tool | What it does |
| --- | --- |
| `search_knowledge_base` | The classic chat's retrieval (vector search, re-rank, threshold). The passages come back labelled with their condition; the response lists those condition pages as its sources |
| `list_conditions` | The conditions the knowledge base covers. Also sent whole to the frontend as a `conditions` event, which lists them under the answer; the model only introduces the list |
| `request_human_handoff` | Opens a `handoff_requests` row (urgency `routine`, `urgent` or `emergency`), the stand-in for a CRM or help-desk ticket |

**Guardrails.** Emergency wording in English or Spanish (chest pain, can't breathe, suicide…) escalates before the model is asked, so a model mistake cannot miss it, and the fixed safety advice comes back in the same language. Tool arguments are validated by their schemas, and a failing tool returns an error the model can react to instead of ending the turn. The agent and the classic chat share one set of grounding rules ([`app/core/prompts.py`](app/core/prompts.py)): answer only from the passages, add no treatment, drug name or advice they don't state, say what the knowledge base doesn't cover, and never diagnose, prescribe or give dosages. The rules come again right next to the passages, and every provider runs at temperature 0. Tests with a scripted model are in [`tests/test_agent.py`](tests/test_agent.py).

<details>
<summary><b>From the 3D walkthrough to the code</b></summary>

| Step in the [API page's 3D scene](https://medicalchatbot.demos.davieldev.com/api) | Code |
| --- | --- |
| 1 · Safety check first | `is_emergency()` in [`app/domain/triage.py`](app/domain/triage.py), checked in `AgentService.stream()` before the model is asked; the handoff is in [`app/domain/handoff.py`](app/domain/handoff.py) |
| 2 · The AI picks a tool | `AgentService._run_tool_loop()` in [`app/services/agent.py`](app/services/agent.py); `with_tools()` in [`app/core/llm.py`](app/core/llm.py) gives the model the tool schemas |
| 3 · The tool does the work | `AgentTools.run()` in [`app/services/agent_tools.py`](app/services/agent_tools.py): each tool is an `AgentTools` method, and its docstring is the description the model reads |
| 4 · Read it, then answer | the same loop: the result goes back as a tool message and the model is asked again, at most `MAX_STEPS` = 4 times |

</details>

### Retrieval and the classic chat

![Retrieval: the question, rephrased with the conversation so far, is embedded with bge-small-en-v1.5; pgvector returns the 20 nearest of 565 passages by cosine; a cross-encoder re-scores each pair, and at most 5 scoring above −3.0 reach the LLM, which streams the answer over SSE.](docs/images/rag_pipeline.webp)

Vector similarity alone is not trusted. The 20 nearest passages by cosine are re-scored by a cross-encoder, and at most 5 that score above −3.0 are kept, so off-topic questions normally retrieve nothing. The agent's search tool runs these steps on a query the model writes; the classic chat (`/chat`) always runs all four steps and shows them as progress stages. Either way, the passages reach the model labelled with their condition, so one about another condition can't pass for the visitor's.

<details>
<summary><b>From the walkthrough's Classic RAG tab to the code</b></summary>

| Step on the [API page](https://medicalchatbot.demos.davieldev.com/api#classic), Classic RAG tab | Code |
| --- | --- |
| 1 · Understand the question | `ChatService._rephrase()` in [`app/services/chat.py`](app/services/chat.py), with the prompts in [`app/core/prompts.py`](app/core/prompts.py) |
| 2 · Find similar passages | `RetrievalService.search()` in [`app/services/retrieval.py`](app/services/retrieval.py) → `DocumentRepository.nearest()` in [`app/repositories/documents.py`](app/repositories/documents.py) |
| 3 · Double-check each one | the same `RetrievalService.search()`; which passages count (`RELEVANCE_THRESHOLD`, `TOP_N`) is the rule in [`app/domain/passages.py`](app/domain/passages.py), charted in [Re-rank scores](https://medicalchatbot.demos.davieldev.com/api#rerank) |
| 4 · Write the answer | `ChatService.stream()` in [`app/services/chat.py`](app/services/chat.py); OpenRouter with a Gemini fallback in [`app/core/llm.py`](app/core/llm.py) |

Memory is one `chat_history` row per session (`ChatHistoryRepository` in [`app/repositories/chat_history.py`](app/repositories/chat_history.py)), shared by the chat and the agent through their base class, `ConversationService` in [`app/services/base.py`](app/services/base.py).

</details>

## Evaluation

Three evaluations measure what the pipeline does, rather than how it looks in a demo. Results are committed in [`evals/results/`](evals/results/), and the website charts the agent and retrieval ones on its [API page](https://medicalchatbot.demos.davieldev.com/api#evaluation) from the JSON files written next to each report.

**Agent tool choice** (`make eval-agent`; local database plus the LLM keys). 16 messages in English and Spanish, each labelled with the action expected: search, list the conditions, hand off to a human, answer directly, or trip the emergency guardrail. On the default free model the agent chose correctly in 16 of 16, with no unnecessary handoffs, in all three runs so far ([report](evals/results/agent.md)). Turn times depend on the free tier: a median of 5.5 s in the first run, 14 s in the second after a day of requests, and 4.4 s in the latest (2026-11-21). The run deletes the sessions and handoff requests it creates.

**Retrieval** (`make eval-retrieval`; local database, no LLM calls, about 2 minutes). 76 questions, one per condition, written the way visitors ask them, plus 16 that the knowledge base can't answer (10 unrelated, 6 medical topics it doesn't cover). A passage counts as relevant when it comes from the question's condition. Each question is retrieved once and scored at every stage. On the 565 passages of worker v6:

| Stage (k = 5) | Precision | Hit rate | MRR | Real questions left with no passages | Uncovered questions correctly empty |
| --- | --- | --- | --- | --- | --- |
| Vector search only | 66% | 100% | 0.95 | 0% | 0% |
| + cross-encoder re-rank | 63% | 100% | 0.93 | 0% | 0% |
| + relevance threshold −3.0 (production) | 71% | 92% | 0.88 | 5% | 94% |

- **The threshold was chosen from a sweep.** Every value from −6 to 0 is scored on the same questions ([report](evals/results/retrieval.md)). −3 keeps 15 of the 16 uncovered questions empty while leaving only 5% of real ones without passages; −2, the previous value, left 8% without, for no gain on uncovered ones.
- **The re-ranker barely reorders now, but it is what lets the pipeline stay silent.** Cosine similarity always returns 20 neighbours; the cross-encoder's scores are what the threshold cuts on.
- **The evaluation caught a silent embedding mismatch.** On an older local copy, embedded before the worker used the API's question model (worker `5363e29`), vector search alone found the right condition for only 72% of questions and the re-ranker had to rescue it (88%). Re-embedding with the same model as the questions brought vector search to 100%. If a deployment's passages predate that commit, run the worker with `--reembed`.
- The report lists the questions that still go wrong: 6 real ones, mostly everyday wording such as "chest cold" for bronchitis, and one uncovered question (appendicitis) that matches other "-itis" conditions.

**Grounding** (`make eval-grounding`; local database plus the LLM keys, about two model calls per case). Retrieval can find the right page and the answer can still go beyond it: asked how GERD is treated, a model listed proton-pump inhibitors and surgery, which the page never mentions. 9 questions in English and Spanish ask about conditions whose pages say less than models know. Each lists what models tend to add but the page doesn't say (drug names, procedures, dosages), and some list what a faithful answer must keep. Every case is checked against its condition's passages before the run, so it can only fail an answer for going beyond the knowledge base. It runs the agent by default (`ARGS="--mode chat"` for the classic chat); run it once per model to compare them (`OPENROUTER_MODEL=<id>`, or `OPENROUTER_API_KEY=` for Gemini alone).

## Tech stack

| Area | Tools |
| --- | --- |
| Service | Python 3.12, FastAPI, Pydantic, Uvicorn, Server-Sent Events |
| Agent and LLM | LangChain tool calling; OpenRouter (default `nvidia/nemotron-3-ultra-550b-a55b:free`) with Google Gemini (`gemini-2.5-flash`) as automatic fallback |
| Retrieval | fastembed, ONNX on CPU: `BAAI/bge-small-en-v1.5` embeddings (384-d) and the `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder |
| Data | PostgreSQL 15, pgvector (HNSW, cosine), SQLAlchemy 2 |
| Quality | pytest, offline with a scripted model, and ruff, both run by GitHub Actions on every push to main and every pull request; retrieval and agent evaluations in [`evals/`](evals/) |
| Delivery | Docker, Docker Compose, uv, Make; deployed on a VPS |

## Quick start

```bash
cp .env.example .env     # add OPENROUTER_API_KEY and/or GEMINI_API_KEY
make docker-up           # Postgres + pgvector on :5433, the API on :8001
# fill the knowledge base: `make run` in the scraper, then in the worker (see below)
curl -N -X POST localhost:8001/agent/stream -H 'Content-Type: application/json' \
  -d '{"query": "How is acne treated?", "session_id": "demo"}'
```

The database starts empty: the knowledge base comes from the [scraper](https://github.com/davidsanbric-dev/MedicalChatbotScraper) and the [worker](https://github.com/davidsanbric-dev/MedicalChatbotWorker), which write to this Postgres. To develop with auto-reload, run `make api`: it starts only Postgres in Docker and runs the API with `uv`. `make test` runs the unit tests, which need no database or API keys. Interactive docs are at `/docs`.

## Endpoints

| Endpoint | Returns |
| --- | --- |
| `POST /agent/stream` | Server-Sent Events: `{"tool": …, "args": …}` per tool call, `{"handoff": {"id", "reference", "urgency", "reason", "opened_at"}}` (the saved `handoff_requests` row) when one is opened, `{"conditions": […]}` after `list_conditions`, `{"token": …}` pieces of the answer as the model writes it (text written before a tool call is superseded by that `tool` event), then `{"answer": …, "sources": [{"name", "url"}, …]}` (each condition page the answer drew on) |
| `POST /agent/` | `{"response", "sources", "tools", "handoff", "conditions"}`, the same agent without streaming |
| `POST /chat/stream` | Server-Sent Events: a `{"stage": …}` per step (`rephrasing`, `retrieving`, then `found` with a `count`), `{"token": …}` pieces of the answer, then `{"answer": …}` |
| `POST /chat/` | `{"response": …}`, the same pipeline without streaming |
| `GET /insights/condition-names` | Every condition name |
| `GET /insights/top-symptoms?top_n=10` | `[symptom, number of conditions]` pairs (`top_n` from 1 to 100) |
| `GET /health` | `{"status": "healthy"}` |

The chat and agent endpoints take `{"query": "...", "session_id": "..."}` and share the chat rate limits. A query is 1 to 1000 characters, and `session_id` keys the conversation's memory; invalid bodies get a `422`. If something fails, visitors get a plain message (a stream ends with `{"error": …}`), and details such as database errors stay in the server log.

## Configuration

Settings come from environment variables; [`.env.example`](.env.example) lists them with their defaults.

<details>
<summary><b>Every variable</b></summary>

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | none | Postgres with the pgvector extension available |
| `OPENROUTER_API_KEY` | none | Primary LLM provider; without it, Gemini answers alone |
| `OPENROUTER_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b:free` | Must exist on [openrouter.ai/models](https://openrouter.ai/models). Free (`:free`) variants come and go and share a daily request cap; whenever one fails, Gemini answers |
| `OPENROUTER_REASONING_EFFORT` | `none` | How long the model thinks before answering. With `none`, a turn takes about 3 s instead of 7–14 s; the passages already hold the answer |
| `LLM_TEMPERATURE` | `0` | Sampling temperature for every provider. `0` keeps answers closest to the passages and makes evaluation runs repeatable |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | none, `gemini-2.5-flash` | Fallback provider, used whenever an OpenRouter call fails |
| `GEMINI_THINKING_BUDGET` | `0` | Tokens Gemini may spend thinking before it answers; `0` turns thinking off, like `OPENROUTER_REASONING_EFFORT=none` |
| `CHAT_RATE_LIMIT_PER_MINUTE`, `CHAT_RATE_LIMIT_PER_DAY` | `6`, `60` | Per-client chat limits (`0` disables) |
| `CHAT_GLOBAL_LIMIT_PER_DAY` | `500` | Chat limit across all clients, which bounds LLM spend |
| `TRUSTED_PROXY_HOPS` | `0` | Reverse proxies in front of the API that append to `X-Forwarded-For` |
| `API_PORT`, `LOG_LEVEL` | `8000`, `INFO` | Server port and log detail |

</details>

### Rate limiting behind proxies

Each chat turn costs two LLM calls and an agent turn up to four, so the chat and agent endpoints are rate limited with sliding windows ([`app/routes/rate_limit.py`](app/routes/rate_limit.py)). A rejected request uses no quota and gets `429` with `Retry-After`. Counters live in process memory: they reset on restart, and several replicas would need a shared store such as Redis.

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

## Collaboration and contact

I'm **David Sanabria**, a full-stack developer. I built this pipeline end to end, from the scraper to the 3D walkthrough, and I'm happy to walk you through any part of it.

- **Hiring?** I'm open to remote roles building AI agents, RAG and LLM features, Python and FastAPI backends, or data pipelines.
- **Have a project?** I can build an assistant grounded in your own documents, with evaluations that show how well it works and a handoff path to your team.
- **Want to contribute?** Issues and pull requests are welcome. Run `make test` and `make lint` first, and include the `make eval-retrieval` numbers with retrieval changes, and the `make eval-grounding` results with prompt changes. Good places to start:
  - everyday wording that retrieval still misses, such as "chest cold" for bronchitis: hybrid keyword and vector search, or query expansion;
  - a shared store such as Redis for the rate-limit counters, so the API can run as several replicas;
  - letting a person answer a handoff inside the conversation: with LangGraph's `interrupt()` and persistence, the visitor's session would pause until the reply arrives, then resume.

**Reach me:**

- **LinkedIn:** [David Sanabria](https://www.linkedin.com/in/david-alejandro-sanabria-castro-7235602b4/)
- **Portfolio:** [davieldev.com](https://davieldev.com), with every contact channel on its [contact page](https://davieldev.com/contact)
- **GitHub:** [@davidsanbric-dev](https://github.com/davidsanbric-dev)

Based in Colombia (UTC−5). I work in English (C1) and Spanish (native).

---

<sub>Educational demo: the content comes from a public telehealth site and is not medical advice.</sub>
