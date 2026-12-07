# Archivist

An internal knowledge agent that answers from your own documents — built as a **stateful LangGraph agent** rather than a single LLM call. It classifies what you are asking for, decides whether to search your documents, asks which document you meant when the request is ambiguous, plans a sequence of tool calls, pauses for human approval on side-effecting actions, streams its response over SSE, and returns the full reasoning trace alongside the answer.

[Live demo](https://internal-ai-agents-ui.onrender.com) · FastAPI · LangGraph · pgvector / FAISS · Hybrid Search + ONNX Reranker · SSE Streaming · HITL Approval · JWT auth · Streamlit console

**Measured, not asserted:** an evaluation harness scores the intent router against the keyword baseline it falls back to — **96.3% vs 37.0%** on the 54 cases the prompt was tuned against, and **100% vs 31.0%** on 42 held-out cases — and retrieval over a 26-document corpus with near-duplicates at **87.2% hit@1 / 97.9% hit@4 / 0.93 MRR** across 47 questions, with a comparison benchmark across dense, BM25 + dense RRF hybrid, and ONNX cross-encoder reranked pipelines (`--retrieval-mode compare`). A separate **RAG quality suite** (`evals/rag_eval.py`, 16 cases) scores **faithfulness, context precision, and context recall** via Ragas, a structured Pydantic LLM-as-a-judge, or deterministic offline scoring. A regression gate in CI fails the build if metrics drop below `evals/thresholds.json`. The eval sets are author-written, not real user traffic; [evals/](evals/) says what that does and does not prove.

```bash
git clone https://github.com/vaibhavagarwal19/archivist.git
cd archivist
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your GROQ_API_KEY
alembic upgrade head
uvicorn app.main:app --reload
```

Then `streamlit run frontend/streamlit_app.py` and open <http://127.0.0.1:8501>.

---

## 1. What makes this more than an API wrapper

Most "chat with your docs" projects are one prompt and one retrieval call. This one routes each request through a compiled state graph where every decision is explicit, recorded, and independently testable.

```
                   ┌──────────────┐
                   │ detect_intent│  structured Pydantic LLM + keyword fallback
                   └──────┬───────┘
                          ▼
                   ┌──────────────┐
                   │plan_retrieval│  should we search at all?
                   └──────┬───────┘
                  search? │ no ──────────────────┐
                      yes ▼                      │
                   ┌──────────────┐              │
                   │   retrieve   │  pgvector/FAISS + BM25 RRF + ONNX reranker
                   └──────┬───────┘              │
                          ▼                      │
                   ┌──────────────┐              │
                   │clarify_request│ ambiguous?  │
                   └──┬────────┬──┘              │
              ask user│        │clear            │
                      │        ▼                 │
                      │ ┌──────────────────┐     │
                      │ │understand_document│ compress context
                      │ └────────┬─────────┘     │
                      │          ▼               │
                      │   ┌─────────────┐ ◄──────┘
                      │   │ plan_actions│  which tools, in what order
                      │   └──┬───────┬──┘
                      │ tools│       │none
                      │      ▼       │
                      │ ┌──────────────┐
                      │ │execute_actions│  pauses for HITL approval if side-effecting
                      │ └──────────────┘
                      ▼          ▼
                     ┌────────────┐
                     │  respond   │  streams tokens over SSE
                     └────────────┘
```

**Design decisions worth calling out:**

- **Strict Pydantic structured outputs with deterministic fallbacks.** Intent classification, retrieval planning, and action planning use schema-constrained Pydantic structured outputs — and each falls back to keyword heuristics when the model is unavailable or returns unparseable output. The agent degrades instead of failing. These fallbacks are pure functions covered by offline tests.
- **Hybrid search with cross-encoder reranking.** Retrieval combines dense vector similarity (`pgvector` on PostgreSQL, `FAISS` fallback on SQLite) with BM25 lexical matching via Reciprocal Rank Fusion (RRF), then reranks candidates with an in-process ONNX cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`).
- **Human-in-the-loop (HITL) approval with persistent checkpointing.** Actions like `create_ticket` and `send_email` pause the graph and persist state to SQLite/PostgreSQL via `SQLAlchemyCheckpointSaver`, so pending `approval_required` threads survive server restarts and multi-worker deployments until approved or rejected via `POST /api/v1/chat/{thread_id}/approve` or the Streamlit UI.
- **Real-time SSE token streaming.** `POST /api/v1/chat/stream` streams graph step updates, response tokens, and terminal `done` or `approval_required` events over Server-Sent Events, persisting conversation history before emitting the terminal event.
- **It asks instead of guessing.** When a request says "summarize the uploaded document" and several documents match, `clarify_request` returns the candidate list and asks which one, rather than silently picking the highest-scoring chunk.
- **Retrieval is scoped per user.** Chunks carry `owner_id` metadata and results are filtered to the caller, so one account's documents can never surface in another's answers.
- **Retrieved documents are treated as untrusted input.** Document text reaches a planner that can send email and file tickets, so it is delimited and labelled as data, scanned for injection phrasing, and — if flagged — the side-effecting tools are stripped from the plan. Email recipients are validated against addresses the *user* supplied, so an address that appears only inside a document is never contacted. Verified against a live poisoned document.
- **Conversations have memory.** Turns are persisted per user and thread, so "and who owns that?" resolves against what was actually said.
- **Every request is costed.** Token counts, an estimated price, and per-step latency are captured across all model calls in a request and surfaced in the UI.
- **The reasoning is visible.** Responses include the detected intent, confidence, the planner's stated reasoning, the planned tool steps, the retrieved context, and the executed calls. The Streamlit UI renders all of it, which makes the agent debuggable rather than a black box.

## 2. Architecture

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI | Async, typed, SSE streaming, generates OpenAPI docs for free |
| Agent | LangGraph | Explicit state machine beats an opaque agent loop for debuggability and HITL pauses |
| Chat model | Groq (`openai/gpt-oss-120b`) | Fast inference, generous free tier. Groq retired the Llama 3.1 chat models; check `/v1/models` for what your key can use |
| Embeddings | fastembed (`bge-small-en-v1.5`) | Runs in-process: no API key, no network, no separate service |
| Vector store | pgvector (Postgres) / FAISS (SQLite) | `VECTOR_STORE_BACKEND=auto` uses pgvector in deployment and FAISS locally; rebuildable from DB |
| Hybrid & Reranking | BM25 + RRF + ONNX (`ms-marco-MiniLM-L-6-v2`) | Improves ranking on near-duplicates and exact identifiers without external API calls |
| Persistence | SQLAlchemy + Alembic | Versioned schema; SQLite locally, Postgres + pgvector deployed |
| UI | Streamlit | Operator console with live SSE streaming, HITL approval, and reasoning trace |

**Chat and embedding providers are configured independently.** This matters: Groq serves no embeddings endpoint, so a single shared `LLM_BASE_URL` for both could never work.

## 3. API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check (public) |
| `POST` | `/api/v1/auth/register` | Create an account |
| `POST` | `/api/v1/auth/login` | Exchange credentials for a JWT |
| `GET` | `/api/v1/auth/me` | Current user |
| `POST` | `/api/v1/chat` | Ask the agent (pass `thread_id` to continue a conversation) |
| `POST` | `/api/v1/chat/stream` | Stream agent progress, tokens, and `approval_required`/`done` over SSE |
| `POST` | `/api/v1/chat/{thread_id}/approve` | Approve or reject pending side-effecting tool calls (HITL) |
| `DELETE` | `/api/v1/chat/{thread_id}` | Forget a conversation |
| `POST` | `/api/v1/generate-report` | Generate and store a report |
| `POST` | `/api/v1/summarize` | Summarize meeting notes |
| `POST` | `/api/v1/upload-doc` | Upload a text document for retrieval |
| `GET` | `/api/v1/upload-doc` | List your documents |
| `DELETE` | `/api/v1/upload-doc/{id}` | Delete a document, its file, and its vectors |
| `POST` | `/api/v1/workflow` | Run a multi-step tool workflow |

Everything except `/health` and the two auth routes requires `Authorization: Bearer <token>`. Interactive docs at `/docs`.

```bash
TOKEN=$(curl -s -X POST http://127.0.0.1:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"you@example.com","password":"StrongPass123"}' | jq -r .access_token)

curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"query":"What does the ops playbook say about payroll incidents?","use_rag":true}'
```

## 4. Configuration

Copy `.env.example` to `.env`. The only value you must supply is `GROQ_API_KEY`.

- **Vector store & retrieval:** `VECTOR_STORE_BACKEND=auto` selects `pgvector` when `DATABASE_URL` points to PostgreSQL and `FAISS` on SQLite. `HYBRID_SEARCH_ENABLED=true` and `RERANKER_ENABLED=true` (using `Xenova/ms-marco-MiniLM-L-6-v2`) are enabled by default and can be toggled in `.env`.
- **Embeddings:** Default to `fastembed`, which needs no key and no running service. Switch to `openai` or `ollama` via `EMBEDDING_PROVIDER` if you prefer. **Changing the embedding model changes the vector dimensions**, so rebuild the index afterwards:

```bash
python -m scripts.reindex          # all users
python -m scripts.reindex --user 3 # one user
```

Because document text lives in the database, the vector index is always reproducible and never needs backing up — which is also how deployment on an ephemeral filesystem works.

- **GitHub Issues (optional):** Set `GITHUB_TOKEN` and `GITHUB_REPO` (`owner/repo`) to have `create_ticket` open real GitHub Issues after HITL approval. When left blank, `create_ticket` runs in local dry-run mode.

### Tracing (optional)

Set `LANGSMITH_API_KEY` and `LANGSMITH_TRACING=true` to send traces to
[LangSmith](https://smith.langchain.com). Each request then appears as a nested
trace: the graph run at the top, with `detect_intent`, `plan_retrieval`,
`plan_actions` and `respond` as child spans carrying prompts, tokens and
latency. The `langsmith` package already ships as a dependency of
`langchain-core`, so there is nothing extra to install.

Two details worth knowing:

- The agent runs through LangChain and instruments itself, but `/generate-report`
  and `/summarize` call the OpenAI SDK directly. `llm_client.py` wraps that
  client with `wrap_openai`, otherwise enabling tracing would light up the chat
  agent and leave those two endpoints looking as though they make no model calls.
- Traces contain prompts, so retrieved document content leaves the deployment
  once tracing is on.

Tracing is opt-in and fails closed: with no API key the app behaves exactly as
before, which keeps local runs and CI unaffected. This is separate from the
per-request token/cost/latency figures shown in the UI, which work regardless.

Redis and Celery are optional. `ENABLE_BACKGROUND_TASKS` defaults to `false`; uploads work without a broker.

## 5. Development

```bash
pip install -r requirements-dev.txt
pytest                                             # 209 tests, no network
python -m evals.run_eval                           # all eval suites (intent + RAG LLM need GROQ_API_KEY)
python -m evals.run_eval --suite retrieval_hard --retrieval-mode compare
python -m evals.run_eval --suite rag_quality --judge llm
python -m evals.run_eval --baseline-only --check   # offline regression gate, what CI runs
ruff check app frontend scripts tests
alembic upgrade head                               # apply migrations
alembic revision --autogenerate -m "..."           # after changing a model
```

To run the `--suite rag_quality --judge ragas` benchmark using official Ragas metrics, install the optional eval dependencies (`pip install -r requirements-eval.txt`), kept separate so the production Docker image stays lean.

The test suite runs against throwaway SQLite and stubs the model and vector store, so it needs no API key and no network. The Streamlit console is covered too, via Streamlit's headless `AppTest` harness with the HTTP layer stubbed. CI runs lint, tests, a from-scratch migration, and the offline eval regression gate on every push to `master` and every pull request.

## 6. Running with Docker

```bash
cp .env.example .env   # add GROQ_API_KEY
docker compose up --build
```

Brings up Postgres (`pgvector/pgvector:pg16`), the API on `:8000`, and the UI on `:8501`. The embedding and reranker models are baked into the image so the first request after a deploy doesn't pay a download.

## 7. Known limitations

Stated plainly, because they are deliberate scope choices rather than oversights:

- **Email delivery is simulated; ticketing requires GitHub config.** `send_email` records a row in `workflow_actions` and reports it as queued (no SMTP is wired up). `create_ticket` opens real GitHub Issues when `GITHUB_TOKEN` and `GITHUB_REPO` are set, and otherwise records a local dry-run ticket.
- **Only text-like uploads are handled properly.** Files are decoded as UTF-8 with errors ignored, so a PDF or `.docx` will be accepted and indexed as garbage rather than rejected.
- **Retrieval ignores conversation history.** History informs intent detection and the final answer, but the search itself uses the raw query, so a follow-up like "and who owns that?" searches on those exact words. Rewriting follow-ups into standalone queries is the next planned change.
- **The eval sets are author-written.** Neither the intent cases nor the synthetic retrieval/RAG-quality corpora come from real users, so they are cleaner than real traffic and the scores are likely optimistic. Real queries labelled by someone else would be stronger evidence.
- **No refresh tokens or RBAC.** Access tokens expire in an hour and every account has identical permissions.
- **Injection detection is pattern-based.** It catches the common phrasings and is backed by recipient validation that does not depend on detection working, but a novel phrasing could still slip past the scanner. The enforcement layer is the one to rely on.

## 8. Project layout

```text
app/
├── api/routes/     FastAPI routers, one per capability (including SSE streaming & HITL approval)
├── api/deps.py     Bearer-token authentication
├── core/           Settings, logging, password + JWT handling
├── db/             Engine, session, startup checks
├── models/         SQLAlchemy ORM models (including pgvector DocumentChunk)
├── schemas/        Pydantic request/response contracts
├── services/       Agent, pgvector/FAISS + hybrid retrieval, guardrails, telemetry, conversations
└── tasks/          Optional Celery jobs
evals/              Labelled datasets, synthetic corpus, RAG quality suite, scoring harness, CI thresholds
alembic/            Migrations
frontend/           Streamlit UI
samples/            Example documents to upload
scripts/reindex.py  Rebuild the vector index from the database
tests/              Auth, routing, retrieval, streaming, HITL, and RAG eval tests
```
