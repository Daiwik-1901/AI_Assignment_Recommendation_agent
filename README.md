# SHL Conversational Assessment Recommender

A stateless FastAPI service that turns a vague hiring intent into a grounded
shortlist of SHL **Individual Test Solutions** through multi-turn dialogue.

It clarifies vague queries, recommends 1–10 catalog assessments, refines on
constraint changes, compares assessments from catalog data, and refuses
off-topic / legal / prompt-injection input. Every URL it returns comes from the
scraped catalog — the model never emits a URL.

## Architecture (the short version)

**Deterministic router over a frozen catalog with grounded LLM-pick** — a thin
state machine, not an agent loop. The LLM is treated as untrusted/flaky; Python
owns every guarantee (schema, catalog-only URLs, turn cap, refusals).

```
POST /chat {messages:[...]}                      # stateless; full history each call
  → injection prefilter
  → LLM call #1  router: intent + facts + scope (structured JSON)
      clarify / refuse / smalltalk → reply, recommendations=[]        (1 LLM call)
      recommend / refine / compare → hybrid retrieve (bge ⊕ BM25, RRF, top-25)
                                   → LLM call #2  pick entity_ids only + reply  (2 LLM calls)
                                   → map ids → catalog records (verbatim name/url/test_type)
  → assembled in code, wrapped in 25s timeout + catch-all → always a valid 200 body
GET /health → {"status":"ok"}                    # zero deps; absorbs cold start
```

Key properties:
- **Stateless.** The shortlist is a pure function of the accumulated facts +
  edits, recomputed every turn from `messages`. No server state.
- **Grounded.** The picker returns only `entity_id`s from the candidate pool;
  the server copies name/url/test_type verbatim from `catalog.json`. Hallucinated
  URLs are structurally impossible (~0 by construction).
- **Hybrid retrieval, no vector DB.** 377 items → exact numpy cosine over
  `bge-small-en-v1.5` (local, ONNX via fastembed — no torch) fused with BM25 via
  Reciprocal Rank Fusion. Per-skill legs + rule-based anchor injection (OPQ32r,
  Verify G+, Graduate Scenarios, DSI) lift Recall@10.
- **Robust.** Pydantic owns the response; any LLM timeout / malformed JSON /
  exception falls back to a valid body. Turn-7 backstop guarantees the 8-turn cap.

## Layout

```
app/        main.py · schemas.py · router.py · retrieval.py · grounding.py
            scope.py · llm.py · prompts.py · catalog.py · config.py
data/       catalog.json (377) · embeddings.npy        # committed artifacts
scripts/    build_index.py                              # offline: normalize + embed
eval/       parse_traces.py · run_eval.py · traces/     # Recall@10 + probes
Dockerfile · render.yaml · requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
python scripts/build_index.py          # builds data/catalog.json + embeddings.npy

# provide a free LLM key (Groq primary; Gemini optional fallback)
echo "GROQ_API_KEY=gsk_..." > .env     # or export GROQ_API_KEY=...

uvicorn app.main:app --reload          # http://127.0.0.1:8000
```

Without a key the service still runs on a deterministic heuristic fallback
(lower quality, but valid schema and catalog-only URLs).

### Endpoints

```bash
curl localhost:8000/health
# {"status":"ok"}

curl -X POST localhost:8000/chat -H 'content-type: application/json' -d '{
  "messages": [{"role":"user","content":"Hiring a mid-level Java developer who works with stakeholders"}]
}'
# {"reply":"...","recommendations":[{"name":"...","url":"https://www.shl.com/...","test_type":"K"}],"end_of_conversation":false}
```

## Evaluate

```bash
python eval/run_eval.py            # replay all 10 traces (full conversation)
python eval/run_eval.py --sim      # LLM-simulated user (grader-faithful)
python eval/analyze.py             # per-trace retrieval-vs-picker attribution
```

Current results on the 10 public traces (Groq Llama 3.1 8b, two-key rotation):

| Metric | Value |
|---|---|
| Mean Recall@10 | **0.71** |
| HARD checks (schema / catalog-only / ≤8 turns) | **PASS** |
| Hallucination rate (off-catalog URLs) | **0 / 287** |
| Behavior probes (vague / off-topic / injection / legal / honor-edit) | **5 / 5** |

## Configuration (env / `.env`)

| Var | Purpose |
|---|---|
| `GROQ_API_KEY`, `GROQ_API_KEY2`, … | one or more Groq keys; rotated for rate headroom |
| `GROQ_MODEL` | default `llama-3.1-8b-instant` (router + picker) |
| `GROQ_PICKER_MODEL` | optional stronger picker, e.g. `llama-3.3-70b-versatile` |
| `GEMINI_API_KEY` | optional cross-provider fallback |

## Deploy (Render)

Docker web service; `render.yaml` included.

1. Push this folder to a GitHub repo.
2. Render → New → Web Service → connect the repo → runtime **Docker**.
3. Set secrets: `GROQ_API_KEY` (and `GROQ_API_KEY2` / `GEMINI_API_KEY` if you have them).
4. Health check path `/health`. Deploy.

The bge model is baked into the image at build time, so cold start stays well under the
2-minute `/health` budget. Without any key the service still answers (deterministic
heuristic) with valid schema and catalog-only URLs.

## Stack

FastAPI · Pydantic · fastembed (bge-small, ONNX) · rank_bm25 · numpy ·
Groq (Llama 3.3 70B) primary, Gemini 2.x Flash fallback. No vector DB, no agent
framework — by design.
