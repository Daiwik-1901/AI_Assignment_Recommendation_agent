# Approach — Conversational SHL Assessment Recommender

## Problem framing
Take a recruiter from a vague intent ("I'm hiring a Java developer") to a grounded
shortlist of SHL **Individual Test Solutions** through dialogue: clarify when vague,
recommend 1–10 items, refine on constraint changes, compare from catalog data, and
refuse off-topic/legal/injection — over a **stateless** API, ≤8 turns, ≤30 s/turn,
scored on schema compliance, catalog-only items, **Recall@10**, and behavior probes.

## Design choices
**Deterministic router over a frozen catalog with grounded LLM-pick — a thin state
machine, not an agent loop.** The LLM is treated as an untrusted, flaky component;
Python owns every guarantee the grader checks. Per turn:

1. **Injection prefilter** (regex) before any LLM call.
2. **LLM call #1 — router**: one structured-JSON call does intent classification,
   cumulative fact extraction, scope/injection detection, and edit detection.
3. Branch: `clarify`/`refuse`/`smalltalk` answer in **1 call**; `recommend`/`refine`/
   `compare` run **hybrid retrieval** then **LLM call #2 — picker** (returns catalog
   `entity_id`s only) → **2 calls** total. Max 2 LLM calls/turn keeps us under 30 s.

**The decision layer (what makes it an agent, not a RAG chatbot).** Before retrieving,
the agent decides *whether it knows enough*. A bare technical role with no seniority
("I am hiring a Java backend developer") is **clarified, not answered** — entry vs senior
vs lead changes the right tests — via a deterministic seniority gate plus the router's own
judgement. When it does recommend, the battery is **shaped to be balanced and focused**:
at most one knowledge test per named skill (a recruiter won't run seven Java tests), plus a
cognitive and a personality measure, ranked most-central-first, with the **reasoning carried
in the `reply`** ("Core Java covers OOP/collections/concurrency; Verify G+ measures
reasoning; OPQ32r covers workplace behaviour"). Per-item scores/reasons are computed
internally but the output stays exactly `{name, url, test_type}` — the schema is
non-negotiable, so reasoning lives in `reply`.

**Why no agent framework / vector DB.** With 377 items, exact numpy cosine is the
retrieval ceiling — ANN would only *lower* recall. A bounded state machine has a tiny
failure surface and exact, defensible call counts; LangChain/LangGraph would add chaos
we'd have to defend. Both are deliberate omissions.

**Statelessness.** The API round-trips only `{role, content}` text, so prior structured
recommendations are never echoed back. We therefore make the shortlist a **pure function
of the accumulated facts + edits, recomputed every turn** from the message history — no
server state, and "refine" (`add AWS, drop REST`) is just a recompute with updated facts.

## Data & catalog
The catalog was provided pre-scraped (377 records). `scripts/build_index.py` normalizes
it into `data/catalog.json` (`id`, `name`, `url`, `test_type`, `description`, `job_levels`,
…), maps the full-name `keys` to the single-letter `test_type` codes (A/B/C/D/E/K/P/S,
comma-joined for multi-key items, matching the trace format `"K,S"`), and builds a
`search_text` field (`name + description + keys + job_levels`) that is the only field
embedded/indexed. Embeddings are precomputed to `data/embeddings.npy`. Both artifacts are
committed, so request time does **zero** scraping or model download.

## Retrieval setup
In-memory **hybrid**: dense `bge-small-en-v1.5` (cosine over the 377×384 matrix) fused
with **BM25** via Reciprocal Rank Fusion (k=60). BM25 is the lever for exact technical
tokens (Java, Docker, OPQ, HIPAA) that dense embeddings wash out. Two recall multipliers:
- **Per-skill legs** — each extracted skill gets its own dense+BM25 retrieval, so a
  multi-skill JD (C9) surfaces one knowledge test per skill.
- **Anchor injection** — rule-based addition of the products that recur across nearly
  every gold shortlist (OPQ32r, Verify G+, Graduate Scenarios, DSI) into the pool; the
  picker still decides, and explicit drops override.

The pool is **top-25** (≥2× the K=10 cutoff), since Recall@10 is bounded by pool recall.

## Prompt design
- **Router** (system + history → one JSON object): explicitly told that a *specific*
  first message is **not** vague (recommend, don't clarify), to take latest-wins on
  corrections, to route legal/off-topic/injection to `refuse`, and to fill `edits.add/drop`.
- **Picker** (system + facts + candidate list → `{ranked_ids, reply}`): may only choose
  ids from the candidate list, builds a sensible battery (cover each skill + add cognitive
  + personality when appropriate), honors add/drop, orders best-fit first.
- **Compare**: a grounded variant fed only the two items' catalog fields — "do not use
  outside knowledge."

## Grounding / anti-hallucination
The picker never sees or emits a URL — it returns `entity_id`s, and Python maps them to
frozen catalog records, copying name/url/test_type **verbatim**; unknown ids are dropped.
Off-catalog URLs are therefore structurally impossible.

## Robustness
Pydantic owns the response, which is assembled in code (never raw model output). LLM JSON
is extracted+repaired locally (balanced-brace scan) with a retry then a Gemini fallback.
The whole handler runs inside a 25 s timeout + catch-all that returns a valid body on any
failure, so `/chat` never 500s or breaks schema. A turn-7 backstop forces a commit before
the 8-turn cap. A deterministic heuristic stands in when no LLM key is configured.

## Evaluation & what moved the needle
`eval/run_eval.py` replays the 10 public traces (gold = the final agent table) and reports
Mean Recall@10, **pool-recall** (retrieval ceiling, to localize failures), HARD checks, and
behavior probes.

| Configuration | Mean Recall@10 | Probes | Notes |
|---|---|---|---|
| Heuristic (no LLM), keyword query only | 0.685 | 3/5 | floor; no skill extraction, no edit/off-topic parsing |
| Retrieval ceiling (pool@50, good facts) | ~0.97 | — | C9 0.43→1.0, C2→1.0, C1→1.0, C5 0.8 — retrieval is not the bottleneck |
| LLM router + picker, first iteration | 0.66 | 5/5 | exposed a bug: picker returned ids as **JSON ints** → 2 traces got 0 picks |
| + int-id fix, raw-text retrieval leg, dual anchor-ensure | **0.713** | **5/5** | C8 0→1.0, C9 0.86; **0/287 off-catalog URLs** |

**What moved the needle, in order:** (1) the heuristic floor was held down almost entirely
by missing *fact extraction* — with skills extracted, per-skill legs fire and pool-recall is
~0.97, so retrieval was never the bottleneck. (2) A real bug surfaced by the eval: the picker
emitted `entity_id`s as JSON numbers, failing validation on two traces — coercing to `str`
recovered them. (3) A **raw-conversation-text retrieval leg** caught specific products the
router didn't lift into facts (Medical Terminology, MS Word, Basic Statistics). (4) A
**deterministic OPQ32r + Verify anchor-ensure** recovered the personality/cognitive anchors the
small model kept omitting. Hallucination stayed **0** by construction throughout.

**What didn't work / tradeoffs.** (1) `torch`/`sentence-transformers` have no wheels on the
local Python 3.14 → switched to **fastembed (ONNX)** for the same bge-small model with no
torch (also shrinks the image / speeds cold start). (2) A **mixed 8b-router + 70b-picker** setup
scored higher per call but the 70b free tier's tiny *daily* token budget exhausted mid-run
(45% of calls fell back), so we run **8b for both** (ample budget, reliable) and compensate with
deterministic anchor-ensures; 70b is an opt-in env override. (3) Rotating **two Groq keys** with
automatic failover roughly doubles the rate budget and removed rate-limit contamination from the
eval. (4) Padding toward 10 lifted recall but produced over-broad, look-alike lists (many Java
variants), so we replaced it with a focused picker + diversity-aware fallback that respects edits.

## AI tools used
Built with **Claude Code** (agentic coding): used to research the catalog/stack, generate
two independent architecture designs and synthesize the leanest one, scaffold the modules,
and write the eval harness. All design decisions and the code are understood and defensible.

## Stack & justification
FastAPI + Pydantic (matches the spec; Pydantic is the schema guarantee) · fastembed bge-small
+ rank_bm25 + numpy (exact, lean, no vector DB at 377 items, no torch) · Groq Llama 3.1 8b-instant
for router and picker, with two API keys rotated for rate headroom and an optional 70b picker /
Gemini fallback (free tiers, ~1.5 s per turn, 2 calls well inside the 30 s budget) · Render
(Docker; bge baked in so cold start fits the 2-min `/health` budget).
