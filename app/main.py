"""FastAPI service: GET /health and POST /chat.

/chat is wrapped in a hard timeout + catch-all so it ALWAYS returns a valid,
schema-compliant body at HTTP 200 — never a 500, never an invalid shape.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from . import config
from .catalog import get_index
from .router import handle_turn
from .schemas import ChatRequest, ChatResponse

log = logging.getLogger("shl")
logging.basicConfig(level=logging.INFO)

_SAFE_FALLBACK = ChatResponse(
    reply=("Sorry — I had trouble with that. Could you tell me about the role you're "
           "hiring for and I'll suggest SHL assessments?"),
    recommendations=[],
    end_of_conversation=False,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the catalog + embeddings + BM25 (and the query embedder) at startup so
    # the first /chat is fast. /health stays dependency-free for cold-start probes.
    try:
        idx = get_index()
        await asyncio.to_thread(idx.embed_query, "warmup")
        log.info("Index warmed: %d catalog items; LLM available=%s",
                 len(idx.records), config.llm_available())
    except Exception:  # never block startup / health on warmup failure
        log.exception("Index warmup failed")
    yield


app = FastAPI(title="SHL Assessment Recommender", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    messages = [m.model_dump() for m in req.messages]
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(handle_turn, messages),
            timeout=config.REQUEST_TIMEOUT_S,
        )
        return result
    except asyncio.TimeoutError:
        log.warning("handle_turn timed out after %ss", config.REQUEST_TIMEOUT_S)
        return _SAFE_FALLBACK
    except Exception:
        log.exception("handle_turn failed")
        return _SAFE_FALLBACK


# Belt-and-suspenders: if request validation itself fails, still answer on-contract.
@app.exception_handler(Exception)
async def _catch_all(request, exc):  # pragma: no cover
    log.exception("Unhandled error")
    return JSONResponse(status_code=200, content=_SAFE_FALLBACK.model_dump())
