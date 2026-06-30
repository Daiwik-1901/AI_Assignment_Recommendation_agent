"""Frozen catalog + in-memory retrieval index.

Loads the committed artifacts (catalog.json, embeddings.npy) once at startup,
builds a BM25 index over `search_text`, and lazily loads the bge-small query
embedder. No vector DB: 377 items -> exact numpy cosine.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import config

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


# Anchor products that recur across nearly every gold shortlist. Matched by a
# substring against catalog names at load time and resolved to ids.
ANCHOR_DEFS = {
    "personality": "Occupational Personality Questionnaire OPQ32r",
    "cognitive": "SHL Verify Interactive G+",
    "graduate_sjt": "Graduate Scenarios",
    "safety": "Dependability and Safety Instrument (DSI)",
}


class CatalogIndex:
    def __init__(self) -> None:
        self.records: List[dict] = json.loads(
            config.CATALOG_PATH.read_text(encoding="utf-8")
        )
        self.by_id: Dict[str, dict] = {r["id"]: r for r in self.records}
        self.emb: np.ndarray = np.load(config.EMBEDDINGS_PATH).astype(np.float32)
        assert self.emb.shape[0] == len(self.records), "embeddings/catalog length mismatch"

        from rank_bm25 import BM25Okapi

        self._corpus_tokens = [tokenize(r["search_text"]) for r in self.records]
        self.bm25 = BM25Okapi(self._corpus_tokens)

        # name -> id (lowercased exact and a relaxed contains lookup for anchors)
        self._name_lower = [(r["name"].lower(), r["id"]) for r in self.records]
        self.anchors: Dict[str, str] = {}
        for key, name in ANCHOR_DEFS.items():
            rid = self._resolve_name(name)
            if rid:
                self.anchors[key] = rid

        self._embedder = None  # lazy

    # --- embedding ---------------------------------------------------------
    @property
    def embedder(self):
        if self._embedder is None:
            from fastembed import TextEmbedding

            kwargs = {}
            if config.FASTEMBED_CACHE:
                kwargs["cache_dir"] = config.FASTEMBED_CACHE
            self._embedder = TextEmbedding(config.EMBED_MODEL, **kwargs)
        return self._embedder

    def embed_query(self, text: str) -> np.ndarray:
        vec = next(iter(self.embedder.query_embed([text or ""])))
        v = np.asarray(vec, dtype=np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n else v

    # --- search legs -------------------------------------------------------
    def dense_search(self, text: str, k: int) -> List[str]:
        if not text.strip():
            return []
        q = self.embed_query(text)
        scores = self.emb @ q
        idx = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [self.records[i]["id"] for i in idx]

    def bm25_search(self, query: str, k: int) -> List[str]:
        toks = tokenize(query)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        if not np.any(scores):
            return []
        idx = np.argsort(-scores)[:k]
        return [self.records[i]["id"] for i in idx if scores[i] > 0]

    # --- helpers -----------------------------------------------------------
    def _resolve_name(self, name: str) -> Optional[str]:
        nl = name.lower()
        for n, rid in self._name_lower:
            if n == nl:
                return rid
        for n, rid in self._name_lower:
            if nl in n or n in nl:
                return rid
        return None

    def find_by_name(self, query: str, limit: int = 3) -> List[dict]:
        """Loose name match used for `compare` targets."""
        ql = query.lower().strip()
        if not ql:
            return []
        exact = [r for r in self.records if r["name"].lower() == ql]
        if exact:
            return exact[:limit]
        qtok = set(tokenize(query))
        scored = []
        for r in self.records:
            ntok = set(tokenize(r["name"]))
            overlap = len(qtok & ntok)
            if ql in r["name"].lower():
                overlap += 5
            if overlap:
                scored.append((overlap, r))
        scored.sort(key=lambda t: -t[0])
        return [r for _, r in scored[:limit]]


_INDEX: Optional[CatalogIndex] = None


def get_index() -> CatalogIndex:
    global _INDEX
    if _INDEX is None:
        _INDEX = CatalogIndex()
    return _INDEX
