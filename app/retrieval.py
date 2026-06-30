"""Hybrid retrieval: dense (bge-small) + BM25, fused with Reciprocal Rank Fusion.

Recall@10 is bounded by the candidate-pool recall, so we cast a wide net:
an overall dense + BM25 query, PLUS per-skill legs (so a multi-skill JD surfaces
one knowledge test per skill), PLUS rule-based anchor injection.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from . import config
from .catalog import CatalogIndex
from .schemas import Facts


def _rrf_fuse(ranked_lists: List[List[str]], k: int) -> List[str]:
    scores: Dict[str, float] = {}
    for lst in ranked_lists:
        for rank, rid in enumerate(lst):
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank + 1)
    return [rid for rid, _ in sorted(scores.items(), key=lambda t: -t[1])]


def build_dense_query(facts: Facts) -> str:
    bits = []
    if facts.role:
        bits.append(facts.role)
    if facts.seniority:
        bits.append(facts.seniority)
    if facts.must_have:
        bits.append("skills: " + ", ".join(facts.must_have))
    if facts.nice_to_have:
        bits.append("also: " + ", ".join(facts.nice_to_have))
    if facts.free_text_intent:
        bits.append(facts.free_text_intent)
    return ". ".join(b for b in bits if b).strip()


def build_bm25_query(facts: Facts) -> str:
    return " ".join(
        [facts.role, facts.seniority] + facts.must_have + facts.nice_to_have
        + [facts.free_text_intent]
    ).strip()


def _wants_battery(facts: Facts) -> bool:
    """Heuristic: does this look like a hiring battery (vs a narrow single-test ask)?"""
    blob = " ".join([facts.role, facts.seniority, facts.free_text_intent]).lower()
    return bool(facts.role or facts.seniority or "hir" in blob or "role" in blob
                or "candidate" in blob or "screen" in blob)


def _anchor_ids(index: CatalogIndex, facts: Facts) -> List[str]:
    blob = " ".join(
        [facts.role, facts.seniority, facts.free_text_intent]
        + facts.must_have + facts.nice_to_have
    ).lower()
    out: List[str] = []
    a = index.anchors
    if _wants_battery(facts):
        if "personality" in a:
            out.append(a["personality"])            # OPQ32r default personality
        if "cognitive" in a and any(
            w in blob for w in ["graduate", "manager", "management", "senior", "professional",
                                 "analyst", "lead", "trainee", "engineer", "developer"]
        ):
            out.append(a["cognitive"])              # Verify G+ cognitive
    if "graduate" in blob and "graduate_sjt" in a:
        out.append(a["graduate_sjt"])
    if any(w in blob for w in ["safety", "safety-critical", "dependab", "reliab", "compliance"]):
        if "safety" in a:
            out.append(a["safety"])
    return out


def retrieve(index: CatalogIndex, facts: Facts, pool_size: Optional[int] = None,
             raw_text: str = "") -> List[dict]:
    pool_size = pool_size or config.POOL_SIZE
    legs: List[List[str]] = []

    dq = build_dense_query(facts)
    bq = build_bm25_query(facts)
    if dq:
        legs.append(index.dense_search(dq, config.PER_LEG_K))
    if bq:
        legs.append(index.bm25_search(bq, config.PER_LEG_K))

    # Raw conversation text: catches specific products/skills the router didn't
    # lift into facts (e.g. "Medical Terminology", "MS Word", "Basic Statistics").
    if raw_text:
        legs.append(index.bm25_search(raw_text, config.PER_LEG_K))
        legs.append(index.dense_search(raw_text[:600], 15))

    # Per-skill legs: ensure each named skill gets its own knowledge test in the pool.
    for term in (facts.must_have + facts.nice_to_have):
        term = term.strip()
        if not term:
            continue
        legs.append(index.bm25_search(term, 6))
        legs.append(index.dense_search(term, 6))

    fused = _rrf_fuse([l for l in legs if l], config.RRF_K)

    # Inject anchors near the front of the pool (picker still decides).
    anchors = _anchor_ids(index, facts)
    ordered: List[str] = []
    seen = set()
    for rid in anchors + fused:
        if rid and rid not in seen and rid in index.by_id:
            seen.add(rid)
            ordered.append(rid)

    return [index.by_id[rid] for rid in ordered[:pool_size]]
