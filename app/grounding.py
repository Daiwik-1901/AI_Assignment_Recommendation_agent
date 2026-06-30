"""Grounding: turn picker entity-ids into verbatim catalog recommendations.

The LLM only ever returns ids from the candidate pool; here we map ids -> frozen
catalog records and copy name/url/test_type VERBATIM. Unknown ids are dropped,
so a hallucinated or malformed id can never produce an off-catalog URL.
"""
from __future__ import annotations

from typing import List

from .catalog import CatalogIndex, tokenize
from .schemas import Recommendation


def _matches_drop(name: str, drop_terms: List[str]) -> bool:
    nl = name.lower()
    ntok = set(tokenize(name))
    for term in drop_terms:
        t = term.strip().lower()
        if not t:
            continue
        if t in nl:                       # phrase is a substring of the name
            return True
        ttok = set(tokenize(term))
        if not ttok:
            continue
        if ttok <= ntok:                  # all dropped tokens present in the name
            return True
        # A distinctive shared token (product code like "opq32r", or a specific
        # word >=5 chars) is enough — handles drops phrased as "OPQ32r personality test".
        for s in (ttok & ntok):
            if any(ch.isdigit() for ch in s) or len(s) >= 5:
                return True
    return False


def resolve(
    index: CatalogIndex,
    ids: List[str],
    drop_terms: List[str] | None = None,
    limit: int = 10,
) -> List[Recommendation]:
    drop_terms = drop_terms or []
    out: List[Recommendation] = []
    seen = set()
    for rid in ids:
        rec = index.by_id.get(str(rid))
        if not rec or rec["id"] in seen:
            continue
        if _matches_drop(rec["name"], drop_terms):
            continue
        seen.add(rec["id"])
        out.append(
            Recommendation(name=rec["name"], url=rec["url"], test_type=rec["test_type"])
        )
        if len(out) >= limit:
            break
    return out


_NAME_STOP = {"new", "level", "the", "and", "of", "report", "test", "shl", "a", "for"}


def _sig_tokens(name: str) -> set:
    return {t for t in tokenize(name) if t not in _NAME_STOP and len(t) > 1}


def _near_duplicate(name: str, chosen_token_sets: List[set]) -> bool:
    nt = _sig_tokens(name)
    if not nt:
        return False
    for ct in chosen_token_sets:
        if not ct:
            continue
        inter = len(nt & ct)
        if inter and inter / len(nt | ct) >= 0.5:
            return True
    return False


def shape_battery(
    recs: List[Recommendation],
    max_knowledge: int,
    max_total: int = 8,
) -> List[Recommendation]:
    """Keep the battery balanced: cap pure-knowledge tests at `max_knowledge` and at
    most 2 sharing a skill token (so one Java role doesn't yield seven Java tests).
    Cognitive (A), personality (P), simulation (S) and SJT (B) items pass through."""
    out: List[Recommendation] = []
    k_count = 0
    fam: dict = {}
    for r in recs:
        types = set(r.test_type.split(","))
        pure_knowledge = "K" in types and not (types & {"A", "P", "S", "B"})
        if pure_knowledge:
            if k_count >= max_knowledge:
                continue
            toks = _sig_tokens(r.name)
            if any(fam.get(t, 0) >= 2 for t in toks):
                continue
            for t in toks:
                fam[t] = fam.get(t, 0) + 1
            k_count += 1
        out.append(r)
        if len(out) >= max_total:
            break
    return out


def diversify(
    index: CatalogIndex,
    pool: List[dict],
    drop_terms: List[str] | None,
    target: int,
    seed: List[Recommendation] | None = None,
    limit: int = 10,
) -> List[Recommendation]:
    """Build a balanced list from the pool, skipping dropped items and
    near-duplicates (e.g. multiple variants of the same Java test)."""
    drop_terms = drop_terms or []
    out: List[Recommendation] = list(seed or [])
    have = {r.url for r in out}
    tok_sets = [_sig_tokens(r.name) for r in out]
    for rec in pool:
        if len(out) >= min(target, limit):
            break
        if rec["url"] in have or _matches_drop(rec["name"], drop_terms):
            continue
        if _near_duplicate(rec["name"], tok_sets):
            continue
        have.add(rec["url"])
        tok_sets.append(_sig_tokens(rec["name"]))
        out.append(
            Recommendation(name=rec["name"], url=rec["url"], test_type=rec["test_type"])
        )
    return out[:limit]
