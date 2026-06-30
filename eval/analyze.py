"""Per-trace failure attribution: retrieval vs routing vs picker.

For each trace it builds the full conversation, runs the REAL router to get the
extracted facts, retrieves the actual pool from those facts, then runs the picker
— and reports which gold items are missed at the pool stage (retrieval) vs the
pick stage (picker/prompt).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import prompts
from app.catalog import get_index
from app.retrieval import retrieve
from app.router import _run_router, _run_picker
from app.grounding import _matches_drop
from eval.parse_traces import load_traces, _norm_url

THROTTLE = float(os.getenv("EVAL_INTER_TURN_S", "4"))
idx = get_index()


def build_history(user_turns):
    h = []
    for ut in user_turns:
        h.append({"role": "user", "content": ut})
        h.append({"role": "assistant", "content": "(prior assistant turn)"})
    return h


for t in load_traces():
    gold = {_norm_url(g.url): g.name for g in t.gold}
    history = build_history(t.user_turns)
    try:
        rr = _run_router(history)
    except Exception as e:
        print(f"{t.id}: ROUTER ERROR {e}")
        continue
    facts = rr.facts
    for a in rr.edits.add:
        if a and a not in facts.must_have:
            facts.must_have.append(a)
    pool = retrieve(idx, facts, pool_size=20)
    drop_terms = list(rr.edits.drop) + list(facts.exclude)
    pool = [r for r in pool if not _matches_drop(r["name"], drop_terms)]
    pool_urls = {_norm_url(r["url"]) for r in pool}

    time.sleep(THROTTLE)
    try:
        pick = _run_picker(history, rr, pool, prompts.PICKER_SYSTEM)
        picked = [idx.by_id[i]["url"] for i in pick.ranked_ids if i in idx.by_id]
    except Exception as e:
        picked = []
        print(f"{t.id}: PICKER ERROR {e}")
    pick_urls = {_norm_url(u) for u in picked}

    in_pool = sum(1 for u in gold if u in pool_urls)
    in_pick = sum(1 for u in gold if u in pick_urls)
    print(f"\n=== {t.id} | intent={rr.intent} | must_have={facts.must_have} | "
          f"role={facts.role!r} sen={facts.seniority!r} | n_pick={len(pick_urls)} ===")
    print(f"    pool {in_pool}/{len(gold)}   pick {in_pick}/{len(gold)}")
    for u, name in gold.items():
        stage = "OK" if u in pick_urls else ("in-pool-NOTPICKED" if u in pool_urls else "NOT-RETRIEVED")
        if stage != "OK":
            print(f"      [{stage}] {name}")
    time.sleep(THROTTLE)
