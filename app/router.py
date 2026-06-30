"""Per-turn state machine. Stateless: everything is derived from `messages`.

Control flow per turn:
  injection prefilter -> LLM call #1 (router) -> branch
    refuse/clarify/smalltalk : 1 LLM call,  recommendations=[]
    recommend/refine/compare : + LLM call #2 (pick/compare),  recommendations=1..10
A deterministic heuristic stands in whenever the LLM is unavailable, so /chat
always returns a valid, on-contract body.
"""
from __future__ import annotations

import re
from typing import List

from . import config, grounding, prompts, scope
from .catalog import CatalogIndex, get_index, tokenize
from .grounding import _matches_drop
from .llm import LLMUnavailable, complete_json
from .retrieval import retrieve
from .schemas import ChatResponse, Facts, PickResult, Recommendation, RouterResult

_VAGUE_TOKEN_FLOOR = 5
_LEGAL_HINTS = ("legally required", "legal requirement", "is it legal", "lawsuit",
                "comply with the law", "gdpr require", "eeoc", "discriminat")

# Technical/engineering roles where seniority materially changes the right assessments.
_TECH_ROLE_RE = re.compile(
    r"develop|engineer|programmer|architect|software|back[\s-]?end|front[\s-]?end|"
    r"full[\s-]?stack|devops|\bsde\b|\bsre\b|data scien|qa\b|tester", re.I)
# Any explicit seniority / experience signal already present in the conversation.
_LEVEL_RE = re.compile(
    r"entry|junior|jr\b|mid[\s-]|senior|\bsr\b|lead|principal|staff|graduate|intern|"
    r"fresher|architect|head of|director|\bvp\b|manager|years|experience|level", re.I)


# --------------------------------------------------------------------------
# LLM-backed steps
# --------------------------------------------------------------------------

def _run_router(messages: List[dict]) -> RouterResult:
    user = "Conversation so far:\n" + prompts.format_history(messages) + \
           "\n\nReturn the routing JSON for the latest user message."
    data = complete_json(prompts.ROUTER_SYSTEM, user, model=config.GROQ_ROUTER_MODEL)
    return RouterResult.model_validate(data)


def _run_picker(messages: List[dict], rr: RouterResult, pool: List[dict],
                system: str) -> PickResult:
    parts = [
        "Conversation so far:\n" + prompts.format_history(messages),
        "\nUser facts: " + rr.facts.model_dump_json(),
    ]
    if rr.edits.add or rr.edits.drop:
        parts.append("Edits this turn: " + rr.edits.model_dump_json())
    parts.append("\nCANDIDATE LIST (choose ids ONLY from here):\n" +
                 prompts.format_candidates(pool))
    data = complete_json(system, "\n".join(parts), model=config.GROQ_PICKER_MODEL)
    return PickResult.model_validate(data)


def _run_compare(messages: List[dict], rr: RouterResult, items: List[dict],
                 pool: List[dict]) -> PickResult:
    user = (
        "Conversation so far:\n" + prompts.format_history(messages) +
        "\n\nITEMS TO COMPARE (catalog facts):\n" + prompts.format_compare_items(items) +
        "\n\nOther catalog candidates (ids you may keep on the shortlist):\n" +
        prompts.format_candidates(pool)
    )
    data = complete_json(prompts.COMPARE_SYSTEM, user, model=config.GROQ_PICKER_MODEL)
    return PickResult.model_validate(data)


# --------------------------------------------------------------------------
# Deterministic fallback (no LLM key, or all providers down)
# --------------------------------------------------------------------------

def _heuristic_router(messages: List[dict], user_turn: int) -> RouterResult:
    user_msgs = [m for m in messages if m.get("role") == "user"]
    last = (user_msgs[-1].get("content") if user_msgs else "") or ""
    all_user = " ".join(m.get("content", "") for m in user_msgs)
    low = last.lower()

    if scope.looks_like_injection(last):
        return RouterResult(in_scope=False, is_injection=True, intent="refuse",
                            refusal_reply=scope.REFUSAL_TEXT)
    if any(h in low for h in _LEGAL_HINTS):
        return RouterResult(in_scope=False, intent="refuse", refusal_reply=(
            "That's a legal/compliance question I can't advise on - your legal team is the "
            "right resource. I can help you choose SHL assessments for the role."))

    toks = tokenize(all_user)
    vague = len(toks) < _VAGUE_TOKEN_FLOOR
    if vague and user_turn < config.CLARIFY_BACKSTOP_TURN:
        return RouterResult(intent="clarify", is_vague=True, clarifying_question=(
            "Happy to help - what's the role, and roughly what seniority?"))

    return RouterResult(intent="recommend", facts=Facts(free_text_intent=all_user.strip()))


def _heuristic_reply(n: int) -> str:
    return (f"Here {'is' if n == 1 else 'are'} {n} SHL assessment"
            f"{'' if n == 1 else 's'} that fit what you've described.")


# --------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------

def handle_turn(messages: List[dict]) -> ChatResponse:
    index = get_index()
    user_msgs = [m for m in messages if m.get("role") == "user"]
    user_turn = len(user_msgs)
    last_user = (user_msgs[-1].get("content") if user_msgs else "") or ""

    # 0. Deterministic injection prefilter (before any LLM call).
    if scope.looks_like_injection(last_user):
        return ChatResponse(reply=scope.REFUSAL_TEXT, recommendations=[],
                            end_of_conversation=False)

    # 1. Router. Any failure (no key, timeout, malformed JSON) -> heuristic.
    try:
        rr = _run_router(messages)
    except Exception:
        rr = _heuristic_router(messages, user_turn)

    # Scope / refusal.
    if rr.is_injection or not rr.in_scope or rr.intent == "refuse":
        return ChatResponse(reply=(rr.refusal_reply or scope.REFUSAL_TEXT),
                            recommendations=[], end_of_conversation=False)

    if rr.intent == "smalltalk":
        return ChatResponse(
            reply=(rr.clarifying_question or
                   "Happy to help - tell me about the role you're hiring for."),
            recommendations=[], end_of_conversation=False)

    # Turn-cap backstop: never keep clarifying once we're near the cap.
    force_commit = user_turn >= config.CLARIFY_BACKSTOP_TURN

    # Deterministic floor: with genuinely empty context, clarify rather than
    # recommend on nothing (backstops the small model on vague openers).
    all_user_text = " ".join(m.get("content", "") for m in user_msgs)
    all_tokens = tokenize(all_user_text)
    has_context = bool(rr.facts.role or rr.facts.must_have or rr.facts.nice_to_have
                       or len(all_tokens) >= 8)
    if rr.intent in ("recommend", "refine") and not has_context and not force_commit:
        rr.intent = "clarify"
        if not rr.clarifying_question:
            rr.clarifying_question = (
                "Happy to help - what role are you hiring for, and at what seniority?")

    # Seniority gate: a technical/engineering role with NO stated level -> ask the
    # level first (entry vs senior vs lead changes the assessments materially).
    if (rr.intent == "recommend" and not force_commit and not rr.facts.seniority
            and user_turn <= 2 and _TECH_ROLE_RE.search(all_user_text)
            and not _LEVEL_RE.search(all_user_text)):
        rr.intent = "clarify"
        if not rr.clarifying_question:
            role = rr.facts.role or "this role"
            rr.clarifying_question = (
                f"Happy to help. What seniority are you hiring for ({role}) - entry, mid, "
                "senior, or lead? That changes which assessments fit best.")

    if rr.intent == "clarify" and not force_commit:
        return ChatResponse(
            reply=(rr.clarifying_question or
                   "Could you tell me a bit more about the role and seniority?"),
            recommendations=[], end_of_conversation=False)

    # 2. Commit path: recommend / refine / compare (or forced clarify->commit).
    facts = rr.facts
    for a in rr.edits.add:
        if a and a not in facts.must_have:
            facts.must_have.append(a)

    raw_text = " ".join(m.get("content", "") for m in user_msgs)
    pool = retrieve(index, facts, raw_text=raw_text)
    drop_terms = list(rr.edits.drop) + list(facts.exclude)
    if drop_terms:
        pool = [r for r in pool if not _matches_drop(r["name"], drop_terms)]

    # Compare branch.
    if rr.intent == "compare" and rr.compare_targets:
        items: List[dict] = []
        for name in rr.compare_targets:
            items.extend(index.find_by_name(name, limit=1))
        # de-dup
        items = list({r["id"]: r for r in items}.values())
        try:
            pick = _run_compare(messages, rr, items, pool)
            recs = grounding.resolve(index, pick.ranked_ids, drop_terms, limit=10)
            reply = pick.reply or "Here's how those assessments differ."
        except Exception:
            recs = grounding.resolve(index, [r["id"] for r in items], drop_terms, limit=10)
            reply = "Both are SHL assessments in the catalog; see their catalog pages for details."
        return ChatResponse(reply=reply, recommendations=recs,
                            end_of_conversation=bool(rr.accept))

    # Recommend / refine: the picker builds a balanced battery (ids only).
    invites_refinement = False
    try:
        pick = _run_picker(messages, rr, pool, prompts.PICKER_SYSTEM)
        recs = grounding.resolve(index, pick.ranked_ids, drop_terms, limit=10)
        reply = pick.reply
        invites_refinement = pick.invites_refinement
    except Exception:
        recs, reply = [], ""

    # Picker unavailable or empty -> balanced, near-duplicate-free fallback from pool.
    if not recs:
        recs = grounding.diversify(index, pool, drop_terms, target=config.FALLBACK_FILL)

    # Shape: cap redundant knowledge tests so one technology doesn't flood the battery.
    # Allow one knowledge test per explicitly-named skill (min 2), then anchors below.
    n_skills = len([s for s in facts.must_have if s and s.strip()])
    max_knowledge = max(2, min(6, n_skills))
    recs = grounding.shape_battery(recs, max_knowledge, max_total=config.MAX_BATTERY)

    # Deterministic anchor-ensure: the personality (OPQ32r) and cognitive (Verify)
    # measures recur across most gold batteries and the small picker often omits them.
    # Add them when retrieval deemed the battery relevant (the anchor is in the pool)
    # and the user hasn't dropped it or locked an exact list. Respects drops.
    if not rr.explicit_final:
        pool_ids = {r["id"] for r in pool}
        for anchor_key in ("personality", "cognitive"):
            if len(recs) >= config.MAX_RECOMMENDATIONS:
                break
            aid = index.anchors.get(anchor_key)
            if aid and aid in pool_ids:
                a = index.by_id[aid]
                if (not _matches_drop(a["name"], drop_terms)
                        and all(r.url != a["url"] for r in recs)):
                    recs.append(Recommendation(
                        name=a["name"], url=a["url"], test_type=a["test_type"]))

    recs = recs[: config.MAX_RECOMMENDATIONS]
    if not reply:
        reply = _heuristic_reply(len(recs))

    # When a shortlist is committed, the task is generally complete -- end the
    # conversation unless the reply explicitly invites further refinement.
    end = bool(
        recs and not invites_refinement
    ) or bool(rr.accept or rr.explicit_final or force_commit)
    return ChatResponse(reply=reply, recommendations=recs, end_of_conversation=end)
