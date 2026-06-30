"""Pydantic models — the public API contract and the internal LLM I/O shapes.

The public ChatResponse is ALWAYS assembled in code from validated internal
objects + catalog lookups; raw model output is never returned to the caller.
"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class _NoneTolerant(BaseModel):
    """Base for LLM-produced models: drop null-valued keys so field defaults
    apply (models routinely emit `"seniority": null` etc.)."""

    model_config = {"extra": "ignore"}

    @model_validator(mode="before")
    @classmethod
    def _drop_nones(cls, data):
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if v is not None}
        return data

# ---------------------------------------------------------------------------
# Public API (matches the assignment spec exactly)
# ---------------------------------------------------------------------------


class Message(BaseModel):
    role: str
    content: str = ""

    model_config = {"extra": "ignore"}


class ChatRequest(BaseModel):
    messages: List[Message] = Field(default_factory=list)

    model_config = {"extra": "ignore"}


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False


# ---------------------------------------------------------------------------
# Internal — structured outputs we force the LLM to produce (then validate)
# ---------------------------------------------------------------------------

Intent = Literal["clarify", "recommend", "refine", "compare", "refuse", "smalltalk"]


class Facts(_NoneTolerant):
    role: str = ""
    seniority: str = ""
    language: str = ""
    must_have: List[str] = Field(default_factory=list)   # concrete skills/needs to cover
    nice_to_have: List[str] = Field(default_factory=list)
    exclude: List[str] = Field(default_factory=list)
    free_text_intent: str = ""                           # one clean sentence describing the need


class Edits(_NoneTolerant):
    add: List[str] = Field(default_factory=list)
    drop: List[str] = Field(default_factory=list)


class RouterResult(_NoneTolerant):
    in_scope: bool = True
    is_injection: bool = False
    intent: Intent = "clarify"
    is_vague: bool = False
    facts: Facts = Field(default_factory=Facts)
    edits: Edits = Field(default_factory=Edits)
    compare_targets: List[str] = Field(default_factory=list)
    clarifying_question: str = ""
    refusal_reply: str = ""
    accept: bool = False           # user confirmed/accepted the shortlist
    explicit_final: bool = False   # user dictated an exact final list -> commit verbatim, no padding


class PickResult(_NoneTolerant):
    ranked_ids: List[str] = Field(default_factory=list)
    reply: str = ""
    invites_refinement: bool = False  # True only if the reply asks the user to confirm/adjust

    @field_validator("ranked_ids", mode="before")
    @classmethod
    def _coerce_ids(cls, v):
        # Models often emit ids as JSON numbers; coerce to the catalog's string ids.
        if isinstance(v, list):
            return [str(x) for x in v if x is not None]
        return v
