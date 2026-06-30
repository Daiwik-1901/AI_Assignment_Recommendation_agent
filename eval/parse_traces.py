"""Parse the public conversation traces (eval/traces/C*.md).

Each trace yields: ordered user turns, a free-text fact set, and the gold
shortlist (the table in the final agent turn that contains one).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

TRACES_DIR = Path(__file__).resolve().parent / "traces"

_URL_RE = re.compile(r"https?://[^\s>|)\]]+")


@dataclass
class GoldItem:
    name: str
    url: str


@dataclass
class Trace:
    id: str
    user_turns: List[str] = field(default_factory=list)
    gold: List[GoldItem] = field(default_factory=list)

    @property
    def facts_text(self) -> str:
        return "\n".join(self.user_turns)


def _norm_url(u: str) -> str:
    return u.strip().rstrip("/").lower()


def _extract_user_turns(text: str) -> List[str]:
    turns: List[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "**User**":
            i += 1
            buf = []
            while i < len(lines):
                ln = lines[i]
                s = ln.strip()
                if s == "**Agent**" or s.startswith("### ") or s.startswith("## "):
                    break
                if s.startswith(">"):
                    buf.append(s.lstrip(">").strip())
                i += 1
            content = "\n".join(b for b in buf).strip()
            if content:
                turns.append(content)
        else:
            i += 1
    return turns


def _extract_tables(text: str) -> List[List[str]]:
    """Return each markdown table as a list of its data-row strings."""
    tables: List[List[str]] = []
    rows: List[str] = []
    in_table = False
    for ln in text.splitlines():
        s = ln.strip()
        is_row = s.startswith("|") and s.endswith("|")
        if is_row:
            in_table = True
            rows.append(s)
        elif in_table:
            tables.append(rows)
            rows = []
            in_table = False
    if rows:
        tables.append(rows)
    return tables


def _gold_from_table(rows: List[str]) -> List[GoldItem]:
    items: List[GoldItem] = []
    for r in rows:
        cells = [c.strip() for c in r.strip().strip("|").split("|")]
        # skip header / separator rows
        joined = " ".join(cells).lower()
        if "---" in r or ("name" in joined and "url" in joined):
            continue
        m = _URL_RE.search(r)
        if not m:
            continue
        url = m.group(0)
        # name = the cell that is not the index and not the url; heuristically col 1
        name = ""
        for c in cells:
            if c and not c.isdigit() and "http" not in c:
                name = c
                break
        items.append(GoldItem(name=name, url=url))
    # de-dup by normalized url
    seen = set()
    out = []
    for it in items:
        k = _norm_url(it.url)
        if k not in seen:
            seen.add(k)
            out.append(it)
    return out


def parse_trace(path: Path) -> Trace:
    text = path.read_text(encoding="utf-8")
    user_turns = _extract_user_turns(text)
    tables = _extract_tables(text)
    gold: List[GoldItem] = []
    for rows in reversed(tables):  # last table with usable URLs = gold shortlist
        g = _gold_from_table(rows)
        if g:
            gold = g
            break
    return Trace(id=path.stem, user_turns=user_turns, gold=gold)


def load_traces() -> List[Trace]:
    paths = sorted(TRACES_DIR.glob("*.md"), key=lambda p: (len(p.stem), p.stem))
    return [parse_trace(p) for p in paths]


if __name__ == "__main__":
    for t in load_traces():
        print(f"{t.id}: {len(t.user_turns)} user turns, {len(t.gold)} gold items")
        for g in t.gold:
            print(f"    - {g.name}  ::  {g.url}")
