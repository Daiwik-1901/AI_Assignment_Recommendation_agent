"""Offline build step.

Reads the pre-scraped SHL catalog (`data/shl_product_catalog.json`, 377 Individual
Test Solutions) and emits two committed artifacts the service loads at boot:

  data/catalog.json    normalized records (id, name, url, test_type letters, search_text, ...)
  data/embeddings.npy  float32 (N, 384) bge-small passage embeddings, L2-normalized,
                       row i aligned to catalog.json[i]

Run once (and whenever the raw catalog changes):  python scripts/build_index.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "shl_product_catalog.json"
CATALOG_OUT = DATA / "catalog.json"
EMB_OUT = DATA / "embeddings.npy"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# SHL test-type taxonomy: full category name (as it appears in `keys`) -> single letter.
KEY_TO_LETTER = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}
# Canonical display order so multi-key test_type strings are stable (e.g. "C,K").
LETTER_ORDER = ["A", "B", "C", "D", "E", "K", "P", "S"]


def test_type_letters(keys: list[str]) -> str:
    letters = {KEY_TO_LETTER[k] for k in keys if k in KEY_TO_LETTER}
    return ",".join(l for l in LETTER_ORDER if l in letters)


def build_search_text(rec: dict) -> str:
    parts = [
        rec.get("name", ""),
        rec.get("description", ""),
        " ".join(rec.get("keys", [])),
        " ".join(rec.get("job_levels", [])),
    ]
    dur = rec.get("duration") or ""
    if dur:
        parts.append(dur)
    return " \n".join(p for p in parts if p).strip()


def load_raw(path: Path) -> list[dict]:
    """The provided file is a JSON array with the outer [ ] stripped (objects
    comma-separated). Wrap it back into a valid array; fall back to plain parse."""
    text = path.read_text(encoding="utf-8").strip()
    try:
        data = json.loads(text, strict=False)
    except json.JSONDecodeError:
        wrapped = "[" + text.rstrip().rstrip(",") + "]"
        data = json.loads(wrapped, strict=False)
    if isinstance(data, dict):
        data = [data]
    return data


def normalize(raw: list[dict]) -> list[dict]:
    out = []
    seen = set()
    for r in raw:
        eid = str(r.get("entity_id", "")).strip()
        name = (r.get("name") or "").strip()
        url = (r.get("link") or "").strip()
        if not eid or not name or not url:
            continue
        if eid in seen:  # de-dup on entity_id (versioned variants can repeat)
            continue
        seen.add(eid)
        keys = r.get("keys") or []
        rec = {
            "id": eid,
            "name": name,
            "url": url,
            "test_type": test_type_letters(keys),
            "keys": keys,
            "description": (r.get("description") or "").strip(),
            "job_levels": r.get("job_levels") or [],
            "languages": r.get("languages") or [],
            "duration": (r.get("duration") or "").strip(),
            "adaptive": r.get("adaptive", "no"),
            "remote": r.get("remote", "yes"),
        }
        rec["search_text"] = build_search_text(rec)
        out.append(rec)
    return out


def main() -> int:
    if not RAW.exists():
        print(f"ERROR: raw catalog not found at {RAW}", file=sys.stderr)
        return 1
    raw = load_raw(RAW)
    catalog = normalize(raw)
    print(f"Normalized {len(catalog)} records (from {len(raw)} raw rows).")

    # Sanity: every record has a usable URL and a test_type.
    missing_tt = [c["id"] for c in catalog if not c["test_type"]]
    if missing_tt:
        print(f"WARN: {len(missing_tt)} records have empty test_type (ids: {missing_tt[:5]}...)")

    CATALOG_OUT.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {CATALOG_OUT}")

    # Embed search_text with bge-small passage embeddings (local, ONNX via fastembed).
    from fastembed import TextEmbedding

    model = TextEmbedding(EMBED_MODEL)
    texts = [c["search_text"] for c in catalog]
    vecs = list(model.passage_embed(texts))
    mat = np.asarray(vecs, dtype=np.float32)
    # bge-small output is already L2-normalized, but enforce it so cosine == dot.
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    np.save(EMB_OUT, mat)
    print(f"Wrote {EMB_OUT}  shape={mat.shape} dtype={mat.dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
