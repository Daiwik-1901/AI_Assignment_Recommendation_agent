"""Runtime configuration (env-driven, with safe defaults)."""
from __future__ import annotations

import os
from pathlib import Path


def _load_dotenv() -> None:
    """Minimal .env loader (no dependency): KEY=VALUE lines at the repo root."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv()

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CATALOG_PATH = DATA_DIR / "catalog.json"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"

# --- Embeddings (local, ONNX via fastembed; no torch) ---
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
FASTEMBED_CACHE = os.getenv("FASTEMBED_CACHE_PATH", "").strip() or None

# --- LLM providers (free tiers) ---
# Collect every GROQ_API_KEY / GROQ_API_KEY2 / ... so we can rotate across them
# to multiply the free-tier per-minute / per-day token budget.
def _groq_keys() -> list[str]:
    keys = []
    for name in ["GROQ_API_KEY"] + [f"GROQ_API_KEY{i}" for i in range(2, 9)]:
        v = os.getenv(name, "").strip()
        if v and v not in keys:
            keys.append(v)
    return keys


GROQ_API_KEYS = _groq_keys()
GROQ_API_KEY = GROQ_API_KEYS[0] if GROQ_API_KEYS else ""
# 8b-instant for everything by default: ample free daily token budget (the 70b
# free tier is ~5x smaller and exhausts under load). Both router (classification)
# and picker (battery selection) run on it, backed by deterministic anchor-ensures.
# Set GROQ_PICKER_MODEL=llama-3.3-70b-versatile for a quality bump if you have budget.
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GROQ_ROUTER_MODEL = os.getenv("GROQ_ROUTER_MODEL", GROQ_MODEL)
GROQ_PICKER_MODEL = os.getenv("GROQ_PICKER_MODEL", GROQ_MODEL)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", "")).strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# --- Retrieval / behavior knobs ---
POOL_SIZE = int(os.getenv("POOL_SIZE", "20"))      # candidate pool fed to the picker
MAX_RECOMMENDATIONS = 10                            # hard schema cap (1..10)
PER_LEG_K = int(os.getenv("PER_LEG_K", "30"))      # top-k pulled from each retrieval leg
RRF_K = int(os.getenv("RRF_K", "60"))              # reciprocal-rank-fusion constant
# Size of the diversity-aware battery built from the pool when the picker LLM is
# unavailable or returns nothing usable (balanced fallback, NOT a fill-to-10).
FALLBACK_FILL = int(os.getenv("FALLBACK_FILL", "6"))
MAX_BATTERY = int(os.getenv("MAX_BATTERY", "8"))     # overall cap on a committed battery
MAX_RETRY_WAIT_S = float(os.getenv("MAX_RETRY_WAIT_S", "6"))

# --- Turn / timeout budget ---
MAX_TURNS = 8
CLARIFY_BACKSTOP_TURN = int(os.getenv("CLARIFY_BACKSTOP_TURN", "7"))  # force commit at/after this user turn
REQUEST_TIMEOUT_S = float(os.getenv("REQUEST_TIMEOUT_S", "25"))
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "10"))


def llm_available() -> bool:
    return bool(GROQ_API_KEY or GEMINI_API_KEY)
