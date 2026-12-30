"""Multi-provider vision-language helpers:
  - Claude Code CLI (`claude -p`)
  - OpenAI GPT via Codex CLI (`codex exec -i ... --output-schema ...`)
  - Google Gemini 4 Neon via Antigravity CLI (`agy -p`) or direct Gemini REST API (x-goog-api-key header)
  - Local Ollama (`gemma4`, `qwen3.8`, etc.)

Safety guarantees:
  - Mandatory schema validation across EVERY provider (malformed or error envelopes are always rejected).
  - Strict (provider, model) atomic pairing (never passes a Claude/Gemini model to Codex or vice versa).
  - Strict `off` enforcement (never silently calls cloud AI when a role is set to `off`).
  - Real visual image-perception test in `test_provider()`.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
import threading
from zoneinfo import ZoneInfo

import cv2
import httpx
import numpy as np

from .config import CACHE_DIR, DATA_DIR, load_settings

PROVIDERS = ("claude", "codex", "gemini", "gemma")
FRONTIER_PROVIDERS = ("claude", "codex", "gemini")
LIMITS_FILE = DATA_DIR / "provider_limits.json"
_limits_lock = threading.Lock()
_limits: dict[str, dict] = {}
_recovered_notice: dict[str, float] = {}

_state = {
    "claude": {"ok": None, "error": None, "checked": 0.0},
    "codex": {"ok": None, "error": None, "checked": 0.0},
    "gemini": {"ok": None, "error": None, "checked": 0.0},
}
_claude_state = _state["claude"]


def _load_limits():
    if not LIMITS_FILE.exists():
        return
    try:
        raw = json.loads(LIMITS_FILE.read_text())
        if isinstance(raw, dict):
            now = time.time()
            for p, info in raw.items():
                if p in FRONTIER_PROVIDERS and isinstance(info, dict) and float(info.get("reset_at", 0)) > now:
                    _limits[p] = info
    except Exception:
        pass


def _save_limits():
    try:
        LIMITS_FILE.write_text(json.dumps(_limits, indent=2))
    except Exception:
        pass


_load_limits()


# ------------------------------------------------------------------ binary discovery

def claude_bin() -> str | None:
    p = shutil.which("claude")
    if p:
        return p
    for c in (Path.home() / ".local/bin/claude", Path("/opt/homebrew/bin/claude"), Path("/usr/local/bin/claude")):
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def codex_bin() -> str | None:
    p = shutil.which("codex")
    if p:
        return p
    for c in (
        Path("/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"),
        Path("/Applications/Codex.app/Contents/Resources/codex"),
        Path.home() / ".local/bin/codex",
        Path("/opt/homebrew/bin/codex"),
        Path("/usr/local/bin/codex"),
    ):
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def agy_bin() -> str | None:
    p = shutil.which("agy")
    if p:
        return p
    for c in (
        Path("/Applications/Gemini.app/Contents/Helpers/agy"),
        Path("/Applications/Antigravity.app/Contents/Resources/app/bin/agy"),
        Path.home() / ".local/bin/agy",
        Path("/opt/homebrew/bin/agy"),
        Path("/usr/local/bin/agy"),
    ):
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def gemini_api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or None


def provider_installed(provider: str) -> bool:
    if provider == "claude":
        return bool(claude_bin())
    if provider == "codex":
        return bool(codex_bin())
    if provider == "gemini":
        return bool(agy_bin() or gemini_api_key())
    if provider == "gemma":
        return True
    return False


# ------------------------------------------------------------------ model catalogs & strict pairing

def _codex_models() -> list[str]:
    cache = Path.home() / ".codex" / "models_cache.json"
    if cache.exists():
        try:
            d = json.loads(cache.read_text())
            ms = d.get("models", d if isinstance(d, list) else [])
            slugs = [m.get("slug") or m.get("id") for m in ms if isinstance(m, dict) and (m.get("slug") or m.get("id"))]
            slugs = [s for s in slugs if s and not s.startswith("codex-auto")]
            if slugs:
                return slugs
        except Exception:
            pass
    return []


def _ollama_models() -> tuple[bool, list[str], str | None]:
    s = load_settings()
    try:
        r = httpx.get(s.get("ollama_url", "http://localhost:11434") + "/api/tags", timeout=2, trust_env=False)
        names = [m["name"] for m in r.json().get("models", [])]
        return True, names, None
    except Exception as ex:
        return False, [], str(ex)


def provider_models() -> dict[str, list[str]]:
    s = load_settings()
    _, ollama_ms, _ = _ollama_models()
    gemma_def = s.get("gemma_model", "gemma4:latest")
    if gemma_def not in ollama_ms:
        ollama_ms = [gemma_def] + ollama_ms
    claude_ms = ["sonnet", "opus", "haiku"]
    if s.get("claude_model") and s["claude_model"] not in claude_ms:
        claude_ms = [s["claude_model"]] + claude_ms
    codex_ms = _codex_models()
    if s.get("codex_model") and s["codex_model"] not in codex_ms:
        codex_ms = [s["codex_model"]] + codex_ms
    gemini_ms = ["gemini-4-neon-high", "gemini-4-neon-xhigh", "gemini-4-neon-medium", "gemini-4-neon-low", "gemini-3.1-pro", "gemini-3-flash"]
    if s.get("gemini_model") and s["gemini_model"] not in gemini_ms:
        gemini_ms = [s["gemini_model"]] + gemini_ms
    return {
        "claude": claude_ms,
        "codex": codex_ms,
        "gemini": gemini_ms,
        "gemma": ollama_ms,
    }


def default_model(provider: str) -> str:
    s = load_settings()
    if provider == "codex":
        if s.get("codex_model"):
            return s["codex_model"]
        ms = _codex_models()
        return ms[0] if ms else ""
    return {
        "claude": s.get("claude_model") or "sonnet",
        "gemini": s.get("gemini_model") or "gemini-4-neon-high",
        "gemma": s.get("gemma_model") or "gemma4:latest",
    }.get(provider, "")


def valid_model_for_provider(provider: str, model: str | None) -> bool:
    """Validate that `model` actually belongs to `provider` (prevents cross-provider leaks like
    passing Claude's `opus` or Gemini's `gemini-4-neon-high` to Codex!)."""
    m = (model or "").strip().lower()
    if not m:
        return True
    if provider == "claude":
        return not (m.startswith(("gpt-", "o1", "o3", "o4", "gemini-", "codex-")) or ":" in m)
    if provider == "codex":
        return not (m in ("sonnet", "opus", "haiku") or m.startswith(("claude-", "gemini-")) or ":" in m)
    if provider == "gemini":
        return not (m in ("sonnet", "opus", "haiku") or m.startswith(("claude-", "gpt-", "o1", "o3", "o4", "codex-")) or ":" in m)
    if provider == "gemma":
        return not (m in ("sonnet", "opus", "haiku") or m.startswith(("claude-", "gpt-", "gemini-")))
    return False


def sanitize_model(provider: str, model: str | None) -> str:
    """Return `model` only if it is valid for `provider`, otherwise return '' (provider default)."""
    m = (model or "").strip()
    if not m or provider not in PROVIDERS:
        return ""
    return m if valid_model_for_provider(provider, m) else ""


def resolve_role(role: str, provider_override: str | None = None, model_override: str | None = None,
                 fallback_provider: str | None = None, fallback_model: str | None = None) -> tuple[str, str]:
    """Resolve (provider, exact_model) atomically as one validated pair for ('architect', 'reviewer', 'judge').
    - Never pairs a stale model from another provider.
    - When reviewer == 'same', inherits (fallback_provider, fallback_model) cleanly.
    - Never overrides 'off' into 'auto'."""
    s = load_settings()
    if role == "architect":
        saved_p = s.get("architect_provider") or s.get("ai_engine") or "auto"
        prov = provider_override if provider_override is not None else saved_p
        # Only inherit saved architect_model when provider matches saved_p (and model_override wasn't passed!)
        if model_override is not None:
            raw_mod = model_override
        elif prov == saved_p:
            raw_mod = s.get("architect_model") or ""
        else:
            raw_mod = ""
        return prov, sanitize_model(prov, raw_mod)

    if role == "reviewer":
        saved_p = s.get("reviewer_provider") or "same"
        prov = provider_override if provider_override is not None else saved_p
        if prov == "same":
            target_p = fallback_provider if fallback_provider is not None else (s.get("architect_provider") or s.get("ai_engine") or "auto")
            target_m = fallback_model if fallback_model is not None else (s.get("architect_model") or "")
            return target_p, sanitize_model(target_p, target_m)
        if prov == "off":
            return "off", ""
        if model_override is not None:
            raw_mod = model_override
        elif prov == saved_p:
            raw_mod = s.get("reviewer_model") or ""
        else:
            raw_mod = ""
        return prov, sanitize_model(prov, raw_mod)

    # judge
    saved_p = s.get("judge_provider") or s.get("ai_engine") or "auto"
    prov = provider_override if provider_override is not None else saved_p
    if prov == "off":
        return "off", ""
    if model_override is not None:
        raw_mod = model_override
    elif prov == saved_p:
        raw_mod = s.get("judge_model") or ""
    else:
        raw_mod = ""
    return prov, sanitize_model(prov, raw_mod)


# ------------------------------------------------------------------ image & strict schema validation

def _save(img: np.ndarray, max_side=1024) -> Path:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    data = buf.tobytes()
    f = CACHE_DIR / "ai" / f"{hashlib.sha1(data).hexdigest()[:16]}.jpg"
    f.write_bytes(data)
    return f


def _parse_json_candidate(chunk: str):
    """Parse a JSON object chunk with strict=False and trailing-comma tolerance."""
    if not chunk:
        return None
    for s in (chunk, re.sub(r",\s*([}\]])", r"\1", chunk)):
        try:
            obj = json.loads(s, strict=False)
            if isinstance(obj, str) and obj.lstrip().startswith("{"):
                obj = json.loads(obj, strict=False)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _score_candidate(obj: dict, schema: dict | None) -> int:
    """Rank parsed JSON dicts so we select the actual recipe over any CLI metadata/log wrapper."""
    st = str(obj.get("status") or "").upper()
    if st in ("ERROR", "FAILED", "CANCELED", "CANCELLED", "INTERRUPTED") or obj.get("is_error") is True:
        return -100
    if not schema:
        return len(obj)
    req = schema.get("required") or []
    if not req:
        return len(obj)
    hits = sum(1 for k in req if k in obj)
    if hits == len(req):
        return 1000 + len(obj)
    return hits * 10


def extract_json(text: str, schema: dict | None = None):
    """Robustly extract a JSON object from model/CLI output even when surrounded by prose,
    markdown fences, multiple JSON blocks, NDJSON logs, or raw newlines inside strings."""
    if not text or not isinstance(text, str):
        return None
    raw = text.strip()
    if not raw:
        return None

    # 1) Fast path: entire string is valid JSON (or double-encoded JSON string)
    direct = _parse_json_candidate(raw)
    if direct is not None and (not schema or _score_candidate(direct, schema) >= 1000):
        return direct

    candidates: list[dict] = []
    if direct is not None:
        candidates.append(direct)

    # 2) Inspect fenced ```json ... ``` or ``` ... ``` blocks (prefer later blocks)
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE):
        obj = _parse_json_candidate(m.group(1).strip())
        if obj is not None:
            candidates.append(obj)

    # 3) Balanced-brace scan via JSONDecoder(strict=False).raw_decode across every `{`
    dec = json.JSONDecoder(strict=False)
    cleaned = re.sub(r"```(?:json)?", "", raw, flags=re.IGNORECASE)
    pos = 0
    n = len(cleaned)
    while pos < n:
        idx = cleaned.find("{", pos)
        if idx < 0:
            break
        parsed = None
        end = idx + 1
        try:
            obj, end = dec.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            # Try matching balanced braces with trailing-comma repair
            depth = 0
            in_str = False
            esc = False
            for j in range(idx, n):
                ch = cleaned[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            parsed = _parse_json_candidate(cleaned[idx:j + 1])
                            end = j + 1
                            break
        if parsed is not None:
            candidates.append(parsed)
            pos = max(end, idx + 1)
        else:
            pos = idx + 1

    if not candidates:
        return None

    # Prefer the highest-scoring candidate; break ties in favor of the LAST object in output
    best = candidates[-1]
    best_sc = _score_candidate(best, schema)
    for c in candidates:
        sc = _score_candidate(c, schema)
        if sc >= best_sc:
            best = c
            best_sc = sc
    return best


def validate_response(res: dict | None, schema: dict | None) -> tuple[bool, str]:
    """Mandatory structural validation across ALL providers: rejects error envelopes,
    missing required keys, or wrong top-level field types."""
    if not isinstance(res, dict):
        return False, "response is not a JSON object"
    # Explicitly reject CLI/API error envelopes masquerading as JSON objects
    st = str(res.get("status") or "").upper()
    if st in ("ERROR", "FAILED", "CANCELED", "CANCELLED", "INTERRUPTED") or res.get("is_error") is True:
        return False, f"provider returned error envelope ({res.get('error') or res.get('message') or st})"
    if not schema:
        return True, ""
    req = schema.get("required") or []
    props = schema.get("properties") or {}
    missing = [k for k in req if k not in res]
    if missing:
        return False, f"missing required fields: {', '.join(missing[:6])}"
    for k, spec in props.items():
        if k not in res:
            continue
        v = res[k]
        t = spec.get("type")
        if t == "object" and not isinstance(v, dict):
            return False, f"field '{k}' must be an object"
        elif t == "array" and not isinstance(v, list):
            return False, f"field '{k}' must be an array"
        elif t == "string" and not isinstance(v, str):
            return False, f"field '{k}' must be a string"
        elif t == "boolean" and not isinstance(v, bool):
            return False, f"field '{k}' must be a boolean"
        elif t in ("number", "integer") and (isinstance(v, bool) or not isinstance(v, (int, float))):
            return False, f"field '{k}' must be numeric"
    return True, ""


_OPENAI_UNSUPPORTED = ("minItems", "maxItems", "uniqueItems", "minimum", "maximum", "minLength", "maxLength", "pattern")


def _strict_openai_schema(schema: dict) -> dict:
    """Adapt JSON schema to OpenAI Structured Outputs strict mode (required on every object,
    additionalProperties=false, and strip unsupported keywords like minItems/maxItems)."""
    sc = copy.deepcopy(schema)

    def walk(node):
        if not isinstance(node, dict):
            return
        for bad in _OPENAI_UNSUPPORTED:
            node.pop(bad, None)
        if node.get("type") == "object" or "properties" in node:
            props = node.get("properties") or {}
            node["additionalProperties"] = False
            node["required"] = list(props.keys())
            for v in props.values():
                walk(v)
        if "items" in node:
            walk(node["items"])
        for k in ("anyOf", "oneOf", "allOf"):
            if isinstance(node.get(k), list):
                for sub in node[k]:
                    walk(sub)

    walk(sc)
    return sc


def _write_schema_file(schema: dict, strict: bool = False) -> Path:
    sc = _strict_openai_schema(schema) if strict else schema
    raw = json.dumps(sc, separators=(",", ":")).encode()
    f = CACHE_DIR / "ai" / f"schema_{hashlib.sha1(raw).hexdigest()[:12]}.json"
    if not f.exists():
        f.write_bytes(raw)
    return f


def _sanitize_secrets(msg: str) -> str:
    """Never allow API keys to leak into error strings or UI toasts."""
    key = gemini_api_key()
    if key and key in msg:
        msg = msg.replace(key, "***")
    return re.sub(r"key=[A-Za-z0-9_\-]+", "key=***", msg)


# ------------------------------------------------------------------ session-limit detection, reset parsing & failover

_LIMIT_PATTERNS = (
    r"rate[\s_-]*limit",
    r"session[\s_-]*limit",
    r"usage[\s_-]*limit",
    r"usage[\s_-]*cap",
    r"limit[\s_-]*reached",
    r"hit\s+(?:your|the)\s+(?:\d+[-\s]*hour\s+)?limit",
    r"quota[\s_-]*exceeded",
    r"insufficient[\s_-]*quota",
    r"resource[\s_-]*exhausted",
    r"too\s+many\s+requests",
    r"\b429\b",
    r"\b529\b",
    r"overloaded",
    r"try\s+again\s+(?:in|at)\b",
    r"resets?\s+(?:in|at|\d)",
    r"out\s+of\s+(?:usage|credits|quota)",
    r"credit\s+balance\s+is\s+too\s+low",
    r"capacity\s+exhausted",
)
_LIMIT_RE = re.compile("|".join(_LIMIT_PATTERNS), re.IGNORECASE)

_TZ_ABBR = {
    "UTC": "UTC", "GMT": "UTC", "IST": "Asia/Kolkata",
    "PST": "America/Los_Angeles", "PDT": "America/Los_Angeles", "PT": "America/Los_Angeles",
    "EST": "America/New_York", "EDT": "America/New_York", "ET": "America/New_York",
    "CST": "America/Chicago", "CDT": "America/Chicago",
    "CET": "Europe/Paris", "CEST": "Europe/Paris", "BST": "Europe/London",
    "JST": "Asia/Tokyo", "SGT": "Asia/Singapore",
}
_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def is_rate_limit_error(msg: str) -> bool:
    return bool(msg and _LIMIT_RE.search(msg))


def _resolve_tz(tz_str: str | None):
    if tz_str:
        t = tz_str.strip().strip("()")
        if t.upper() in _TZ_ABBR:
            try:
                return ZoneInfo(_TZ_ABBR[t.upper()])
            except Exception:
                pass
        try:
            return ZoneInfo(t)
        except Exception:
            pass
    return datetime.now().astimezone().tzinfo


def parse_reset_time(msg: str, now: float | None = None) -> tuple[float, bool]:
    """Parse when a provider's session/rate limit resets from its error text.
    Returns (reset_epoch_seconds, explicitly_parsed)."""
    now_ts = time.time() if now is None else float(now)
    text = str(msg or "")

    # 1) Claude CLI epoch pipe format: `Claude AI usage limit reached|1765890000`
    m = re.search(r"\|\s*(\d{10,13})\b", text)
    if m:
        ts = float(m.group(1))
        if ts > 1e12:
            ts /= 1000.0
        if ts > now_ts - 60:
            return max(ts, now_ts + 30) + 30.0, True

    # 2) ISO-8601 timestamp: `2026-12-16T11:30:00Z` or `2026-12-16 11:30:00+05:30`
    m = re.search(r"\b(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)\b", text)
    if m:
        iso = m.group(1).replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.now().astimezone().tzinfo)
            ts = dt.timestamp()
            if ts > now_ts:
                return ts + 30.0, True
        except Exception:
            pass

    # 3) Relative duration: `in 2 hours 15 minutes`, `in 45m`, `retry after 120s`
    rel_block = re.search(
        r"(?:try\s+again\s+in|resets?\s+in|retry\s+after|wait|available\s+in)\s+([0-9a-zA-Z\s,]+?)(?:[.!;\n]|$)",
        text, re.IGNORECASE,
    )
    if rel_block:
        seg = rel_block.group(1)
        total_sec = 0.0
        for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(days?|d|hours?|hrs?|hr|h|minutes?|mins?|min|m|seconds?|secs?|sec|s)\b", seg, re.IGNORECASE):
            v = float(num)
            u = unit.lower()
            if u.startswith("d"):
                total_sec += v * 86400
            elif u.startswith("h"):
                total_sec += v * 3600
            elif u.startswith("m"):
                total_sec += v * 60
            else:
                total_sec += v
        if total_sec >= 5:
            return now_ts + total_sec + 30.0, True

    # 4) Explicit date + time or wall-clock time:
    #    `resets 5pm (Asia/Kolkata)`, `resets at 11:30 AM`, `try again at Dec 16, 2026 9:00 AM UTC`
    tz_m = re.search(r"\(([A-Za-z_]+/[A-Za-z_+-]+)\)|\b(UTC|GMT|IST|PST|PDT|EST|EDT|CST|CDT|CET|CEST|BST|JST|SGT)\b", text)
    tz = _resolve_tz((tz_m.group(1) or tz_m.group(2)) if tz_m else None)
    now_dt = datetime.fromtimestamp(now_ts, tz=tz)

    # 4a) Month Day [, Year] [at] HH[:MM] [am/pm]
    md = re.search(
        r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
        r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+(\d{1,2})"
        r"(?:,?\s*(\d{4}))?(?:\s*(?:at|,)?\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?)?",
        text, re.IGNORECASE,
    )
    if md and md.group(4):
        mon = _MONTHS[md.group(1).lower()]
        day = int(md.group(2))
        yr = int(md.group(3)) if md.group(3) else now_dt.year
        hr = int(md.group(4))
        mn = int(md.group(5) or 0)
        ampm = (md.group(6) or "").lower()
        if ampm == "pm" and hr < 12:
            hr += 12
        elif ampm == "am" and hr == 12:
            hr = 0
        if 0 <= hr <= 23 and 0 <= mn <= 59:
            try:
                dt = datetime(yr, mon, day, hr, mn, tzinfo=tz)
                if not md.group(3) and dt.timestamp() <= now_ts:
                    dt = datetime(yr + 1, mon, day, hr, mn, tzinfo=tz)
                if dt.timestamp() > now_ts:
                    return dt.timestamp() + 30.0, True
            except Exception:
                pass

    # 4b) Wall-clock time after resets/at/until: `resets 5pm`, `resets at 11:30 AM`, `try again at 17:30`
    tm = re.search(
        r"(?:resets?(?:\s+at)?|try\s+again\s+at|until|after|at)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b",
        text, re.IGNORECASE,
    ) or re.search(
        r"(?:resets?(?:\s+at)?|try\s+again\s+at|until)\s+(\d{1,2}):(\d{2})\b",
        text, re.IGNORECASE,
    )
    if tm:
        hr = int(tm.group(1))
        mn = int(tm.group(2) or 0)
        ampm = (tm.group(3) if tm.lastindex and tm.lastindex >= 3 else "") or ""
        ampm = ampm.lower()
        if ampm == "pm" and hr < 12:
            hr += 12
        elif ampm == "am" and hr == 12:
            hr = 0
        if 0 <= hr <= 23 and 0 <= mn <= 59:
            dt = now_dt.replace(hour=hr, minute=mn, second=0, microsecond=0)
            if dt.timestamp() <= now_ts + 15:
                dt += timedelta(days=1)
            return dt.timestamp() + 30.0, True

    # 5) Fallback cooldown if no explicit reset time was stated
    low = text.lower()
    if any(k in low for k in ("session", "5-hour", "usage limit", "quota", "credit")):
        return now_ts + 2700.0, False   # 45 minutes
    return now_ts + 900.0, False        # 15 minutes for transient 429 / overload


def _fmt_reset_local(ts: float) -> str:
    dt = datetime.fromtimestamp(ts).astimezone()
    now = datetime.now().astimezone()
    t_str = dt.strftime("%-I:%M %p")
    if dt.date() == now.date():
        return t_str
    return dt.strftime("%b %-d %-I:%M %p")


def mark_rate_limited(provider: str, err_msg: str, now: float | None = None) -> dict:
    """Record a session/rate limit cooldown for `provider` with parsed reset time."""
    now_ts = time.time() if now is None else float(now)
    reset_at, explicit = parse_reset_time(err_msg, now=now_ts)
    info = {
        "reset_at": reset_at,
        "reset_str": _fmt_reset_local(reset_at),
        "explicit": explicit,
        "recorded_at": now_ts,
        "reason": _sanitize_secrets(str(err_msg))[:180],
    }
    with _limits_lock:
        _limits[provider] = info
        _save_limits()
    if provider in _state:
        _state[provider].update(
            ok=False,
            error=f"Session/rate limit reached (resets {info['reset_str']})",
            checked=now_ts,
        )
    return info


def clear_limit(provider: str):
    with _limits_lock:
        removed = _limits.pop(provider, None)
        if removed is not None:
            _save_limits()
    if removed is not None and provider in _state:
        _state[provider].update(ok=None, error=None, checked=0.0)


def limit_info(provider: str, now: float | None = None) -> dict | None:
    """Return active limit info for `provider`, or None if available.
    Automatically clears expired limits when `now >= reset_at` so Kestrel switches back immediately!"""
    now_ts = time.time() if now is None else float(now)
    with _limits_lock:
        info = _limits.get(provider)
        if not info:
            return None
        if now_ts >= float(info.get("reset_at", 0)):
            _limits.pop(provider, None)
            _save_limits()
            _recovered_notice[provider] = now_ts
            if provider in _state and "limit" in str(_state[provider].get("error") or "").lower():
                _state[provider].update(ok=None, error=None, checked=0.0)
            return None
        rem = max(0, int(info["reset_at"] - now_ts))
        return {**info, "remaining_sec": rem, "reset_str": _fmt_reset_local(info["reset_at"])}


def earliest_limit_reset(providers: tuple[str, ...] = FRONTIER_PROVIDERS, now: float | None = None) -> tuple[str | None, dict | None]:
    best_p, best_info = None, None
    for p in providers:
        li = limit_info(p, now=now)
        if li and (best_info is None or li["reset_at"] < best_info["reset_at"]):
            best_p, best_info = p, li
    return best_p, best_info


def frontier_failover_order(preferred: str, now: float | None = None) -> tuple[list[str], list[str]]:
    """Build ordered list of installed, non-limited frontier providers with `preferred` first
    (automatically switching back to `preferred` as soon as its reset_at has passed!)."""
    notes: list[str] = []
    pref = preferred if preferred in FRONTIER_PROVIDERS else FRONTIER_PROVIDERS[0]
    base_order = [pref] + [p for p in FRONTIER_PROVIDERS if p != pref]
    available: list[str] = []
    for p in base_order:
        if not provider_installed(p):
            continue
        li = limit_info(p, now=now)
        if li is not None:
            if p == pref:
                notes.append(f"{p} session limit active (resets {li['reset_str']}) — switching to next available provider")
            continue
        if p == pref and p in _recovered_notice:
            _recovered_notice.pop(p, None)
            notes.append(f"{p} session limit reset — switched back to preferred provider {p}")
        available.append(p)
    return available, notes


def any_frontier_ready(preferred: str | None = None) -> tuple[bool, str | None, str | None]:
    """Check if `preferred` (or a failover frontier provider when `preferred` is rate-limited) is ready.
    Returns (ok, active_provider, error)."""
    pref = preferred if preferred in FRONTIER_PROVIDERS else FRONTIER_PROVIDERS[0]
    if preferred in FRONTIER_PROVIDERS:
        if not provider_installed(pref) or limit_info(pref):
            return False, None, f"{pref} is unavailable. Choose Auto to allow other providers."
        ready,err = provider_ready(pref)
        return ready, pref if ready else None, err
    cands, _ = frontier_failover_order(pref)
    if not cands:
        ep, ei = earliest_limit_reset()
        if ep and ei:
            return False, None, f"All frontier AI providers hit session limits. Earliest reset: {ep} at {ei['reset_str']}."
        return False, None, f"{pref} CLI not found on this Mac"

    # If preferred is currently rate-limited, we are already in failover mode -> check remaining providers
    pref_limited = (pref not in cands) and provider_installed(pref)
    last_err = None
    for p in cands:
        ok, err = provider_ready(p)
        if ok:
            return True, p, None
        last_err = err
        if not pref_limited and p == pref and not is_rate_limit_error(err or ""):
            # Explicit provider failed for non-limit reason (e.g. logged out) -> report clearly
            return False, None, err
    return False, None, last_err or "No AI provider available"


# ------------------------------------------------------------------ error helpers & pre-flight

LOGIN_HELP = "Claude Code is logged out. Open Terminal, run  claude  and type  /login  , then try again."
CODEX_HELP = "Codex CLI is not authenticated. Open Terminal and sign in via ChatGPT / codex login."
AGY_HELP = "Antigravity CLI (agy) is not signed in. Open Terminal and run  /Applications/Gemini.app/Contents/Helpers/agy  once to sign in (or set GEMINI_API_KEY)."


def friendly_claude_error(msg: str) -> str:
    msg = _sanitize_secrets(msg)
    m = msg.lower()
    if any(t in m for t in ("oauth", "authenticate", "401", "login", "not logged in", "api key")):
        return LOGIN_HELP + f" ({msg[:120]})"
    return msg


def _friendly_error(provider: str, msg: str) -> str:
    msg = _sanitize_secrets(msg)
    if provider == "claude":
        return friendly_claude_error(msg)
    m = msg.lower()
    if provider == "codex" and any(t in m for t in ("auth", "401", "login", "sign in", "unauthorized")):
        return CODEX_HELP + f" ({msg[:120]})"
    if provider == "gemini" and any(t in m for t in ("sign in", "login", "401", "unauthenticated", "oauth")):
        return AGY_HELP + f" ({msg[:120]})"
    return msg


def claude_ready(max_age: float = 600) -> tuple[bool, str | None]:
    return provider_ready("claude", max_age=max_age)


def provider_ready(provider: str, max_age: float = 600) -> tuple[bool, str | None]:
    if provider == "gemma":
        ok, names, err = _ollama_models()
        return ok and bool(names), err
    if provider not in _state:
        return True, None
    if not provider_installed(provider):
        return False, f"{provider} CLI not found on this Mac"
    li = limit_info(provider)
    if li is not None:
        return False, f"{provider} session limit reached (resets {li['reset_str']})"
    st = _state[provider]
    if st["ok"] is not None and time.time() - st["checked"] < max_age:
        return bool(st["ok"]), st["error"]
    r = test_provider(provider)
    return r["ok"], r.get("error")


def _extract_envelope_payload(out: dict, schema: dict | None):
    """Extract recipe JSON from any Claude / Antigravity JSON envelope cleanly."""
    for key in ("structured_output", "result", "response", "output", "text", "content", "final_response", "message"):
        val = out.get(key)
        if isinstance(val, dict):
            ok, _ = validate_response(val, schema)
            if ok or not schema:
                return val
            # Sometimes message/content wraps nested text
            nested = _extract_envelope_payload(val, schema)
            if nested is not None:
                return nested
        elif isinstance(val, str) and val.strip():
            parsed = extract_json(val, schema=schema)
            if parsed is not None:
                return parsed
        elif isinstance(val, list):
            # e.g. content blocks [{"type": "text", "text": "..."}]
            parts = []
            for item in val:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            if parts:
                parsed = extract_json("\n".join(parts), schema=schema)
                if parsed is not None:
                    return parsed
    if "status" not in out and "is_error" not in out and "subtype" not in out:
        return out
    return None


def _snippet(raw: str, limit: int = 160) -> str:
    s = re.sub(r"\s+", " ", _sanitize_secrets(str(raw or ""))).strip()
    return (s[:limit] + "…") if len(s) > limit else s


# ------------------------------------------------------------------ provider backends

def ask_claude(prompt: str, images: list[np.ndarray], timeout=240, schema: dict | None = None,
               model: str | None = None) -> dict:
    exe = claude_bin()
    if not exe:
        raise RuntimeError("Claude Code CLI not found")
    files = [str(_save(im)) for im in images]
    full = (prompt + "\n\nUse the Read tool to look at these image files (in order): "
            + ", ".join(files) + "\nAnswer with ONLY the raw JSON object, no prose or markdown.")
    mod = sanitize_model("claude", model) or default_model("claude")
    cmd = [exe, "-p", full, "--output-format", "json", "--model", mod,
           "--allowedTools", "Read", "--max-turns", "12"]
    if schema:
        cmd += ["--json-schema", json.dumps(schema)]
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(CACHE_DIR / "ai"), env=env)
    raw = r.stdout or ""
    out = _parse_json_candidate(raw.strip())
    if out is None:
        out = extract_json(raw)
    if out is None:
        msg = _friendly_error("claude", (r.stderr or raw or f"exit {r.returncode}")[:300])
        if is_rate_limit_error(msg):
            mark_rate_limited("claude", msg)
        else:
            _state["claude"].update(ok=False, error=msg, checked=time.time())
        raise RuntimeError(msg)
    if r.returncode != 0 or out.get("is_error") or out.get("subtype") in ("error_max_turns", "error_during_execution"):
        err_src = str(out.get("result") or out.get("error") or out.get("subtype") or r.stderr or f"exit {r.returncode}")
        msg = _friendly_error("claude", err_src[:300])
        if is_rate_limit_error(msg):
            mark_rate_limited("claude", msg)
        else:
            _state["claude"].update(ok=False, error=msg, checked=time.time())
        raise RuntimeError(msg)
    res = _extract_envelope_payload(out, schema)
    ok, why = validate_response(res, schema)
    if not ok:
        got = _snippet(str(out.get("result") or raw))
        raise RuntimeError(f"Claude returned invalid recipe: {why} (got: {got})")
    clear_limit("claude")
    _state["claude"].update(ok=True, error=None, checked=time.time())
    return res


def ask_codex(prompt: str, images: list[np.ndarray], timeout=240, schema: dict | None = None,
              model: str | None = None) -> dict:
    """OpenAI GPT via local Codex CLI (`codex exec -i ... --output-schema ...`)."""
    exe = codex_bin()
    if not exe:
        raise RuntimeError("Codex CLI not found (install ChatGPT/Codex app or codex CLI)")
    files = [str(_save(im)) for im in images]
    mod = sanitize_model("codex", model) or default_model("codex")
    with tempfile.NamedTemporaryFile(prefix="codex_out_", suffix=".txt", dir=str(CACHE_DIR / "ai"), delete=False) as tf:
        out_path = Path(tf.name)
    try:
        cmd = [
            exe, "exec", "--ephemeral", "--skip-git-repo-check",
            "--sandbox", "read-only", "-C", str(CACHE_DIR / "ai"),
        ]
        if mod:
            cmd += ["-m", mod]
        cmd += ["-o", str(out_path)]
        for f in files:
            cmd += ["-i", f]
        if schema:
            cmd += ["--output-schema", str(_write_schema_file(schema, strict=True))]
        cmd.append("-")
        full_prompt = prompt + "\n\nRespond with ONLY the valid raw JSON object matching the schema, no prose or markdown."
        r = subprocess.run(cmd, input=full_prompt, capture_output=True, text=True, timeout=timeout, cwd=str(CACHE_DIR / "ai"))
        raw_file = out_path.read_text() if out_path.exists() else ""
        if r.returncode != 0:
            err_src = (r.stderr or raw_file or r.stdout or f"exit {r.returncode}")[:300]
            msg = _friendly_error("codex", err_src)
            if is_rate_limit_error(err_src):
                mark_rate_limited("codex", err_src)
            else:
                _state["codex"].update(ok=False, error=msg, checked=time.time())
            raise RuntimeError(msg)
        res = extract_json(raw_file, schema=schema) if raw_file.strip() else None
        if res is None and (r.stdout or "").strip():
            res = extract_json(r.stdout, schema=schema)
        ok, why = validate_response(res, schema)
        if not ok:
            combined_err = f"{raw_file}\n{r.stderr or ''}"
            if is_rate_limit_error(combined_err):
                mark_rate_limited("codex", combined_err)
                raise RuntimeError(_friendly_error("codex", combined_err[:300]))
            got = _snippet(raw_file or r.stdout or r.stderr)
            raise RuntimeError(f"Codex returned invalid recipe: {why} (got: {got})")
        clear_limit("codex")
        _state["codex"].update(ok=True, error=None, checked=time.time())
        return res
    finally:
        out_path.unlink(missing_ok=True)


def _gemini_api_model_and_thinking(cli_model: str) -> tuple[str, dict | None]:
    """Map CLI model IDs (e.g. `gemini-4-neon-high`) to official Gemini REST API ID + thinkingConfig."""
    m = (cli_model or "gemini-4-neon-high").strip()
    for suffix, lvl in (("-xhigh", "HIGH"), ("-high", "HIGH"), ("-medium", "MEDIUM"), ("-low", "LOW")):
        if m.endswith(suffix):
            return m[:-len(suffix)], {"thinkingLevel": lvl}
    return m, None


def _ask_gemini_rest(prompt: str, images: list[np.ndarray], model: str, schema: dict | None, timeout: int) -> dict:
    """Direct Gemini REST API fallback using x-goog-api-key header (NEVER puts API key in URL!)."""
    key = gemini_api_key()
    if not key:
        raise RuntimeError("No GEMINI_API_KEY")
    api_model, thinking = _gemini_api_model_and_thinking(model)
    parts = []
    for im in images:
        b64 = base64.b64encode(_save(im, 1024).read_bytes()).decode()
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
    parts.append({"text": prompt + "\nReturn ONLY the valid JSON object."})
    gen_cfg: dict = {"responseMimeType": "application/json", "temperature": 0.2}
    if schema:
        gen_cfg["responseSchema"] = schema
    if thinking:
        gen_cfg["thinkingConfig"] = thinking
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{api_model}:generateContent"
    try:
        r = httpx.post(
            url,
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json={"contents": [{"parts": parts}], "generationConfig": gen_cfg},
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
    except Exception as ex:
        raise RuntimeError(_sanitize_secrets(str(ex))[:300]) from None
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    res = extract_json(text, schema=schema)
    ok, why = validate_response(res, schema)
    if not ok:
        raise RuntimeError(f"Gemini API returned invalid recipe: {why} (got: {_snippet(text)})")
    return res


def ask_gemini(prompt: str, images: list[np.ndarray], timeout=240, schema: dict | None = None,
               model: str | None = None) -> dict:
    """Google Gemini (including Gemini 4 Neon) via Antigravity CLI (`agy -p`) with strict
    status/exit-code validation and sandboxed permissions (no --dangerously-skip-permissions)."""
    mod = sanitize_model("gemini", model) or default_model("gemini")
    exe = agy_bin()
    if exe:
        files = [str(_save(im)) for im in images]
        full = (prompt + "\n\nInspect these image files in order using your file-reading tool: "
                + ", ".join(files) + "\nReturn ONLY the JSON object, no prose.")
        cmd = [
            exe, "-p", full, "--output-format", "json",
            "--mode", "plan",
            "--add-dir", str(CACHE_DIR / "ai"),
            "--sandbox", "--disable-slash-commands",
        ]
        if mod:
            cmd += ["--model", mod]
        if schema:
            cmd += ["--json-schema", str(_write_schema_file(schema, strict=False))]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(CACHE_DIR / "ai"))
        raw = r.stdout or ""
        out = _parse_json_candidate(raw.strip())
        if out is None and raw.strip():
            out = extract_json(raw)

        # STRICT ERROR DETECTION: check exit code, Antigravity `status` field (SUCCESS/ERROR/CANCELED/INTERRUPTED),
        # and `is_error` BEFORE ever attempting to extract a recipe!
        failed = (r.returncode != 0)
        err_txt = ""
        if isinstance(out, dict):
            st = str(out.get("status") or "").upper()
            if st and st != "SUCCESS":
                failed = True
                err_txt = str(out.get("error") or out.get("message") or out.get("result") or st)
            elif out.get("is_error") is True:
                failed = True
                err_txt = str(out.get("result") or out.get("error") or "CLI error")
        elif failed:
            err_txt = (r.stderr or raw or f"exit {r.returncode}")

        if failed:
            if gemini_api_key():
                try:
                    res = _ask_gemini_rest(prompt, images, mod, schema, timeout)
                    clear_limit("gemini")
                    _state["gemini"].update(ok=True, error=None, checked=time.time())
                    return res
                except Exception as ex:
                    msg = _friendly_error("gemini", str(ex)[:300])
                    if is_rate_limit_error(msg):
                        mark_rate_limited("gemini", msg)
                    else:
                        _state["gemini"].update(ok=False, error=msg, checked=time.time())
                    raise RuntimeError(msg)
            raw_err = (err_txt or r.stderr or raw or f"exit {r.returncode}")[:300]
            msg = _friendly_error("gemini", raw_err)
            if is_rate_limit_error(raw_err):
                mark_rate_limited("gemini", raw_err)
            else:
                _state["gemini"].update(ok=False, error=msg, checked=time.time())
            raise RuntimeError(msg)

        # Extract strictly from the payload fields of a SUCCESS envelope (never treat raw envelope as recipe)
        res = _extract_envelope_payload(out, schema) if isinstance(out, dict) else extract_json(raw, schema=schema)
        if res is None and raw.strip():
            res = extract_json(raw, schema=schema)

        ok, why = validate_response(res, schema)
        if not ok:
            if is_rate_limit_error(raw) or is_rate_limit_error(r.stderr or ""):
                lim_src = raw if is_rate_limit_error(raw) else (r.stderr or raw)
                mark_rate_limited("gemini", lim_src)
                raise RuntimeError(_friendly_error("gemini", lim_src[:300]))
            msg = _friendly_error("gemini", f"invalid recipe from agy: {why} (got: {_snippet(raw)})")
            raise RuntimeError(msg)
        clear_limit("gemini")
        _state["gemini"].update(ok=True, error=None, checked=time.time())
        return res

    if gemini_api_key():
        try:
            res = _ask_gemini_rest(prompt, images, mod, schema, timeout)
            clear_limit("gemini")
            _state["gemini"].update(ok=True, error=None, checked=time.time())
            return res
        except Exception as ex:
            msg = _friendly_error("gemini", str(ex)[:300])
            if is_rate_limit_error(msg):
                mark_rate_limited("gemini", msg)
            else:
                _state["gemini"].update(ok=False, error=msg, checked=time.time())
            raise RuntimeError(msg)

    raise RuntimeError("Neither Antigravity CLI (agy) nor GEMINI_API_KEY was found")


def ask_gemma(prompt: str, images: list[np.ndarray], timeout=180, schema: dict | None = None,
              model: str | None = None) -> dict:
    """Local Ollama vision model (`gemma4:latest`, `qwen3.8:27b`, etc.)."""
    s = load_settings()
    mod = sanitize_model("gemma", model) or default_model("gemma")
    imgs = [base64.b64encode(_save(im, 896).read_bytes()).decode() for im in images]
    body = {"model": mod, "stream": False, "think": False,
            "format": schema or "json", "options": {"temperature": 0.2, "num_ctx": 8192},
            "messages": [{"role": "user", "content": prompt + "\nReply with JSON only.", "images": imgs}]}
    r = httpx.post(s.get("ollama_url", "http://localhost:11434") + "/api/chat", json=body, timeout=timeout, trust_env=False)
    r.raise_for_status()
    raw_content = r.json().get("message", {}).get("content", "")
    res = extract_json(raw_content, schema=schema)
    ok, why = validate_response(res, schema)
    if not ok:
        raise RuntimeError(f"Ollama ({mod}) returned invalid JSON: {why} (got: {_snippet(raw_content)})")
    return res


_DISPATCH = {
    "claude": ask_claude,
    "codex": ask_codex,
    "gemini": ask_gemini,
    "gemma": ask_gemma,
}

_JSON_RETRY_HINT = (
    "\n\nIMPORTANT: Your previous response could not be parsed as valid JSON. "
    "Output ONLY a single raw JSON object with all required schema fields — zero markdown fences, zero prose."
)


def _is_json_format_error(msg: str) -> bool:
    m = (msg or "").lower()
    return any(t in m for t in ("invalid recipe", "invalid json", "not a json object", "missing required fields", "error_max_turns"))


def ask(prompt: str, images: list[np.ndarray], engine: str | None = None,
        schema: dict | None = None, model: str | None = None,
        allow_failover: bool = True, status_notes: list | None = None,
        frontier_only: bool = False) -> tuple[dict | None, str, str | None]:
    """Returns (json, engine_used, error).
    engine: auto | claude | codex | gemini | gemma | off.
    - 'off' strictly returns (None, 'off', None) with zero cloud/local calls.
    - Auto may try other providers. Named providers stay pinned.
    - Retries once automatically on transient non-JSON responses.
    - Every response passes mandatory `validate_response(res, schema)`."""
    engine = engine if engine is not None else (load_settings().get("ai_engine") or "auto")
    if engine == "off":
        return None, "off", None
    if engine == "gemma":
        order = ["gemma"]
        pref = "gemma"
        pref_was_limited = False
    elif engine == "auto" or engine in FRONTIER_PROVIDERS:
        pref = engine if engine in FRONTIER_PROVIDERS else FRONTIER_PROVIDERS[0]
        pref_was_limited = (limit_info(pref) is not None)
        if allow_failover and engine == "auto":
            cands, f_notes = frontier_failover_order(pref)
            if status_notes is not None:
                status_notes.extend(f_notes)
            order = list(cands)
        else:
            order = [pref] if (provider_installed(pref) and limit_info(pref) is None) else []
        if engine == "auto" and not frontier_only:
            order.append("gemma")
    else:
        return None, "none", f"Unknown AI provider: {engine}"

    if not order:
        ep, ei = earliest_limit_reset()
        if ep and ei:
            return None, "none", f"All frontier AI providers hit session limits. Earliest reset: {ep} at {ei['reset_str']}."
        return None, "none", "no AI engine available"

    errors = []
    in_failover = (engine == "auto") or pref_was_limited
    for idx, e in enumerate(order):
        if e != "gemma" and not provider_installed(e):
            continue
        if e in FRONTIER_PROVIDERS and limit_info(e) is not None:
            continue
        if in_failover and e in _state:
            st = _state[e]
            if st["ok"] is False and time.time() - st["checked"] < 600 and not is_rate_limit_error(st.get("error") or ""):
                # Skip a backup provider already known to be logged out/broken during failover
                if e != pref:
                    continue
        use_model = sanitize_model(e, model) if (model and e == pref) else None
        for attempt in range(2):
            cur_prompt = prompt if attempt == 0 else (prompt + _JSON_RETRY_HINT)
            try:
                res = _DISPATCH[e](cur_prompt, images, schema=schema, model=use_model)
                if e != pref and engine in FRONTIER_PROVIDERS and status_notes is not None:
                    li = limit_info(pref)
                    rst = f" ({pref} resets {li['reset_str']})" if li else ""
                    status_notes.append(f"Session limit failover: edited with {e}{rst}")
                return res, e, None
            except Exception as ex:
                err_str = _sanitize_secrets(str(ex))
                if e in FRONTIER_PROVIDERS and is_rate_limit_error(err_str):
                    li = limit_info(e) or mark_rate_limited(e, err_str)
                    errors.append(f"{e}: limit reached (resets {li['reset_str']})")
                    in_failover = True
                    next_p = next((x for x in order[idx + 1:] if x in FRONTIER_PROVIDERS and provider_installed(x) and limit_info(x) is None), None)
                    if status_notes is not None:
                        if next_p:
                            status_notes.append(f"{e} hit session limit (resets {li['reset_str']}) → switching to {next_p}")
                        else:
                            status_notes.append(f"{e} hit session limit (resets {li['reset_str']})")
                    break  # move immediately to next provider
                if attempt == 0 and _is_json_format_error(err_str):
                    continue  # 1 automatic retry for transient non-JSON reply
                errors.append(f"{e}: {err_str}")
                break
        if engine in FRONTIER_PROVIDERS and not in_failover:
            # Explicit provider failed for a non-limit reason (e.g. not signed in) -> don't silently hide it
            break

    ep, ei = earliest_limit_reset()
    if in_failover and ep and ei and all(limit_info(p) is not None or not provider_installed(p) for p in FRONTIER_PROVIDERS):
        return None, "none", f"All frontier AI providers hit session limits. Earliest reset: {ep} at {ei['reset_str']}."
    return None, "none", "; ".join(errors) or "no AI engine available"


# ------------------------------------------------------------------ status & real visual test

def status() -> dict:
    s = load_settings()
    g_ok, g_models, g_err = _ollama_models()
    gem = {"ok": g_ok and s.get("gemma_model") in g_models, "models": g_models,
           "running": g_err is None,
           "installed": bool(shutil.which("ollama") or Path("/Applications/Ollama.app").is_dir())}
    if g_err:
        gem["error"] = g_err

    def _pstat(p: str, inst: bool) -> dict:
        li = limit_info(p)
        st = _state[p]
        out = {"installed": inst, "ok": False if li else st["ok"], "error": f"Limit resets {li['reset_str']}" if li else st["error"]}
        if li:
            out["limit"] = {"reset_at": li["reset_at"], "reset_str": li["reset_str"], "remaining_sec": li["remaining_sec"]}
        return out

    return {
        "engine": s.get("architect_provider") or s.get("ai_engine"),
        "models": provider_models(),
        "claude": _pstat("claude", bool(claude_bin())),
        "codex": _pstat("codex", bool(codex_bin())),
        "gemini": _pstat("gemini", bool(agy_bin() or gemini_api_key())),
        "gemma": gem,
        "agy": bool(agy_bin()),
    }


def test_provider(provider: str, model: str | None = None) -> dict:
    """Real visual perception test: sends a vivid RED test image and verifies the model
    actually saw the image pixels and returned valid schema JSON."""
    img = np.zeros((128, 128, 3), np.uint8)
    img[:, :] = (230, 35, 35)           # vivid red canvas
    img[96:120, 96:120] = (35, 90, 230) # tiny blue corner square
    schema = {
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "dominant_color": {"type": "string", "enum": ["red", "green", "blue", "gray"]},
        },
        "required": ["ok", "dominant_color"],
        "additionalProperties": False,
    }
    fn = _DISPATCH.get(provider)
    if not fn:
        return {"ok": False, "error": f"Unknown provider: {provider}"}
    use_mod = sanitize_model(provider, model) or default_model(provider)
    try:
        res = fn(
            'Inspect the attached image and return JSON {"ok": true, "dominant_color": "<red|green|blue|gray>"} naming the dominant background colour of the image.',
            [img], timeout=90, schema=schema, model=use_mod,
        )
        if not res.get("ok") or str(res.get("dominant_color", "")).lower() != "red":
            msg = f"Vision check failed: expected dominant_color='red', got {res}"
            if provider in _state:
                _state[provider].update(ok=False, error=msg, checked=time.time())
            return {"ok": False, "provider": provider, "model": use_mod, "error": msg}
        return {"ok": True, "provider": provider, "model": use_mod}
    except Exception as ex:
        msg = _friendly_error(provider, str(ex))
        if provider in FRONTIER_PROVIDERS and is_rate_limit_error(str(ex)):
            li = limit_info(provider) or mark_rate_limited(provider, str(ex))
            return {"ok": False, "provider": provider, "model": use_mod, "error": f"Session limit reached (resets {li['reset_str']})", "limit": li}
        if provider in _state:
            _state[provider].update(ok=False, error=msg, checked=time.time())
        return {"ok": False, "provider": provider, "model": use_mod, "error": msg}


def test_claude() -> dict:
    return test_provider("claude")
