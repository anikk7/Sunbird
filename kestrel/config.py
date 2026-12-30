"""Paths and persisted settings for Kestrel."""
from __future__ import annotations

import json
import threading
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = APP_DIR / "web"
MODELS_DIR = APP_DIR / "models"
DATA_DIR = Path.home() / ".kestrel"
CACHE_DIR = DATA_DIR / "cache"
SETTINGS_FILE = DATA_DIR / "settings.json"
EDITS_DIR = DATA_DIR / "edits"       # per-photo edit files, kept out of the photo folders

for d in (DATA_DIR, EDITS_DIR, CACHE_DIR, CACHE_DIR / "thumbs", CACHE_DIR / "masks", CACHE_DIR / "depth",
          CACHE_DIR / "meta", CACHE_DIR / "focus", CACHE_DIR / "ai"):
    d.mkdir(parents=True, exist_ok=True)

RAW_EXT = {".nef", ".nrw", ".dng", ".cr2", ".cr3", ".arw", ".raf", ".orf", ".rw2"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
ALL_EXT = RAW_EXT | IMG_EXT
CAMERAS = {
    "all": RAW_EXT,
    "nikon": {".nef", ".nrw", ".dng"},
    "canon": {".cr2", ".cr3", ".dng"},
    "sony": {".arw", ".dng"},
}
SUBJECTS = ("auto", "bird", "animal", "portrait", "landscape")

SIDECAR_SUFFIX = ".kestrel.json"   # legacy: edit files used to sit next to the photo

DEFAULT_SETTINGS = {
    "onboarded": False,
    "camera": "all",
    "subject_mode": "auto",
    "library_root": str(Path.home() / "Pictures" / "Kestrel"),
    "folder_template": "{year}/{date} {event}",
    # Legacy default engine (kept for backwards compatibility)
    "ai_engine": "off",            # auto | claude | codex | gemini | gemma | off
    # Role-specific provider + exact model selection
    "architect_provider": "off",   # auto | claude | codex | gemini | gemma | off
    "architect_model": "",          # blank -> provider default below
    "reviewer_provider": "same",    # same | claude | codex | gemini | gemma | off
    "reviewer_model": "",
    "judge_provider": "off",       # auto | claude | codex | gemini | gemma | off
    "judge_model": "",
    # Default exact model per provider
    "claude_model": "sonnet",
    "codex_model": "gpt-6.2-sol",
    "gemini_model": "gemini-4-neon-high",
    "gemma_model": "gemma4:latest",
    "ollama_url": "http://localhost:11434",
    "import_jpeg_pairs": True,
    "export_quality": 92,
    "export_long_edge": 0,          # 0 = full resolution
    "auto_export_after_edit": True,
    "recent_sources": [],
}

_lock = threading.Lock()


def load_settings() -> dict:
    s = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            s.update(json.loads(SETTINGS_FILE.read_text()))
        except Exception:
            pass
    return s


def save_settings(patch: dict) -> dict:
    with _lock:
        s = load_settings()
        for k, v in patch.items():
            if k in DEFAULT_SETTINGS:
                s[k] = v
        tmp = SETTINGS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(s, indent=2))
        tmp.replace(SETTINGS_FILE)
        return s
