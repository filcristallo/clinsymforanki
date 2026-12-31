#!/usr/bin/env python3
"""
Builds the ready-to-install `ClinSym_for_Anki.ankiaddon` package from `clinsym_for_anki/`.
Per Anki's `.ankiaddon` specification, the zip archive contains the add-on's root files directly
(`__init__.py`, `manifest.json`, `config.json`, `config.md`, `assets/`, `core/`, `ui/`)
without an outer wrapper directory and excluding runtime caches, `meta.json`, dotfiles, symlinks,
or secrets. Writes atomically via a temporary file + `os.replace()`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parent.parent
ADDON_DIR = ROOT / "clinsym_for_anki"
OUTPUT_FILE = ROOT / "ClinSym_for_Anki.ankiaddon"

EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", "user_files", ".git"}
EXCLUDE_FILES = {"meta.json", "settings.json", ".DS_Store"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".tmp", ".sqlite3", ".db", ".key", ".pem", ".log", ".bak"}
TEXT_SCAN_SUFFIXES = {".py", ".json", ".md", ".txt", ".js", ".css", ".html", ".svg", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml"}
_GEMINI_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")


def _path_is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def build_package() -> Path:
    if not ADDON_DIR.is_dir():
        raise FileNotFoundError(f"Add-on directory not found: {ADDON_DIR}")

    addon_root_resolved = ADDON_DIR.resolve()
    cfg_path = ADDON_DIR / "config.json"
    if cfg_path.is_file():
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if str(cfg_data.get("gemini_api_key") or "").strip():
            raise RuntimeError("Refusing to package: non-empty gemini_api_key detected in config.json!")

    count = 0
    fd, tmp_name = tempfile.mkstemp(prefix=".clinsym_build_", suffix=".ankiaddon", dir=str(ROOT))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(ADDON_DIR.rglob("*")):
                if path.is_symlink():
                    raise RuntimeError(f"Refusing to package symlink inside add-on tree: {path}")
                if path.is_dir():
                    continue
                resolved = path.resolve()
                if not _path_is_relative_to(resolved, addon_root_resolved):
                    raise RuntimeError(f"Path escapes add-on directory: {path}")
                rel = path.relative_to(ADDON_DIR)
                if any(part in EXCLUDE_DIRS or part.startswith(".") for part in rel.parts):
                    continue
                if path.name in EXCLUDE_FILES or path.suffix.lower() in EXCLUDE_SUFFIXES:
                    continue
                if path.suffix.lower() in TEXT_SCAN_SUFFIXES:
                    txt = path.read_text(encoding="utf-8", errors="ignore")
                    if _GEMINI_KEY_RE.search(txt):
                        raise RuntimeError(f"Refusing to package: potential API key detected in {rel.as_posix()}!")
                zf.write(path, arcname=rel.as_posix())
                count += 1
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, OUTPUT_FILE)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    print(f"Built {OUTPUT_FILE.name} ({count} files, {OUTPUT_FILE.stat().st_size / 1024:.1f} KB)")
    return OUTPUT_FILE


if __name__ == "__main__":
    build_package()
