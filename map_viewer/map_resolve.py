"""
Resolve logical map paths from the feature CSV to local .map / .png under MAP_SEARCH_DIRS.

Preview image: same path as the ``*.map`` row but extension ``.png`` only (``fn`` is never raw image bytes).
"""
from __future__ import annotations

import os
from pathlib import Path

from .config import MAP_SEARCH_DIRS

_CACHE: dict[str, Path] | None = None


def clear_search_cache() -> None:
    global _CACHE
    _CACHE = None


def _basename_index() -> dict[str, Path]:
    global _CACHE
    if _CACHE is None:
        merged: dict[str, Path] = {}
        for root in MAP_SEARCH_DIRS:
            if not root.is_dir():
                continue
            for dirpath, _dirnames, filenames in os.walk(root):
                for name in filenames:
                    if name not in merged:
                        merged[name] = (Path(dirpath) / name).resolve()
        _CACHE = merged
    return _CACHE


def resolve_map_file(logical_fn: str) -> tuple[Path | None, Path | None, str | None]:
    """
    Returns (map_path, png_preview_path_or_none, note_if_fallback).

    ``png_preview_path`` is ``map_path.with_suffix('.png')`` when that file exists;
    the ``*.map`` file is never used as the browser image.
    """
    logical = logical_fn.strip()
    if not logical:
        return None, None, "empty fn"

    def _png_next_to_map(map_file: Path) -> Path | None:
        png = map_file.with_suffix(".png")
        return png.resolve() if png.is_file() else None

    p = Path(logical)
    if p.is_file():
        r = p.resolve()
        return r, _png_next_to_map(r), None

    base = p.name
    idx = _basename_index()
    if base in idx:
        found = idx[base]
        return found, _png_next_to_map(found), f"basename 매칭: {found}"

    return None, None, f"로컬 파일 없음 (basename={base})"
