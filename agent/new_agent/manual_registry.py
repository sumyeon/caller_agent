"""Product manual registry for RAG lookup."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ManualEntry:
    product_type: str
    file_name: str


_MANUALS: dict[str, ManualEntry] = {
    "로봇청소기": ManualEntry("로봇청소기", "robot_cleaner_manual.pdf"),
}


def get_manual_entry(product_type: Optional[str]) -> Optional[ManualEntry]:
    if not product_type:
        return None
    return _MANUALS.get(product_type)


def manual_path(entry: ManualEntry) -> Path:
    return Path(__file__).resolve().parent.parent / "data" / entry.file_name


def list_supported_manual_products() -> list[str]:
    return sorted(_MANUALS)
