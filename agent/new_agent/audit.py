"""Small audit-event helpers for production diagnostics."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from .state import CustomerServiceState


def make_event(event_type: str, **payload: Any) -> dict[str, Any]:
    return {
        "type": event_type,
        "at": datetime.now().isoformat(timespec="seconds"),
        **{k: v for k, v in payload.items() if v is not None},
    }


def append_audit_events(
    state: CustomerServiceState,
    updates: dict[str, Any],
    *events: Optional[dict[str, Any]],
) -> None:
    valid_events = [event for event in events if event]
    if not valid_events:
        return
    base = list(updates.get("audit_events") or state.get("audit_events") or [])
    updates["audit_events"] = [*base, *valid_events]
