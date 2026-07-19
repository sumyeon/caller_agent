"""Shared conversation state for the new_agent graph.

Kept intentionally flat. The Monitor and Conversation nodes both read
and write this state; tools update slots via the post-tool parser in
``graph.apply_tool_state_updates``.
"""

from __future__ import annotations

from typing import Annotated, Any, List, Optional, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages


class CustomerServiceState(TypedDict, total=False):
    """Per-session state. ``total=False`` because main.py opens a session
    with just ``{"messages": []}`` and the Monitor fills the rest in."""

    messages: Annotated[List[BaseMessage], add_messages]
    session_id: Optional[str]

    # Customer slots
    product_type: Optional[str]
    model_name: Optional[str]
    phone_number: Optional[str]
    serial_number: Optional[str]

    # Defect triage
    user_issue_desc: Optional[str]
    # Symptom catalog matching (used mainly on HRM=NotEnough path)
    symptom_category: Optional[str]
    symptom_confidence: Optional[float]
    symptom_candidates: Optional[List[str]]
    symptom_clarification_count: int

    # HRM cache (so we don't re-run diagnostic mid-call).
    # hrm_decision is the legacy prompt-facing label (e.g. "Defect").
    # hrm_decision_code is the production-facing standard enum value
    # (e.g. "DEFECT_CONFIRMED"). Keep both until prompts and workflows
    # fully migrate to the standard enum.
    hrm_consent: bool
    hrm_decision: Optional[str]
    hrm_decision_code: Optional[str]
    hrm_description: Optional[str]
    hrm_raw_code: Optional[str]
    hrm_technical_summary: Optional[str]

    # AS booking
    address: Optional[str]
    available_time: Optional[str]
    as_booking_confirmed: bool
    as_booking_details: Optional[dict]

    # Structured production views. These duplicate selected flat fields so
    # external integrations and storage can consume stable domain buckets
    # without changing the prompt-facing state contract.
    customer_profile: Optional[dict]
    diagnosis_state: Optional[dict]
    fulfillment_state: Optional[dict]
    external_results: Optional[dict]

    # Monitor scratch space
    recent_user_messages: List[str]
    sentiment_strikes: int
    sentiment_summary: Optional[str]
    pending_human_handoff_offer: bool

    # Terminal markers
    human_handoff_reason: Optional[str]
    human_handoff_payload: Optional[dict]
    final_outcome: Optional[str]  # "as_dispatch_booked" | "human_handoff" | "ended_by_user"
    session_persisted: bool

    # Production diagnostics
    audit_events: List[dict]


def message_content_as_text(message: BaseMessage) -> str:
    """Render BaseMessage.content as plain text regardless of list/dict form."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return " ".join(parts)
    return str(content)


def latest_user_text(state: CustomerServiceState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return message_content_as_text(message).strip()
    return ""


def format_recent_history(state: CustomerServiceState, last_n: int = 6) -> str:
    msgs = state.get("messages", [])
    if not msgs:
        return "(아직 대화 없음)"
    from langchain_core.messages import HumanMessage as _Human

    lines: list[str] = []
    for msg in msgs[-last_n:]:
        text = message_content_as_text(msg).strip()
        if not text:
            continue
        speaker = "고객" if isinstance(msg, _Human) else "상담원"
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines) if lines else "(아직 대화 없음)"


def derive_phase(state: CustomerServiceState) -> str:
    """Compute conversation phase from current slots/flags.

    Used only for prompt context, not enforced by routing.
    """
    if state.get("final_outcome"):
        return "closed"
    if state.get("as_booking_confirmed"):
        return "resolving"
    if state.get("hrm_decision"):
        return "resolving"
    if state.get("user_issue_desc"):
        return "diagnosing"
    if state.get("product_type") and state.get("model_name"):
        return "triage"
    return "greeting"


def has_open_offer(state: CustomerServiceState) -> bool:
    return bool(state.get("pending_human_handoff_offer"))


def state_snapshot_for_prompt(state: CustomerServiceState) -> dict[str, Any]:
    """Pick the fields we want the LLM to see in its system prompt."""
    return {
        "phase": derive_phase(state),
        "product_type": state.get("product_type"),
        "model_name": state.get("model_name"),
        "phone_number": state.get("phone_number"),
        "serial_number": state.get("serial_number"),
        "user_issue_desc": state.get("user_issue_desc"),
        "hrm_consent": bool(state.get("hrm_consent")),
        "hrm_decision": state.get("hrm_decision"),
        "hrm_decision_code": state.get("hrm_decision_code"),
        "hrm_description": state.get("hrm_description"),
        "symptom_category": state.get("symptom_category"),
        "symptom_confidence": state.get("symptom_confidence"),
        "symptom_clarification_count": int(
            state.get("symptom_clarification_count") or 0
        ),
        "address": state.get("address"),
        "available_time": state.get("available_time"),
        "as_booking_confirmed": bool(state.get("as_booking_confirmed")),
    }
