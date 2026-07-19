"""Build structured payloads for human handoff."""

from __future__ import annotations

from .state import CustomerServiceState


def build_handoff_payload(state: CustomerServiceState, reason: str) -> dict:
    return {
        "customer": {
            "product_type": state.get("product_type"),
            "model_name": state.get("model_name"),
            "phone_number": state.get("phone_number"),
            "serial_number": state.get("serial_number"),
            "address": state.get("address"),
            "available_time": state.get("available_time"),
        },
        "issue_summary": state.get("user_issue_desc"),
        "hrm": {
            "consent": bool(state.get("hrm_consent")),
            "decision": state.get("hrm_decision"),
            "decision_code": state.get("hrm_decision_code"),
            "description": state.get("hrm_description"),
            "raw_code": state.get("hrm_raw_code"),
        },
        "symptom": {
            "category": state.get("symptom_category"),
            "confidence": state.get("symptom_confidence"),
            "candidates": state.get("symptom_candidates"),
        },
        "as_dispatch": {
            "booking_confirmed": bool(state.get("as_booking_confirmed")),
            "booking_details": state.get("as_booking_details"),
        },
        "handoff_reason": reason,
        "recommended_next_action": "상담 이력을 확인한 뒤 고객에게 추가 설명 없이 다음 조치부터 이어가세요.",
    }
