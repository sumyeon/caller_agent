"""Code-level guardrails for LLM tool calls."""

from __future__ import annotations

from typing import Any

from .schemas import ToolPolicyDecision, ToolStatus
from .state import CustomerServiceState


_ALLOWED_AFTER_FINAL = {"transfer_to_human"}


def _merged_value(state: CustomerServiceState, updates: dict[str, Any], key: str):
    return updates.get(key) or state.get(key)


def validate_tool_call(
    tool_name: str,
    tool_args: dict[str, Any],
    state: CustomerServiceState,
    pending_updates: dict[str, Any],
) -> ToolPolicyDecision:
    if state.get("final_outcome") and tool_name not in _ALLOWED_AFTER_FINAL:
        return ToolPolicyDecision(
            allowed=False,
            status=ToolStatus.ERROR.value,
            reason_code="session_already_final",
            message="이미 종료된 상담에서는 추가 업무 도구를 실행할 수 없습니다.",
        )

    if tool_name == "execute_hrm_check":
        if _merged_value(state, pending_updates, "hrm_decision"):
            return ToolPolicyDecision(
                allowed=False,
                status="already_checked",
                reason_code="hrm_already_checked",
                message="HRM은 이미 실행되었습니다. 기존 진단 결과를 사용하세요.",
            )
        if not (tool_args.get("phone_number") or tool_args.get("serial_number") or state.get("phone_number") or state.get("serial_number")):
            return ToolPolicyDecision(
                allowed=False,
                status=ToolStatus.MISSING_IDENTIFIER.value,
                reason_code="missing_hrm_identifier",
                message="HRM 실행 전 전화번호 또는 시리얼 번호가 필요합니다.",
                retryable=True,
            )

    if tool_name == "request_as_dispatch":
        missing: list[str] = []
        for key, label in (("address", "주소"), ("available_time", "방문 가능 시간"), ("phone_number", "전화번호")):
            if not (tool_args.get(key) or state.get(key) or pending_updates.get(key)):
                missing.append(label)
        if missing:
            return ToolPolicyDecision(
                allowed=False,
                status=ToolStatus.MISSING_FIELDS.value,
                reason_code="missing_as_dispatch_fields",
                message="AS 접수 전 필요한 정보가 부족합니다: " + ", ".join(missing),
                retryable=True,
            )

    return ToolPolicyDecision(
        allowed=True,
        status=ToolStatus.OK.value,
        reason_code="allowed",
        message="allowed",
    )
