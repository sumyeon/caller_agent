"""Deterministic-friendly fake HRM service for local tests and demos."""

from __future__ import annotations

import os
import random

from ...schemas import HRMDecision, HRMRequest, HRMResult, ToolStatus

_HRM_MESSAGES = {
    HRMDecision.DEVICE_UNREACHABLE: "원격 진단을 수행할 수 없는 상태입니다.",
    HRMDecision.NORMAL: "원격 진단 결과 이상이 발견되지 않았습니다.",
    HRMDecision.UNSUPPORTED_MODEL: "이 제품 또는 모델은 원격 진단을 지원하지 않습니다.",
    HRMDecision.INSUFFICIENT_DATA: "원격 진단 데이터가 부족하여 결론을 내리기 어렵습니다.",
    HRMDecision.DEFECT_CONFIRMED: "원격 진단 결과 부품 고장이 확인되어 AS 방문이 필요합니다.",
    HRMDecision.AUTH_FAILED: "원격 진단 인증에 실패했습니다.",
    HRMDecision.TIMEOUT: "원격 진단 응답 시간이 초과되었습니다.",
    HRMDecision.SYSTEM_ERROR: "원격 진단 시스템 오류가 발생했습니다.",
}


class FakeHRMService:
    def check(self, request: HRMRequest) -> HRMResult:
        if not request.phone_number and not request.serial_number:
            return HRMResult(
                status=ToolStatus.MISSING_IDENTIFIER.value,
                message="전화번호 또는 시리얼 번호가 필요합니다.",
                retryable=True,
            )

        forced = os.getenv("AI_CALL_AGENT_FAKE_HRM_DECISION", "").strip()
        if forced:
            decision = HRMDecision(forced)
        else:
            decision = random.choice(
                [
                    HRMDecision.DEVICE_UNREACHABLE,
                    HRMDecision.NORMAL,
                    HRMDecision.UNSUPPORTED_MODEL,
                    HRMDecision.INSUFFICIENT_DATA,
                    HRMDecision.DEFECT_CONFIRMED,
                ]
            )

        return HRMResult(
            status=ToolStatus.OK.value,
            decision=decision,
            customer_message=_HRM_MESSAGES[decision],
            technical_summary=f"fake_hrm decision={decision.value}",
            phone_used=request.phone_number,
            serial_used=(request.serial_number or "").upper() or None,
            raw_code=decision.value,
            raw={"provider": "fake"},
        )
