"""Fake AS booking service for local demos."""

from __future__ import annotations

import uuid

from ...schemas import ASDispatchRequest, ASDispatchResult, ToolStatus


class FakeASDispatchService:
    def book(self, request: ASDispatchRequest) -> ASDispatchResult:
        missing: list[str] = []
        if not request.address:
            missing.append("주소")
        if not request.available_time:
            missing.append("방문 가능 시간")
        if not request.phone_number:
            missing.append("전화번호")
        if missing:
            return ASDispatchResult(
                status=ToolStatus.MISSING_FIELDS.value,
                message="필요한 정보가 부족합니다.",
                error_code="missing_fields",
                raw={"missing": missing},
                retryable=True,
            )

        return ASDispatchResult(
            status=ToolStatus.BOOKED.value,
            booking_id=f"BK-{uuid.uuid4().hex[:8].upper()}",
            address=request.address,
            available_time=request.available_time,
            phone_number=request.phone_number,
            product_type=request.product_type,
            model_name=request.model_name,
            message="AS 방문이 예약되었습니다.",
            raw={"provider": "fake"},
        )
