"""Pydantic schemas shared by tools and service adapters."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class ToolStatus(str, Enum):
    OK = "ok"
    DISABLED = "disabled"
    MISSING_IDENTIFIER = "missing_identifier"
    MISSING_FIELDS = "missing_fields"
    MANUAL_NOT_AVAILABLE = "manual_not_available"
    NOT_FOUND = "not_found"
    UNAVAILABLE = "unavailable"
    ERROR = "error"
    BOOKED = "booked"
    HANDOFF_REQUESTED = "handoff_requested"


class HRMDecision(str, Enum):
    DEFECT_CONFIRMED = "DEFECT_CONFIRMED"
    NORMAL = "NORMAL"
    UNSUPPORTED_MODEL = "UNSUPPORTED_MODEL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    DEVICE_UNREACHABLE = "DEVICE_UNREACHABLE"
    AUTH_FAILED = "AUTH_FAILED"
    TIMEOUT = "TIMEOUT"
    SYSTEM_ERROR = "SYSTEM_ERROR"


LEGACY_HRM_DECISION_MAP: dict[HRMDecision, str] = {
    HRMDecision.DEFECT_CONFIRMED: "Defect",
    HRMDecision.NORMAL: "NoDefect/Normal",
    HRMDecision.UNSUPPORTED_MODEL: "Unsupported",
    HRMDecision.INSUFFICIENT_DATA: "NotEnough",
    HRMDecision.DEVICE_UNREACHABLE: "check_NA",
    HRMDecision.AUTH_FAILED: "check_NA",
    HRMDecision.TIMEOUT: "check_NA",
    HRMDecision.SYSTEM_ERROR: "check_NA",
}


class AgentBaseModel(BaseModel):
    """Base model with one JSON-dict method that works on Pydantic v1/v2."""

    def to_json_dict(self) -> dict[str, Any]:
        if hasattr(self, "model_dump"):
            return self.model_dump(mode="json", exclude_none=True)
        return self.dict(exclude_none=True)


class ToolResult(AgentBaseModel):
    status: str
    message: Optional[str] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    retryable: bool = False
    raw: Optional[dict[str, Any]] = None


class ManualSearchResult(ToolResult):
    manual: str = ""
    product_type: Optional[str] = None
    manual_file: Optional[str] = None


class HRMRequest(AgentBaseModel):
    phone_number: Optional[str] = None
    serial_number: Optional[str] = None
    product_type: Optional[str] = None
    model_name: Optional[str] = None
    consent: bool = True
    timeout_seconds: float = Field(default=5.0, gt=0)


class HRMResult(ToolResult):
    decision: Optional[HRMDecision] = None
    customer_message: Optional[str] = None
    technical_summary: Optional[str] = None
    phone_used: Optional[str] = None
    serial_used: Optional[str] = None
    raw_code: Optional[str] = None

    def to_tool_payload(self) -> dict[str, Any]:
        payload = self.to_json_dict()
        if self.decision:
            decision = HRMDecision(payload["decision"])
            payload["hrm_decision"] = LEGACY_HRM_DECISION_MAP[decision]
            payload["hrm_decision_code"] = decision.value
        if self.customer_message:
            payload["hrm_description"] = self.customer_message
        return payload


class ASDispatchRequest(AgentBaseModel):
    address: str
    available_time: str
    phone_number: str
    product_type: Optional[str] = None
    model_name: Optional[str] = None


class ASDispatchResult(ToolResult):
    booking_id: Optional[str] = None
    address: Optional[str] = None
    available_time: Optional[str] = None
    phone_number: Optional[str] = None
    product_type: Optional[str] = None
    model_name: Optional[str] = None
    missing: Optional[list[str]] = None


class SymptomClassificationResult(ToolResult):
    symptom_id: Optional[str] = None
    label: Optional[str] = None
    description: Optional[str] = None
    solution: Optional[str] = None
    needs_as: Optional[bool] = None
    confidence: Optional[float] = None
    threshold: Optional[float] = None
    candidates: Optional[list[str]] = None
    candidate_details: Optional[list[dict[str, Any]]] = None
    reason: Optional[str] = None


class HumanHandoffResult(ToolResult):
    reason: str


class CustomerInfoUpdateResult(ToolResult):
    recorded: dict[str, Any] = Field(default_factory=dict)


class ToolPolicyDecision(AgentBaseModel):
    allowed: bool
    status: str
    message: str
    reason_code: str
    retryable: bool = False
