"""HRM adapter selection."""

from __future__ import annotations

import importlib
import os
from functools import lru_cache
from typing import Protocol

from ...schemas import HRMRequest, HRMResult
from .fake import FakeHRMService


class HRMService(Protocol):
    def check(self, request: HRMRequest) -> HRMResult: ...


@lru_cache(maxsize=1)
def get_hrm_service() -> HRMService:
    adapter_path = os.getenv("AI_CALL_AGENT_HRM_ADAPTER", "").strip()
    if adapter_path:
        module_name, _, attr = adapter_path.partition(":")
        if not module_name or not attr:
            raise ValueError("AI_CALL_AGENT_HRM_ADAPTER must be 'module:factory_or_object'.")
        module = importlib.import_module(module_name)
        target = getattr(module, attr)
        return target() if callable(target) else target

    provider = os.getenv("AI_CALL_AGENT_HRM_PROVIDER", "fake").strip().lower()
    if provider == "fake":
        return FakeHRMService()
    raise ValueError(f"Unsupported HRM provider: {provider}")
