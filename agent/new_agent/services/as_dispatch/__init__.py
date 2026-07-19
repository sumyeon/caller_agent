"""AS dispatch adapter selection."""

from __future__ import annotations

import importlib
import os
from functools import lru_cache
from typing import Protocol

from ...schemas import ASDispatchRequest, ASDispatchResult
from .fake import FakeASDispatchService


class ASDispatchService(Protocol):
    def book(self, request: ASDispatchRequest) -> ASDispatchResult: ...


@lru_cache(maxsize=1)
def get_as_dispatch_service() -> ASDispatchService:
    adapter_path = os.getenv("AI_CALL_AGENT_AS_DISPATCH_ADAPTER", "").strip()
    if adapter_path:
        module_name, _, attr = adapter_path.partition(":")
        if not module_name or not attr:
            raise ValueError("AI_CALL_AGENT_AS_DISPATCH_ADAPTER must be 'module:factory_or_object'.")
        module = importlib.import_module(module_name)
        target = getattr(module, attr)
        return target() if callable(target) else target

    provider = os.getenv("AI_CALL_AGENT_AS_DISPATCH_PROVIDER", "fake").strip().lower()
    if provider == "fake":
        return FakeASDispatchService()
    raise ValueError(f"Unsupported AS dispatch provider: {provider}")
