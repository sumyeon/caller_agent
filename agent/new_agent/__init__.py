"""Voice-oriented supervisor + specialist agent for appliance AS calls.

Pattern: a single conversational LLM (ReAct-style with tools) drives each
customer turn, wrapped by a lightweight Monitor node that handles
cross-cutting concerns (repetition detection, sentiment escalation,
pending human-handoff consent). Designed to minimize per-turn LLM calls
so the same code can later sit behind STT/TTS in a real phone call.

Public entry point: ``get_agent_executor()``.
"""

from __future__ import annotations

from .graph import get_agent_executor

__all__ = ["get_agent_executor"]
