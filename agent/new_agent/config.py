"""Configuration knobs and the Ollama chat model factory.

Everything that may need to change between environments (model name,
Ollama URL, debug flag, thresholds) is centralized here so the rest of
the package stays purely about behavior.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


DEFAULT_OLLAMA_MODEL = os.getenv("AI_CALL_AGENT_OLLAMA_MODEL", "gemma4:31b")
OLLAMA_BASE_URL = os.getenv(
    "AI_CALL_AGENT_OLLAMA_BASE_URL", "http://10.88.167.121:11434"
)

DEBUG_MODE = os.getenv("AI_CALL_AGENT_DEBUG_MODE", "0") == "1"
DISABLE_OLLAMA = os.getenv("AI_CALL_AGENT_DISABLE_OLLAMA", "0") == "1"
DISABLE_RAG = os.getenv("AI_CALL_AGENT_DISABLE_RAG", "0") == "1"

REPETITION_THRESHOLD = int(os.getenv("AI_CALL_AGENT_REPETITION_THRESHOLD", "3"))
REPETITION_WINDOW = int(os.getenv("AI_CALL_AGENT_REPETITION_WINDOW", "6"))
SENTIMENT_STRIKE_THRESHOLD = int(
    os.getenv("AI_CALL_AGENT_SENTIMENT_STRIKE_THRESHOLD", "2")
)

# Symptom clarification (HRM=NotEnough path).
# Confidence at or above the threshold means the symptom catalog match is
# trustworthy enough to act on directly. Below it, the agent may ask up
# to MAX_SYMPTOM_CLARIFICATION additional follow-up questions before
# handing off to a human.
SYMPTOM_CONFIDENCE_THRESHOLD = float(
    os.getenv("AI_CALL_AGENT_SYMPTOM_CONFIDENCE_THRESHOLD", "0.7")
)
MAX_SYMPTOM_CLARIFICATION = int(
    os.getenv("AI_CALL_AGENT_MAX_SYMPTOM_CLARIFICATION", "2")
)

# Cap how many tool-call rounds the conversation node will perform in a
# single turn. Voice users notice when a turn lags, so we bound this hard.
MAX_TOOL_ROUNDS_PER_TURN = int(os.getenv("AI_CALL_AGENT_MAX_TOOL_ROUNDS", "4"))

SESSIONS_DIR = Path(__file__).resolve().parent.parent / "data" / "sessions"


def debug_log(msg: str) -> None:
    if DEBUG_MODE:
        print(f"[DEBUG new_agent] {msg}", file=sys.stderr)


def build_ollama_chat_model(temperature: float = 0):
    """Construct the Ollama chat model used everywhere in this package."""
    from langchain_ollama.chat_models import ChatOllama

    return ChatOllama(
        model=DEFAULT_OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
    )
