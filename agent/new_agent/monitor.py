"""Cross-cutting safety checks that run before the conversation LLM.

Two things we never trust the main LLM with:
1. Detecting that the customer is going in circles (repetition).
2. Detecting that the customer is upset enough that a human should take over.

Both are cheap first (regex / keyword), and only when those trigger do we
spend an extra LLM call to confirm. That keeps the per-turn cost close
to a single LLM invocation in the happy path, which is what voice needs.
"""

from __future__ import annotations

import json
import re
from typing import Optional

from langchain_core.messages import HumanMessage

from .config import (
    DISABLE_OLLAMA,
    REPETITION_THRESHOLD,
    REPETITION_WINDOW,
    SENTIMENT_STRIKE_THRESHOLD,
    build_ollama_chat_model,
    debug_log,
)
from .state import CustomerServiceState, format_recent_history, message_content_as_text


# Voice STT often produces these tokens when the customer is venting.
# Keep small and obvious; this is a cheap pre-filter, not a final verdict.
_HARSH_KEYWORDS: tuple[str, ...] = (
    "짜증", "화나", "열받", "어이없", "황당", "최악", "엉터리", "쓰레기",
    "ㅅㅂ", "씨발", "ㅈ같", "ㄱㅅㄲ", "개같", "바보", "장난",
    "환불해", "환불하라", "왜 안", "그게 답이야",
    "stupid", "fuck", "shit", "wtf",
)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def push_recent_message(state: CustomerServiceState, text: str) -> list[str]:
    """Push the normalized text into the rolling window used for repetition."""
    recent = list(state.get("recent_user_messages") or [])
    normalized = normalize_text(text)
    if normalized:
        recent.append(normalized)
    return recent[-REPETITION_WINDOW:]


def exact_repeat_count(window: list[str]) -> int:
    """Largest count of any exact-match string in the window."""
    counts: dict[str, int] = {}
    for item in window:
        if not item:
            continue
        counts[item] = counts.get(item, 0) + 1
    return max(counts.values(), default=0)


def has_harsh_keywords(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    return any(kw.lower() in lowered for kw in _HARSH_KEYWORDS)


# ---------------------------------------------------------------------------
# LLM-backed helpers (called sparingly)
# ---------------------------------------------------------------------------


def _extract_json_object(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("LLM response did not contain a JSON object.")
    return json.loads(text[start : end + 1])


def _call_llm_for_json(prompt: str) -> dict:
    if DISABLE_OLLAMA:
        return {}
    try:
        llm = build_ollama_chat_model()
        response = llm.invoke([HumanMessage(content=prompt)])
        content = message_content_as_text(response)
        return _extract_json_object(content)
    except Exception as exc:  # noqa: BLE001 - monitor failures should degrade gracefully
        debug_log(f"Monitor LLM call failed: {exc}")
        return {}


def llm_repetition_check(window: list[str]) -> bool:
    """Ask the LLM if recent utterances are essentially repeating, even paraphrased."""
    if len([m for m in window if m]) < REPETITION_THRESHOLD:
        return False
    history = "\n".join(f"{idx + 1}. {m}" for idx, m in enumerate(window) if m)
    payload = _call_llm_for_json(
        f"""
        아래는 한 고객의 최근 발화입니다. 표현은 달라도 본질적으로 동일한 요청이나 불만이
        {REPETITION_THRESHOLD}회 이상 반복되고 있는지 판단하세요.

        발화 목록:
        {history}

        반드시 JSON 형식으로만 답하세요.
        형식: {{"repeated": true 또는 false, "reason": "짧은 사유"}}
        """.strip()
    )
    return bool(payload.get("repeated", False))


def analyze_sentiment(state: CustomerServiceState) -> dict:
    """Run a richer sentiment check using the recent dialogue context."""
    history = format_recent_history(state, last_n=8)
    payload = _call_llm_for_json(
        f"""
        다음 가전제품 AS 상담 대화에서 고객의 현재 감정과 만족도를 평가하세요.

        대화:
        {history}

        반드시 JSON 형식으로만 답하세요.
        형식: {{"negative": true 또는 false, "severity": "low|medium|high", "summary": "한 문장 요약"}}
        """.strip()
    )
    return {
        "negative": bool(payload.get("negative", False)),
        "severity": str(payload.get("severity") or "low").lower(),
        "summary": str(payload.get("summary") or ""),
    }


def classify_handoff_consent(text: str) -> Optional[bool]:
    """Map a free-form reply to yes/no/unknown w.r.t. our last handoff offer."""
    stripped = text.strip()
    if not stripped:
        return None
    payload = _call_llm_for_json(
        f"""
        다음 고객 발화가 직전 상담원의 "사람 상담원 연결을 원하시나요?" 질문에 대해
        명확히 긍정(yes), 명확히 부정(no), 그 외(unknown) 중 어느 것인지 판단하세요.

        반드시 JSON 형식으로만 답하세요.
        형식: {{"answer": "yes" 또는 "no" 또는 "unknown"}}
        고객 발화: {stripped}
        """.strip()
    )
    answer = str(payload.get("answer") or "unknown").lower()
    if answer == "yes":
        return True
    if answer == "no":
        return False
    return None


# ---------------------------------------------------------------------------
# Monitor decisions
# ---------------------------------------------------------------------------


class MonitorDecision:
    """Tagged decision produced by the monitor for the graph router.

    Possible kinds:
      - "continue":   proceed to the conversation node, with updates applied.
      - "force_handoff": divert to human_handoff (e.g. repetition limit).
      - "ask_confirm_handoff": send a yes/no offer message and end the turn.
      - "finalize": session already terminal; go to finalize.
    """

    __slots__ = ("kind", "updates", "reply_text", "handoff_reason")

    def __init__(
        self,
        kind: str,
        updates: Optional[dict] = None,
        reply_text: Optional[str] = None,
        handoff_reason: Optional[str] = None,
    ) -> None:
        self.kind = kind
        self.updates = updates or {}
        self.reply_text = reply_text
        self.handoff_reason = handoff_reason
