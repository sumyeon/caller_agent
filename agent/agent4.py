"""Hand-off based multi-agent customer service workflow (agent4).

Pipeline (per user turn):

    START -> pre_router -> <active_agent> -> ... -> END

Agents
------
simple_consult  - General consultation + manual RAG. Entry agent.
                  Hands off to hrm_check on suspected defect.
hrm_check       - Collects consent + identifier (phone / serial),
                  runs HRM stub, hands off to as_dispatch (Defect) or
                  defect_consult (anything else).
defect_consult  - Symptom clarification. Either provides a self-help
                  guide and ends, or hands off to as_dispatch when AS
                  is required with sufficient confidence.
as_dispatch     - Collects address / time / phone, books AS engineer
                  via stub, ends.
human_handoff   - Transfers to a human agent and ends.

Cross-cutting checks done in `pre_router`:

* repetition: normalized text match first, then optional LLM semantic
  check. 3 repeats anywhere in the recent window -> human_handoff.
* sentiment: heuristic keyword scan every turn. When a handoff target
  is being chosen, an LLM-based sentiment analysis runs and may divert
  to human_handoff.

Session persistence
-------------------
On reaching `finalize_node` the entire state (customer info, HRM,
defect, AS dispatch, transcript) is dumped to
``agent/data/sessions/{session_id}.json``.

External interface
------------------
``get_agent_executor()`` returns the compiled graph. It accepts the
same ``{"messages": [...]}`` shape ``agent.main.py`` already uses, so
swapping ``agent2`` -> ``agent4`` in the import is enough.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, List, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command

from .symptom_catalog import (
    START_WORDS,
    SYMPTOM_CATALOG,
    SymptomDefinition,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_OLLAMA_MODEL = os.getenv("AI_CALL_AGENT_OLLAMA_MODEL", "gemma4:31b") # "gemma4:e4b"
OLLAMA_BASE_URL = os.getenv(
    "AI_CALL_AGENT_OLLAMA_BASE_URL", "http://10.88.167.121:11434"
)

DEBUG_MODE = os.getenv("AI_CALL_AGENT_DEBUG_MODE", "0") == "1"
DISABLE_OLLAMA = os.getenv("AI_CALL_AGENT_DISABLE_OLLAMA", "0") == "1"

SYMPTOM_CONFIDENCE_THRESHOLD = float(
    os.getenv("AI_CALL_AGENT_SYMPTOM_CONFIDENCE_THRESHOLD", "0.85")
)
MAX_SYMPTOM_CLARIFICATION_QUESTIONS = int(
    os.getenv("AI_CALL_AGENT_MAX_SYMPTOM_CLARIFICATION_QUESTIONS", "4")
)

REPETITION_THRESHOLD = int(os.getenv("AI_CALL_AGENT_REPETITION_THRESHOLD", "3"))
REPETITION_WINDOW = int(os.getenv("AI_CALL_AGENT_REPETITION_WINDOW", "6"))
SENTIMENT_STRIKE_THRESHOLD = int(
    os.getenv("AI_CALL_AGENT_SENTIMENT_STRIKE_THRESHOLD", "2")
)

HRM_DECISIONS: tuple[str, ...] = (
    "check_NA",
    "NoDefect/Normal",
    "Unsupported",
    "NotEnough",
    "Defect",
)

SESSIONS_DIR = Path(__file__).resolve().parent / "data" / "sessions"

# Voice STT style harsh tokens. Cheap pre-filter that flags a turn for
# the more expensive LLM sentiment analysis. Keep small and obvious.
HARSH_KEYWORDS: tuple[str, ...] = (
    "짜증", "화나", "열받", "어이없", "황당", "최악", "엉터리", "쓰레기",
    "ㅅㅂ", "씨발", "ㅈ같", "ㄱㅅㄲ", "개같", "바보", "장난", "답답", 
    "환불해", "환불하라", "왜 안", "그게 답이야",
    "stupid", "fuck", "shit", "wtf",
)

VALID_AGENTS: tuple[str, ...] = (
    "simple_consult",
    "hrm_check",
    "defect_consult",
    "as_dispatch",
    "human_handoff",
)


def _debug_log(msg: str) -> None:
    if DEBUG_MODE:
        print(f"[DEBUG agent4] {msg}", file=sys.stderr)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class CustomerServiceState(TypedDict, total=False):
    """Shared state across all agent nodes.

    `total=False` because main.py starts a session with just
    ``{"messages": []}``. Missing fields are treated as defaults by
    helper accessors below.
    """

    messages: Annotated[List[BaseMessage], add_messages]
    session_id: Optional[str]
    active_agent: str

    product_type: Optional[str]
    model_name: Optional[str]
    phone_number: Optional[str]
    serial_number: Optional[str]

    address: Optional[str]
    available_time: Optional[str]

    hrm_consent: bool
    hrm_decision: Optional[str]
    hrm_description: Optional[str]

    user_issue_desc: Optional[str]
    symptom_category: Optional[str]
    symptom_confidence: Optional[float]
    symptom_candidates: Optional[List[str]]
    symptom_clarification_count: int

    as_booking_confirmed: bool
    as_booking_details: Optional[dict]

    recent_user_messages: List[str]
    sentiment_strikes: int
    sentiment_summary: Optional[str]
    pending_human_handoff_offer: bool

    human_handoff_reason: Optional[str]
    final_outcome: Optional[str]
    session_persisted: bool


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------


def build_ollama_chat_model(model: str = DEFAULT_OLLAMA_MODEL, temperature: float = 0):
    from langchain_ollama.chat_models import ChatOllama

    return ChatOllama(model=model, base_url=OLLAMA_BASE_URL, temperature=temperature)


def _message_content_as_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return " ".join(parts)
    return str(content)


# 마지막 HumanMessage text를 return. 없으면 ""
def _latest_user_text(state: CustomerServiceState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return _message_content_as_text(message).strip()
    return ""

# "(아직 대화 없음)"
#     or
# 최근 6개 대화 내용을 다음 형식으로 리턴 ["고객":"대화", "상담원":"대화", ...]
def _format_recent_history(state: CustomerServiceState, last_n: int = 6) -> str:
    msgs = state.get("messages", [])
    if not msgs:
        return "(아직 대화 없음)"
    lines: list[str] = []
    for msg in msgs[-last_n:]:
        text = _message_content_as_text(msg).strip()
        if not text:
            continue
        speaker = "고객" if isinstance(msg, HumanMessage) else "상담원"
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines) if lines else "(아직 대화 없음)"

# 대화, strip + lower
def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    return cleaned

# 앞/뒤 제끼고 "{ ...... }" 형태 string만 return, 없으면 ValueError (exception) 발생
def _extract_json_object(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("LLM response did not contain a JSON object.")
    return json.loads(text[start : end + 1])


# system prompt 없이 주어진 내용을 HumanMessage로 LLM 전달
def _call_llm_for_json(prompt: str) -> dict:
    """Invoke the LLM and parse a JSON object from its reply.

    Returns an empty dict on any failure so callers can fall back to
    heuristics without crashing the conversation.
    """
    if DISABLE_OLLAMA:
        _debug_log("Ollama disabled via AI_CALL_AGENT_DISABLE_OLLAMA")
        return {}
    try:
        _debug_log(f"LLM Prompt:\n{prompt}")
        llm = build_ollama_chat_model()
        response = llm.invoke([HumanMessage(content=prompt)])
        content = _message_content_as_text(response)
        _debug_log(f"LLM Response:\n{content}")
        return _extract_json_object(content)
    except Exception as exc:  # noqa: BLE001 - we want a soft fallback
        _debug_log(f"LLM call failed: {exc}")
        return {}


def _empathetic_wrap(user_text: str, base_message: str) -> str:
    """Soften ``base_message`` with a short empathy preamble."""
    stripped_user = user_text.strip()
    if not stripped_user or stripped_user in START_WORDS:
        return base_message
    payload = _call_llm_for_json(
        f"""
        당신은 친절한 가전제품 AS 상담원입니다.
        고객의 마지막 발화에 짧게 호응한 뒤, 아래 '전달할 내용'을 자연스러운 한 문단으로 이어 작성하세요.
        고객 마지막 발화: {stripped_user}
        전달할 내용: {base_message}
        반드시 JSON 형식으로만 답하세요.
        형식: {{"response": "자연스러운 최종 메시지"}}
        """.strip()
    )
    return payload.get("response") or base_message


# ---------------------------------------------------------------------------
# Symptom catalog helpers (mirrors agent.py logic, but standalone)
# ---------------------------------------------------------------------------


def _symptoms_for(product_type: Optional[str]) -> list[SymptomDefinition]:
    if product_type and product_type in SYMPTOM_CATALOG:
        return SYMPTOM_CATALOG[product_type]
    return []


def _symptom_by_id(
    product_type: Optional[str], symptom_id: Optional[str]
) -> Optional[SymptomDefinition]:
    if not symptom_id:
        return None
    for symptom in _symptoms_for(product_type):
        if symptom["id"] == symptom_id:
            return symptom
    return None


def _valid_symptom_ids(product_type: Optional[str]) -> set[str]:
    return {symptom["id"] for symptom in _symptoms_for(product_type)}


def _format_symptom_options(
    product_type: Optional[str], candidates: Optional[list[str]] = None
) -> str:
    symptoms = _symptoms_for(product_type)
    if candidates:
        candidate_set = set(candidates)
        filtered = [s for s in symptoms if s["id"] in candidate_set]
        if filtered:
            symptoms = filtered
    return "\n".join(
        f"{idx}. {s['label']} - {s['description']}"
        for idx, s in enumerate(symptoms, 1)
    )


def _classify_symptom(
    product_type: str,
    model_name: str,
    user_issue_desc: str,
    candidate_ids: Optional[list[str]] = None,
) -> dict:
    """Ask the LLM to classify the customer's issue into a symptom id."""
    symptoms = _symptoms_for(product_type)
    if candidate_ids:
        candidate_set = set(candidate_ids)
        scoped = [s for s in symptoms if s["id"] in candidate_set]
        if scoped:
            symptoms = scoped

    symptoms_text = "\n".join(
        f"- id: {s['id']}\n  label: {s['label']}\n  description: {s['description']}"
        for s in symptoms
    )
    prompt = f"""
        가전제품 AS 상담 증상 분류기입니다.
        고객 누적 설명을 아래 상담 가능한 증상 id 중 하나로 분류하세요.
        증상이 모호하면 symptom_id는 null로 두고 confidence를 낮게 주세요.
        후속 질문을 위해 candidates에 상위 2~3개 id를 넣으세요.

        제품: {product_type}
        모델명: {model_name}
        고객 누적 설명:
        {user_issue_desc}

        상담 가능한 증상:
        {symptoms_text}

        반드시 JSON 객체만 반환하세요.
        형식:
        {{
          "symptom_id": "위 목록의 id 또는 null",
          "confidence": 0.0~1.0 사이 숫자,
          "candidates": ["가능성 높은 id 최대 3개"],
          "reason": "짧은 한국어 사유"
        }}
        """.strip()
    payload = _call_llm_for_json(prompt)

    valid_ids = _valid_symptom_ids(product_type)
    symptom_id = payload.get("symptom_id")
    if symptom_id not in valid_ids:
        symptom_id = None

    raw_conf = payload.get("confidence", 0)
    try:
        confidence = float(raw_conf)
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence > 1:
        confidence /= 100.0
    confidence = max(0.0, min(confidence, 1.0))

    candidates = payload.get("candidates") or []
    if not isinstance(candidates, list):
        candidates = []
    candidates = [c for c in candidates if c in valid_ids]
    if symptom_id and symptom_id not in candidates:
        candidates = [symptom_id, *candidates]
    candidates = list(dict.fromkeys(candidates))[:3]

    return {
        "symptom_id": symptom_id,
        "confidence": confidence,
        "candidates": candidates,
        "reason": str(payload.get("reason") or ""),
    }


def _generate_symptom_followup(
    product_type: str,
    candidate_ids: list[str],
    reason: str,
) -> str:
    """Produce a follow-up question that disambiguates remaining candidates."""
    options_block = _format_symptom_options(product_type, candidate_ids)
    payload = _call_llm_for_json(
        f"""
        가전제품 AS 상담원으로서, 다음 후보 증상을 설명하고 이 중 어떤 증상인지를
        구분할 수 있는 후속 질문을 만들어 주세요. 

        제품: {product_type}
        분류 어려움 사유: {reason or '설명 부족'}

        후보 증상:
        {options_block}

        반드시 JSON 형식으로만 답하세요.
        형식: {{"question": "후보 증상 설명과 고객에게 선택을 물어보는 질문"}}
        """.strip()
    )
    question = (payload.get("question") or "").strip()
    if not question:
        question = f"아래 후보 중 어떤 상황에 가장 가까우신가요?\n{options_block}"
    return f"{question}"  # f"{question}\n{options_block}"


# ---------------------------------------------------------------------------
# Repetition + sentiment helpers
# ---------------------------------------------------------------------------


def _count_repetition_in_window(window: list[str]) -> int:
    """Largest exact-match count of any single normalized string in window."""
    if not window:
        return 0
    counts: dict[str, int] = {}
    for item in window:
        if not item:
            continue
        counts[item] = counts.get(item, 0) + 1
    return max(counts.values(), default=0)


def _llm_repetition_check(window: list[str]) -> bool:
    """Ask the LLM whether the recent user turns essentially repeat the same content."""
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


def _has_harsh_keywords(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    return any(kw.lower() in lowered for kw in HARSH_KEYWORDS)


def _analyze_sentiment(state: CustomerServiceState) -> dict:
    """Deeper LLM sentiment analysis; called at handoff checkpoints."""
    history = _format_recent_history(state, last_n=8)
    payload = _call_llm_for_json(
        f"""
        다음 가전제품 AS 상담 대화에서 고객의 현재 감정과 만족도를 평가하세요.

        대화:
        {history}

        반드시 JSON 형식으로만 답하세요.
        형식:
        {{
          "negative": true 또는 false,
          "severity": "low" 또는 "medium" 또는 "high",
          "summary": "고객 감정 요약 한 문장"
        }}
        """.strip()
    )
    return {
        "negative": bool(payload.get("negative", False)),
        "severity": str(payload.get("severity") or "low").lower(),
        "summary": str(payload.get("summary") or ""),
    }


# ---------------------------------------------------------------------------
# Tools / stubs
# ---------------------------------------------------------------------------


def _hrm_stub_decision_weights() -> list[float]:
    """Weight vector for the 5 HRM decisions; env-override for tuning."""
    env = os.getenv("AI_CALL_AGENT_HRM_STUB_WEIGHTS")
    if not env:
        return [1.0] * len(HRM_DECISIONS)
    try:
        parts = [float(p) for p in env.split(",")]
    except ValueError:
        _debug_log(f"Invalid AI_CALL_AGENT_HRM_STUB_WEIGHTS={env}; using equal weights.")
        return [1.0] * len(HRM_DECISIONS)
    if len(parts) != len(HRM_DECISIONS):
        _debug_log(
            f"HRM weights length mismatch (need {len(HRM_DECISIONS)}); using equal weights."
        )
        return [1.0] * len(HRM_DECISIONS)
    return parts


_HRM_DESCRIPTIONS = {
    "check_NA": "원격 진단을 수행할 수 없는 상태입니다 (네트워크 또는 디바이스 응답 없음).",
    "NoDefect/Normal": "원격 진단 결과 이상이 발견되지 않았습니다.",
    "Unsupported": "이 제품 또는 모델은 원격 진단을 지원하지 않습니다.",
    "NotEnough": "원격 진단 데이터가 부족하여 결론을 내리기 어렵습니다.",
    "Defect": "원격 진단 결과 부품 고장이 확인되어 AS 방문이 필요합니다.",
}


def _execute_hrm_check_stub(
    phone_number: Optional[str],
    serial_number: Optional[str],
    product_type: Optional[str],
    model_name: Optional[str],
) -> dict:
    """Stub for the external HRM diagnostic service.

    Replace with real HRM API call later; signature is what callers rely on.
    """
    _debug_log(
        "HRM stub called: "
        f"phone={phone_number}, serial={serial_number}, "
        f"product={product_type}, model={model_name}"
    )
    weights = _hrm_stub_decision_weights()
    decision = random.choices(list(HRM_DECISIONS), weights=weights, k=1)[0]
    return {
        "HRM_decision": decision,
        "HRM_description": _HRM_DESCRIPTIONS[decision],
    }


def _check_as_booking_stub(
    address: Optional[str],
    available_time: Optional[str],
    phone_number: Optional[str],
) -> dict:
    """Stub for AS dispatch availability / booking."""
    _debug_log(
        f"AS booking stub called: address={address}, time={available_time}, phone={phone_number}"
    )
    if not address or not available_time or not phone_number:
        return {
            "available": False,
            "reason": "주소/시간/전화번호 중 누락된 정보가 있습니다.",
        }
    return {
        "available": True,
        "booking_id": f"BK-{uuid.uuid4().hex[:8].upper()}",
        "address": address,
        "available_time": available_time,
    }


# ---------------------------------------------------------------------------
# RAG (manual search)
# ---------------------------------------------------------------------------

# Map product_type -> manual file name. Currently only the robot cleaner
# manual is available; the rest fall back to it.
_PRODUCT_MANUAL_FILES: dict[str, str] = {
    "로봇청소기": "robot_cleaner_manual.pdf",
}
_DEFAULT_MANUAL_FILE = "robot_cleaner_manual.pdf"


@lru_cache(maxsize=4)
def _get_retriever_for(manual_file: str):
    from .retriever import setup_retriever

    pdf_path = Path(__file__).resolve().parent / "data" / manual_file
    return setup_retriever(str(pdf_path))


def _search_manual(query: str, product_type: Optional[str]) -> str:
    """Look up the product manual via RAG. Returns plain-text context or ''."""
    if os.getenv("AI_CALL_AGENT_DISABLE_RAG", "0") == "1":
        return ""
    manual_file = _PRODUCT_MANUAL_FILES.get(product_type or "", _DEFAULT_MANUAL_FILE)
    try:
        retriever = _get_retriever_for(manual_file)
    except Exception as exc:  # noqa: BLE001 - retriever wiring is environment-specific
        _debug_log(f"Retriever unavailable: {exc}")
        return ""
    try:
        docs = retriever.invoke(query)
    except Exception as exc:  # noqa: BLE001
        _debug_log(f"Retriever invoke failed: {exc}")
        return ""
    if not docs:
        return ""
    chunks: list[str] = []
    for doc in docs:
        page = doc.metadata.get("page", "?")
        if isinstance(page, int):
            page += 1
        content = doc.page_content.replace("\n", " ").strip()
        chunks.append(f"[매뉴얼 p.{page}] {content}")
    return "\n\n".join(chunks)


# ---------------------------------------------------------------------------
# Session persistence
# ---------------------------------------------------------------------------


def _serialize_messages(messages: list[BaseMessage]) -> list[dict]:
    out: list[dict] = []
    for msg in messages:
        out.append(
            {
                "type": type(msg).__name__,
                "content": _message_content_as_text(msg),
            }
        )
    return out


def _save_session(state: CustomerServiceState) -> None:
    if state.get("session_persisted"):
        return
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    session_id = state.get("session_id") or f"unknown-{uuid.uuid4().hex[:8]}"
    path = SESSIONS_DIR / f"{session_id}.json"
    record = {
        "session_id": session_id,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "final_outcome": state.get("final_outcome"),
        "active_agent": state.get("active_agent"),
        "human_handoff_reason": state.get("human_handoff_reason"),
        "sentiment_summary": state.get("sentiment_summary"),
        "customer_info": {
            "product_type": state.get("product_type"),
            "model_name": state.get("model_name"),
            "phone_number": state.get("phone_number"),
            "serial_number": state.get("serial_number"),
            "address": state.get("address"),
            "available_time": state.get("available_time"),
        },
        "hrm": {
            "consent": bool(state.get("hrm_consent")),
            "decision": state.get("hrm_decision"),
            "description": state.get("hrm_description"),
        },
        "defect": {
            "user_issue_desc": state.get("user_issue_desc"),
            "symptom_category": state.get("symptom_category"),
            "symptom_confidence": state.get("symptom_confidence"),
            "symptom_candidates": state.get("symptom_candidates"),
            "clarification_count": state.get("symptom_clarification_count", 0),
        },
        "as_dispatch": {
            "booking_confirmed": bool(state.get("as_booking_confirmed")),
            "booking_details": state.get("as_booking_details"),
        },
        "transcript": _serialize_messages(state.get("messages", [])),
    }
    try:
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        _debug_log(f"Session saved to {path}")
    except OSError as exc:
        _debug_log(f"Failed to save session: {exc}")


# ---------------------------------------------------------------------------
# Slot extraction helpers used across multiple agents
# ---------------------------------------------------------------------------

# phone과 serial 번호가 없으면 text에서 매칭되는 값을 가져옮
def _extract_identifier_slots(state: CustomerServiceState, text: str) -> dict:
    """Pull phone / serial from a single user utterance if not already known."""
    need_phone = not state.get("phone_number")
    need_serial = not state.get("serial_number")
    if not (need_phone or need_serial) or not text.strip():
        return {}
    payload = _call_llm_for_json(
        f"""
        고객 발화에서 다음 정보를 추출하세요:
        1. 전화번호 (XXX-XXXX-XXXX 또는 숫자 10~11자리)
        2. 시리얼 번호 (S/N, 영문 대문자와 숫자 조합 등)
        없으면 null을 반환하세요.
        반드시 JSON 형식으로만 답하세요.
        형식: {{"phone_number": "값 또는 null", "serial_number": "값 또는 null"}}
        발화: {text}
        """.strip()
    )
    updates: dict[str, str] = {}
    phone = payload.get("phone_number")
    if need_phone and phone:
        updates["phone_number"] = str(phone)
    serial = payload.get("serial_number")
    if need_serial and serial:
        updates["serial_number"] = str(serial).upper()
    return updates


# 상담원의 질문과 사용자의 답변에서 LLM으로 긍점/부정/모름 세 가지 판단을 return
def _extract_yes_no(text: str, question_context: str) -> Optional[bool]:
    """Classify an utterance as yes / no / unknown w.r.t. a prior question."""
    if not text.strip():
        return None
    payload = _call_llm_for_json(
        f"""
        다음 고객 발화가 직전 상담원 질문에 대해 긍정/부정으로 답하고 있는지 판단하세요.
        명백히 긍정(예/네/원해요/동의 등)이면 'yes', 명백히 부정이면 'no', 그 외에는 'unknown'.
        직전 상담원 질문 의도: {question_context}
        반드시 JSON 형식으로만 답하세요.
        형식: {{"answer": "yes" 또는 "no" 또는 "unknown"}}
        고객 발화: {text}
        """.strip()
    )
    answer = str(payload.get("answer") or "unknown").lower()
    if answer == "yes":
        return True
    if answer == "no":
        return False
    return None

# text에서 주소와 약속 시간 (이 state에 없으면) 가져옮
def _extract_address_time(state: CustomerServiceState, text: str) -> dict:
    """Pull address and available time slot from a single utterance."""
    if not text.strip():
        return {}
    payload = _call_llm_for_json(
        f"""
        AS 기사 방문 예약을 위해 고객 발화에서 다음 정보를 추출하세요:
        1. 주소 (집 주소, 시/구/동 단위 이상)
        2. 방문 가능 시간 (예: '평일 오후 2시', '내일 오전 10시-12시')
        없으면 null을 반환하세요.
        반드시 JSON 형식으로만 답하세요.
        형식: {{"address": "값 또는 null", "available_time": "값 또는 null"}}
        발화: {text}
        """.strip()
    )
    updates: dict[str, str] = {}
    if not state.get("address") and payload.get("address"):
        updates["address"] = str(payload["address"]).strip()
    if not state.get("available_time") and payload.get("available_time"):
        updates["available_time"] = str(payload["available_time"]).strip()
    return updates

# text에서 가전제품과 모델을 (state에 없으면) 가져옮
def _extract_product_and_model(state: CustomerServiceState, text: str) -> dict:
    """Pull product_type and model_name from an utterance, if not known."""
    if state.get("product_type") and state.get("model_name"):
        return {}
    if not text.strip() or text.strip() in START_WORDS:
        return {}
    payload = _call_llm_for_json(
        f"""
        고객 발화에서 가전제품 종류와 모델명을 추출하세요.
        - 제품 종류 후보: 로봇청소기, 식기세척기, 공기청정기, 냉장고, 세탁기, 건조기, 에어컨, 청소기, TV
        - 모델명은 보통 영문 대문자와 숫자, 하이픈 조합.
        없으면 null.
        반드시 JSON 형식으로만 답하세요.
        형식: {{"product_type": "값 또는 null", "model_name": "값 또는 null"}}
        발화: {text}
        """.strip()
    )
    updates: dict[str, str] = {}
    if not state.get("product_type") and payload.get("product_type"):
        updates["product_type"] = str(payload["product_type"])
    if not state.get("model_name") and payload.get("model_name"):
        updates["model_name"] = str(payload["model_name"]).upper()
    return updates


# ---------------------------------------------------------------------------
# Pre-router
# ---------------------------------------------------------------------------


PreRouterTarget = Literal[
    "simple_consult",
    "hrm_check",
    "defect_consult",
    "as_dispatch",
    "human_handoff",
    "finalize_node",
    "__end__",
]


def pre_router_node(state: CustomerServiceState) -> Command[PreRouterTarget]:
    """Entry node: bookkeeping + cross-cutting safety checks.

    * Initialises ``session_id`` and ``active_agent`` on the very first turn.
    * Tracks recent normalized user messages for repetition detection.
    * Performs harsh-keyword sentiment heuristic and increments strikes.
    * Routes to the current active agent, unless safety checks divert to
      ``human_handoff`` (3-repeat) or ask for handoff consent (sentiment).
    """
    _debug_log("--- pre_router ---")
    latest = _latest_user_text(state)
    normalized = _normalize_text(latest)

    updates: dict[str, Any] = {}
    if not state.get("session_id"):
        updates["session_id"] = f"sess-{uuid.uuid4().hex[:12]}"
    if not state.get("active_agent"):
        updates["active_agent"] = "simple_consult"

    recent = list(state.get("recent_user_messages") or [])
    if normalized:
        recent.append(normalized)
    recent = recent[-REPETITION_WINDOW:]
    updates["recent_user_messages"] = recent  # 최대 6개의 latest user messages

    # Already finished?
    if state.get("final_outcome"):
        return Command(goto="finalize_node", update=updates)

    # If we previously offered human handoff, parse the user's answer first.
    if state.get("pending_human_handoff_offer"):
        answer = _extract_yes_no(latest, "사람 상담원 연결 의사 확인")
        if answer is True:
            return Command(
                goto="human_handoff",
                update={
                    **updates,
                    "active_agent": "human_handoff",
                    "pending_human_handoff_offer": False,
                    "human_handoff_reason": (
                        state.get("human_handoff_reason")
                        or "고객이 사람 상담원 연결을 요청했습니다."
                    ),
                },
            )
        if answer is False:
            # Clear the offer and continue with the active agent.
            updates["pending_human_handoff_offer"] = False
            updates["sentiment_strikes"] = 0
        else:
            # Unclear: re-ask once.
            return Command(
                goto=END,
                update={
                    **updates,
                    "messages": [
                        AIMessage(
                            content=(
                                "사람 상담원 연결을 원하시면 '네', 계속 AI 상담을 이어가고 싶으시면 '아니요'라고 말씀해 주세요."
                            )
                        )
                    ],
                },
            )

    # Repetition: exact first, then optional LLM semantic.
    exact_repeats = _count_repetition_in_window(recent)
    if exact_repeats >= REPETITION_THRESHOLD:
        reason = f"동일 발화가 {exact_repeats}회 반복되어 사람 상담원으로 연결합니다."
        return Command(
            goto="human_handoff",
            update={
                **updates,
                "active_agent": "human_handoff",
                "human_handoff_reason": reason,
            },
        )
    if (
        len(recent) >= REPETITION_THRESHOLD
        and exact_repeats >= 2
        and _llm_repetition_check(recent)
    ):
        return Command(
            goto="human_handoff",
            update={
                **updates,
                "active_agent": "human_handoff",
                "human_handoff_reason": "유사한 요청이 반복되어 사람 상담원 연결이 필요합니다.",
            },
        )

    # Sentiment: cheap keyword heuristic every turn.
    strikes = int(state.get("sentiment_strikes") or 0)
    if _has_harsh_keywords(latest):
        strikes += 1
        updates["sentiment_strikes"] = strikes
        if strikes >= SENTIMENT_STRIKE_THRESHOLD:
            sentiment = _analyze_sentiment(state)
            updates["sentiment_summary"] = sentiment.get("summary") or ""
            if sentiment.get("negative") and sentiment.get("severity") in {
                "medium",
                "high",
            }:
                # Don't transfer silently; offer first and wait for consent.
                offer = (
                    "AI 상담이 답답하실 수 있을 것 같은데요. "
                    "사람 상담원에게 연결해 드릴까요? 연결을 원하시면 '네', 계속 AI 상담을 이어가고 싶으시면 '아니요'라고 말씀해 주세요."
                )
                return Command(
                    goto="pre_router",  #  질문을 하고, 최종 결정을 하러 가야해서 'END'아닌, pre_router_node로 handoff. END,
                    update={
                        **updates,
                        "pending_human_handoff_offer": True,
                        "human_handoff_reason": (
                            sentiment.get("summary")
                            or "고객 감정 분석 결과 강한 불만이 감지되었습니다."
                        ),
                        "messages": [AIMessage(content=offer)],
                    },
                )

    target = state.get("active_agent") or updates.get("active_agent") or "simple_consult"
    if target not in VALID_AGENTS:
        target = "simple_consult"
    return Command(goto=target, update=updates)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Agent: simple_consult
# ---------------------------------------------------------------------------


SimpleConsultTarget = Literal["hrm_check", "finalize_node"]


def simple_consult_node(
    state: CustomerServiceState,
) -> Command[SimpleConsultTarget] | dict:
    """General consultation; manual RAG + product/model elicitation."""
    _debug_log("--- simple_consult ---")
    latest = _latest_user_text(state)
    history = _format_recent_history(state, last_n=6)

    slot_updates = _extract_product_and_model(state, latest)
    product_type = slot_updates.get("product_type") or state.get("product_type")
    model_name = slot_updates.get("model_name") or state.get("model_name")

    decision_prompt = f"""
        당신은 가전제품 콜센터의 1차 상담원(simple_consult)입니다.
        고객의 단순 문의(사용법, 기능, 매뉴얼)에 친절하게 답하고,
        고장/이상이 의심되면 HRM 원격 진단으로 안내하는 역할만 합니다.

        현재까지 파악된 정보:
        - 제품: {product_type or '미확인'}
        - 모델: {model_name or '미확인'}

        최근 대화:
        {history}

        고객 마지막 발화: {latest}

        다음 JSON을 반환하세요. 절대 다른 텍스트를 함께 출력하지 마세요.
        {{
          "intent": "simple_question | defect_suspected | farewell | needs_product_info",
          "needs_manual_search": true 또는 false,
          "manual_query": "RAG 검색용 질의 또는 null",
          "ask_for": "product_type | model_name | null",
          "issue_summary": "고객이 호소하는 문제 요약 (defect_suspected일 때만, 아니면 null)"
        }}
        규칙:
        - 사용자가 사용법/기능/스펙/매뉴얼만 묻고 있으면 simple_question.
        - 고장, 오류, 에러 코드, 작동 이상 등이 의심되면 defect_suspected.
        - 고객이 인사하고 끝맺으려 하면 farewell.
        - 제품 종류 또는 모델명이 답변에 꼭 필요한데 미확인이면 needs_product_info, ask_for 채움.
        """.strip()
    decision = _call_llm_for_json(decision_prompt)

    intent = str(decision.get("intent") or "simple_question").lower()
    _debug_log(f"simple_consult intent={intent} decision={decision}")

    if intent == "defect_suspected":
        summary = decision.get("issue_summary") or latest
        return Command(
            goto="hrm_check",
            update={
                **slot_updates,
                "active_agent": "hrm_check",
                "user_issue_desc": summary,
                "messages": [
                    AIMessage(
                        content=_empathetic_wrap(
                            latest,
                            "말씀해주신 증상은 원격 진단으로 먼저 확인해 보는 게 좋겠습니다. 진단을 도와드릴게요.",
                        )
                    )
                ],
            },
        )

    if intent == "farewell":
        farewell_msg = _empathetic_wrap(
            latest, "이용해 주셔서 감사합니다. 좋은 하루 보내세요."
        )
        return Command(
            goto="finalize_node",
            update={
                **slot_updates,
                "final_outcome": "ended_by_user",
                "messages": [AIMessage(content=farewell_msg)],
            },
        )

    if intent == "needs_product_info":
        ask_for = str(decision.get("ask_for") or "").lower()
        if ask_for == "model_name":
            base = (
                f"{product_type or '제품'} 모델명을 알려주실 수 있을까요? "
                "보통 제품 라벨이나 앱의 제품 정보 화면에서 확인할 수 있습니다."
            )
        else:
            base = "어떤 제품에 대한 문의이신지 먼저 알려주실 수 있을까요? (예: 세탁기, 냉장고, 로봇청소기 등)"
        return {
            **slot_updates,
            "active_agent": "simple_consult",
            "messages": [AIMessage(content=_empathetic_wrap(latest, base))],
        }

    # simple_question path: optional RAG, then compose answer.
    rag_context = ""
    if decision.get("needs_manual_search") and decision.get("manual_query"):
        rag_context = _search_manual(str(decision["manual_query"]), product_type)

    compose_prompt = f"""
        당신은 친절한 가전제품 상담원입니다. 고객의 마지막 발화에 자연스럽게 답하세요.
        - 매뉴얼 발췌가 비어있지 않으면 그 근거를 인용하며 답합니다 ('매뉴얼 N페이지에 따르면 ...').
        - 매뉴얼 발췌가 비어있으면 상식 수준에서 정중하게 답합니다.
        - 답이 끝난 뒤, 추가로 도와드릴 일이 있는지 한 문장으로 묻습니다.

        제품: {product_type or '미확인'}
        모델: {model_name or '미확인'}

        최근 대화:
        {history}

        고객 마지막 발화: {latest}

        매뉴얼 발췌:
        {rag_context or '(없음)'}

        반드시 JSON으로만 답하세요.
        형식: {{"response": "고객에게 보낼 한국어 답변"}}
        """.strip()
    compose = _call_llm_for_json(compose_prompt)
    response_text = compose.get("response") or (
        "문의 주신 내용에 대해 매뉴얼에서 정확한 정보를 찾지 못했어요. "
        "조금 더 구체적으로 말씀해 주실 수 있을까요?"
    )

    return {
        **slot_updates,
        "active_agent": "simple_consult",
        "messages": [AIMessage(content=response_text)],
    }


# ---------------------------------------------------------------------------
# Agent: hrm_check
# ---------------------------------------------------------------------------


HrmCheckTarget = Literal["as_dispatch", "defect_consult", "human_handoff"]


def hrm_check_node(state: CustomerServiceState) -> Command[HrmCheckTarget] | dict:
    """Collect consent + identifier and run the HRM stub."""
    _debug_log("--- hrm_check ---")
    latest = _latest_user_text(state)

    updates: dict[str, Any] = dict(_extract_identifier_slots(state, latest))

    phone = updates.get("phone_number") or state.get("phone_number")
    serial = updates.get("serial_number") or state.get("serial_number")

    consent_known = state.get("hrm_consent") is True
    if not consent_known:
        answer = _extract_yes_no(latest, "원격 진단(HRM) 수행 동의 여부")
        if answer is True:
            updates["hrm_consent"] = True
            consent_known = True
        elif answer is False:
            return Command(
                goto="defect_consult",
                update={
                    **updates,
                    "hrm_consent": False,
                    "active_agent": "defect_consult",
                    "hrm_decision": "check_NA",
                    "hrm_description": "고객이 원격 진단에 동의하지 않았습니다.",
                    "messages": [
                        AIMessage(
                            content=_empathetic_wrap(
                                latest,
                                "원격 진단 없이 증상을 직접 확인하면서 도와드릴게요. 어떤 증상이 나타나는지 조금 더 자세히 말씀해 주실 수 있을까요?",
                            )
                        )
                    ],
                },
            )

    if not consent_known:
        base = (
            "정확한 진단을 위해 사용 중인 제품의 상태를 원격으로 점검해 봐도 괜찮을까요? "
            "동의해 주시면 시리얼 번호나 전화번호로 진단을 진행하겠습니다."
        )
        return {
            **updates,
            "active_agent": "hrm_check",
            "messages": [AIMessage(content=_empathetic_wrap(latest, base))],
        }

    if not phone and not serial:
        base = (
            "원격 진단을 위해 시리얼 번호 또는 전화번호 중 하나를 알려주실 수 있을까요? "
            "(시리얼은 보통 제품 라벨에서 확인하실 수 있습니다.)"
        )
        return {
            **updates,
            "active_agent": "hrm_check",
            "messages": [AIMessage(content=_empathetic_wrap(latest, base))],
        }

    # Have consent + identifier; run HRM stub.
    hrm = _execute_hrm_check_stub(
        phone_number=phone,
        serial_number=serial,
        product_type=state.get("product_type"),
        model_name=state.get("model_name"),
    )
    decision = hrm["HRM_decision"]
    description = hrm["HRM_description"]
    _debug_log(f"HRM result: {decision} - {description}")

    base_updates = {
        **updates,
        "hrm_decision": decision,
        "hrm_description": description,
    }

    if decision == "Defect":
        announce = _empathetic_wrap(
            latest,
            f"원격 진단 결과 부품 고장이 확인되었습니다. ({description}) AS 기사 방문 접수를 도와드릴게요.",
        )
        return Command(
            goto="as_dispatch",
            update={
                **base_updates,
                "active_agent": "as_dispatch",
                "messages": [AIMessage(content=announce)],
            },
        )

    # Anything else flows to defect_consult for further symptom triage.
    announce = _empathetic_wrap(
        latest,
        (
            f"원격 진단 결과: {description} "
            "증상을 조금 더 자세히 살펴보면서 함께 확인해 보겠습니다."
        ),
    )
    return Command(
        goto="defect_consult",
        update={
            **base_updates,
            "active_agent": "defect_consult",
            "messages": [AIMessage(content=announce)],
        },
    )


# ---------------------------------------------------------------------------
# Agent: defect_consult
# ---------------------------------------------------------------------------


DefectConsultTarget = Literal["as_dispatch", "finalize_node", "human_handoff"]


def _merge_issue_desc(existing: Optional[str], latest: str) -> Optional[str]:
    latest = latest.strip()
    if not latest or latest in START_WORDS:
        return existing
    if not existing:
        return latest
    if latest in existing:
        return existing
    return f"{existing}\n추가 답변: {latest}"


def defect_consult_node(
    state: CustomerServiceState,
) -> Command[DefectConsultTarget] | dict:
    """Symptom clarification + guide / AS handoff."""
    _debug_log("--- defect_consult ---")
    latest = _latest_user_text(state)
    product_type = state.get("product_type")
    model_name = state.get("model_name") or ""

    if not product_type:
        return {
            "active_agent": "defect_consult",
            "messages": [
                AIMessage(
                    content=_empathetic_wrap(
                        latest,
                        "증상을 분석하려면 제품 종류를 먼저 알아야 합니다. 어떤 제품이신가요? (예: 세탁기, 로봇청소기 등)",
                    )
                )
            ],
        }

    if not _symptoms_for(product_type):
        return Command(
            goto="human_handoff",
            update={
                "active_agent": "human_handoff",
                "human_handoff_reason": f"'{product_type}' 고장/이상 증상 카탈로그가 등록되어 있지 않습니다.",
            },
        )

    issue_desc = _merge_issue_desc(state.get("user_issue_desc"), latest)
    clarification_count = int(state.get("symptom_clarification_count") or 0)
    previous_candidates = state.get("symptom_candidates") or None

    classification = _classify_symptom(
        product_type=product_type,
        model_name=model_name,
        user_issue_desc=issue_desc or latest,
        candidate_ids=previous_candidates,
    )
    symptom = _symptom_by_id(product_type, classification["symptom_id"])
    confidence = float(classification["confidence"])
    _debug_log(f"defect_consult classification: {classification}")

    if symptom and confidence >= SYMPTOM_CONFIDENCE_THRESHOLD:
        needs_as = bool(symptom["needs_as"])
        common_updates = {
            "user_issue_desc": issue_desc,
            "symptom_category": symptom["id"],
            "symptom_confidence": confidence,
            "symptom_candidates": classification["candidates"] or [symptom["id"]],
        }
        if needs_as:
            announce = _empathetic_wrap(
                latest,
                (
                    f"증상은 '{symptom['label']}'으로 확인되었고, 자가 조치로 해결이 어려운 상황입니다. "
                    "AS 기사 방문 접수를 도와드릴게요."
                ),
            )
            return Command(
                goto="as_dispatch",
                update={
                    **common_updates,
                    "active_agent": "as_dispatch",
                    "messages": [AIMessage(content=announce)],
                },
            )
        guide = symptom["solution"]
        announce = _empathetic_wrap(
            latest,
            (
                f"증상은 '{symptom['label']}'으로 보이고, 다음 방법으로 해결할 수 있습니다.\n"
                f"{guide}\n\n시도해 보시고 해결되지 않으면 다시 문의 주세요."
            ),
        )
        return Command(
            goto="finalize_node",
            update={
                **common_updates,
                "final_outcome": "defect_resolved_with_guide",
                "messages": [AIMessage(content=announce)],
            },
        )

    candidate_ids = classification["candidates"] or [
        s["id"] for s in _symptoms_for(product_type)
    ]
    reason = classification.get("reason") or ""

    if clarification_count >= MAX_SYMPTOM_CLARIFICATION_QUESTIONS:
        return Command(
            goto="human_handoff",
            update={
                "user_issue_desc": issue_desc,
                "symptom_confidence": confidence,
                "symptom_candidates": candidate_ids,
                "active_agent": "human_handoff",
                "human_handoff_reason": (
                    f"증상을 {clarification_count}회 확인했지만 confidence={confidence:.2f}로 기준 미달."
                ),
            },
        )

    followup = _generate_symptom_followup(product_type, candidate_ids, reason)
    base = (
        f"아직 증상이 명확하지 않습니다. (confidence={confidence:.2f})\n{followup}"
    )
    return {
        "user_issue_desc": issue_desc,
        "symptom_confidence": confidence,
        "symptom_candidates": candidate_ids,
        "symptom_clarification_count": clarification_count + 1,
        "active_agent": "defect_consult",
        "messages": [AIMessage(content=_empathetic_wrap(latest, base))],
    }


# ---------------------------------------------------------------------------
# Agent: as_dispatch
# ---------------------------------------------------------------------------


AsDispatchTarget = Literal["finalize_node", "human_handoff"]


def _confirm_phone(text: str) -> Optional[str]:
    if not text:
        return None
    match = re.search(r"(\d{2,4}[-\s]?\d{3,4}[-\s]?\d{4})", text)
    if match:
        return match.group(1).replace(" ", "-")
    return None


def as_dispatch_node(state: CustomerServiceState) -> Command[AsDispatchTarget] | dict:
    """Book AS engineer dispatch by collecting address, time, and phone."""
    _debug_log("--- as_dispatch ---")
    latest = _latest_user_text(state)

    updates: dict[str, Any] = {}
    updates.update(_extract_address_time(state, latest))
    if not state.get("phone_number"):
        updates.update(_extract_identifier_slots(state, latest))
    elif latest:
        confirmed = _confirm_phone(latest)
        if confirmed and confirmed != state.get("phone_number"):
            updates["phone_number"] = confirmed

    address = updates.get("address") or state.get("address")
    available_time = updates.get("available_time") or state.get("available_time")
    phone = updates.get("phone_number") or state.get("phone_number")

    missing: list[str] = []
    if not address:
        missing.append("방문 주소")
    if not available_time:
        missing.append("방문 가능 시간")
    if not phone:
        missing.append("연락 가능한 전화번호")

    if missing:
        ask = "AS 방문 접수를 위해 " + ", ".join(missing) + "을(를) 알려주실 수 있을까요?"
        return {
            **updates,
            "active_agent": "as_dispatch",
            "messages": [AIMessage(content=_empathetic_wrap(latest, ask))],
        }

    booking = _check_as_booking_stub(address, available_time, phone)
    if not booking.get("available"):
        reason = booking.get("reason") or "예약 불가"
        base = (
            f"말씀해주신 시간에는 방문 예약이 어렵습니다. ({reason}) "
            "다른 가능한 시간을 알려주실 수 있을까요?"
        )
        return {
            **updates,
            "available_time": None,
            "active_agent": "as_dispatch",
            "messages": [AIMessage(content=_empathetic_wrap(latest, base))],
        }

    booking_id = booking.get("booking_id")
    base = (
        f"AS 방문 접수가 완료되었습니다. (접수번호: {booking_id})\n"
        f"방문지: {address}\n방문 시간: {available_time}\n연락처: {phone}\n"
        "방문 전에 담당 엔지니어가 한 번 더 연락드릴 예정입니다."
    )
    return Command(
        goto="finalize_node",
        update={
            **updates,
            "as_booking_confirmed": True,
            "as_booking_details": booking,
            "final_outcome": "as_dispatch_booked",
            "messages": [AIMessage(content=_empathetic_wrap(latest, base))],
        },
    )


# ---------------------------------------------------------------------------
# Agent: human_handoff
# ---------------------------------------------------------------------------


def human_handoff_node(state: CustomerServiceState) -> Command[Literal["finalize_node"]]:
    _debug_log("--- human_handoff ---")
    product_type = state.get("product_type") or "제품 미확인"
    model_name = state.get("model_name") or "모델 미확인"
    issue_desc = state.get("user_issue_desc") or "증상 미확인"
    reason = state.get("human_handoff_reason") or "사람 상담원 연결이 필요합니다."

    message = (
        "정확한 상담을 위해 사람 상담원에게 연결해 드리겠습니다. 잠시만 기다려 주세요.\n"
        f"- 제품: {product_type}\n- 모델: {model_name}\n- 확인된 내용: {issue_desc}\n- 전환 사유: {reason}"
    )
    return Command(
        goto="finalize_node",
        update={
            "active_agent": "human_handoff",
            "final_outcome": "human_handoff",
            "messages": [AIMessage(content=message)],
        },
    )


# ---------------------------------------------------------------------------
# Finalize / persistence
# ---------------------------------------------------------------------------


def finalize_node(state: CustomerServiceState) -> dict:
    _debug_log("--- finalize ---")
    _save_session(state)
    return {"session_persisted": True}


# ---------------------------------------------------------------------------
# Graph wiring
# ---------------------------------------------------------------------------


def build_customer_service_graph():
    workflow = StateGraph(CustomerServiceState)

    workflow.add_node("pre_router", pre_router_node)
    workflow.add_node("simple_consult", simple_consult_node)
    workflow.add_node("hrm_check", hrm_check_node)
    workflow.add_node("defect_consult", defect_consult_node)
    workflow.add_node("as_dispatch", as_dispatch_node)
    workflow.add_node("human_handoff", human_handoff_node)
    workflow.add_node("finalize_node", finalize_node)

    workflow.add_edge(START, "pre_router")
    # Agent nodes end the turn by default; Command(goto=...) overrides at runtime.
    # `pre_router` always returns a Command, so it doesn't need a static edge.
    workflow.add_edge("simple_consult", END)
    workflow.add_edge("hrm_check", END)
    workflow.add_edge("defect_consult", END)
    workflow.add_edge("as_dispatch", END)
    workflow.add_edge("human_handoff", END)
    workflow.add_edge("finalize_node", END)

    return workflow.compile()


graph = build_customer_service_graph()
agent = graph


@lru_cache(maxsize=1)
def get_agent_executor():
    return graph
