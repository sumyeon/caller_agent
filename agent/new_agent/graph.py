"""Graph wiring for the new_agent package.

Nodes
-----
``monitor``      - cross-cutting safety checks before the LLM speaks.
``conversation`` - single LLM call (with tool loop) that produces the reply.
``finalize``     - session persistence on terminal outcomes.

Per-turn cost in the happy path is one LLM call plus one tool round at
most, which keeps the agent latency-friendly for voice.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from functools import lru_cache
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from .config import (
    DISABLE_OLLAMA,
    MAX_TOOL_ROUNDS_PER_TURN,
    REPETITION_THRESHOLD,
    SENTIMENT_STRIKE_THRESHOLD,
    SESSIONS_DIR,
    build_ollama_chat_model,
    debug_log,
)
from .monitor import (
    analyze_sentiment,
    classify_handoff_consent,
    exact_repeat_count,
    has_harsh_keywords,
    llm_repetition_check,
    push_recent_message,
)
from .prompts import build_system_prompt
from .state import (
    CustomerServiceState,
    latest_user_text,
    message_content_as_text,
)
from .audit import append_audit_events, make_event
from .handoff import build_handoff_payload
from .policy import validate_tool_call
from .tools import ALL_TOOLS, _normalize_phone


# ---------------------------------------------------------------------------
# Monitor node
# ---------------------------------------------------------------------------


MonitorTarget = Literal["conversation", "finalize", "__end__"]


def monitor_node(state: CustomerServiceState) -> Command[MonitorTarget]:
    """Initialize session, run safety checks, route to the next node."""
    debug_log("--- monitor ---")
    latest = latest_user_text(state)
    updates: dict[str, Any] = {}

    if not state.get("session_id"):
        updates["session_id"] = f"sess-{uuid.uuid4().hex[:12]}"

    # Roll the window forward for repetition tracking.
    updates["recent_user_messages"] = push_recent_message(state, latest)

    # 1. If the previous turn left a yes/no handoff offer, resolve it first.
    if state.get("pending_human_handoff_offer"):
        answer = classify_handoff_consent(latest)
        if answer is True:
            return Command(
                goto="finalize",
                update={
                    **updates,
                    "pending_human_handoff_offer": False,
                    "final_outcome": "human_handoff",
                    "human_handoff_reason": (
                        state.get("human_handoff_reason")
                        or "고객이 사람 상담원 연결에 동의했습니다."
                    ),
                    "messages": [
                        AIMessage(
                            content="확인했습니다. 사람 상담원에게 연결해 드리겠습니다. 잠시만 기다려 주세요."
                        )
                    ],
                },
            )
        if answer is False:
            updates["pending_human_handoff_offer"] = False
            updates["sentiment_strikes"] = 0
            # fall through to conversation_node with the offer cleared.
        else: # answer is 'unknown' 일때
            # Unclear answer: re-ask once and end the turn.
            return Command(
                goto=END,
                update={
                    **updates,
                    "messages": [
                        AIMessage(
                            content=(
                                "사람 상담원 연결을 원하시면 '네', 계속 저와 상담을 이어가고 싶으시면 '아니요'라고 말씀해 주세요."
                            )
                        )
                    ],
                },
            )

    # 2. If the session has already terminated, just go save it.
    if state.get("final_outcome"):
        return Command(goto="finalize", update=updates)

    # 3. Exact repetition first (cheap).
    window = updates["recent_user_messages"]
    repeats = exact_repeat_count(window)
    if repeats >= REPETITION_THRESHOLD:
        reason = f"동일 발화가 {repeats}회 반복되어 사람 상담원으로 연결합니다."
        return Command(
            goto="finalize",
            update={
                **updates,
                "final_outcome": "human_handoff",
                "human_handoff_reason": reason,
                "messages": [
                    AIMessage(
                        content=(
                            "비슷한 말씀이 반복되는 것 같아 사람 상담원에게 연결해 드리겠습니다. 잠시만 기다려 주세요."
                        )
                    )
                ],
            },
        )

    # 4. Paraphrased repetition (LLM, but only when we already have signal).
    #    실제로는 동일 발화가 2번 이상 있어야만 동작하는 구조라서 평소에는 진입하지 않음!!!!
    #    나중에 logic으로 대충이라도 유사 발화를 반복을 계산하는 걸 만들어 사용하면 성능 개선 될 것 같음.
    if (
        len(window) >= REPETITION_THRESHOLD
        and repeats >= 2
        and not DISABLE_OLLAMA
        and llm_repetition_check(window)
    ):
        return Command(
            goto="finalize",
            update={
                **updates,
                "final_outcome": "human_handoff",
                "human_handoff_reason": "유사한 요청이 반복되어 사람 상담원 연결이 필요합니다.",
                "messages": [
                    AIMessage(
                        content=(
                            "같은 요청이 반복되는 것 같아 사람 상담원에게 연결해 드리겠습니다. 잠시만 기다려 주세요."
                        )
                    )
                ],
            },
        )

    # 5. Cheap sentiment heuristic; escalate to LLM only when strikes pile up.
    strikes = int(state.get("sentiment_strikes") or 0)
    if has_harsh_keywords(latest):
        strikes += 1
        updates["sentiment_strikes"] = strikes
        if strikes >= SENTIMENT_STRIKE_THRESHOLD and not DISABLE_OLLAMA:
            sentiment = analyze_sentiment(state)
            updates["sentiment_summary"] = sentiment.get("summary") or ""
            if sentiment.get("negative") and sentiment.get("severity") in {
                "medium",
                "high",
            }:
                offer = (
                    "안내가 답답하셨을 수 있을 것 같아요. "
                    "사람 상담원에게 바로 연결해 드릴까요?"
                )
                return Command(
                    goto=END,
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

    return Command(goto="conversation", update=updates)


# ---------------------------------------------------------------------------
# Conversation node
# ---------------------------------------------------------------------------


ConversationTarget = Literal["finalize", "__end__"]


def _safe_parse_tool_result(text: str) -> dict:
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


_TOOL_BY_NAME = {tool.name: tool for tool in ALL_TOOLS}


def _state_with_updates(state: CustomerServiceState, updates: dict[str, Any]) -> dict[str, Any]:
    return {**state, **updates}


def _run_tool_call(
    call: dict,
    state: CustomerServiceState,
    updates: dict[str, Any],
) -> ToolMessage:
    name = call.get("name", "")
    args = call.get("args") or {}
    call_id = call.get("id") or f"tool-{uuid.uuid4().hex[:8]}"

    decision = validate_tool_call(name, args, state, updates)
    if not decision.allowed:
        payload = decision.to_json_dict()
        append_audit_events(
            state,
            updates,
            make_event(
                "TOOL_BLOCKED",
                tool=name,
                reason_code=decision.reason_code,
                message=decision.message,
            ),
        )
        return ToolMessage(content=json.dumps(payload, ensure_ascii=False), tool_call_id=call_id)

    tool = _TOOL_BY_NAME.get(name)
    if tool is None:
        payload = {
            "status": "error",
            "message": f"Unknown tool: {name}",
            "error_code": "unknown_tool",
        }
        append_audit_events(state, updates, make_event("TOOL_FAILED", tool=name, error_code="unknown_tool"))
        return ToolMessage(content=json.dumps(payload, ensure_ascii=False), tool_call_id=call_id)

    append_audit_events(state, updates, make_event("TOOL_CALLED", tool=name, args=args))
    try:
        content = tool.invoke(args)
    except Exception as exc:  # noqa: BLE001 - tool failures must come back as ToolMessages.
        content = json.dumps(
            {
                "status": "error",
                "message": "도구 실행 중 오류가 발생했습니다.",
                "error": str(exc),
                "error_code": "tool_execution_error",
            },
            ensure_ascii=False,
        )
    result = _safe_parse_tool_result(content)
    apply_tool_state_updates(name, args, result, updates, state)
    append_audit_events(
        state,
        updates,
        make_event("TOOL_RESULT", tool=name, status=result.get("status")),
    )
    return ToolMessage(content=content, tool_call_id=call_id)

def _compact_dict(data: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if value is not None}


def _view_value(state: CustomerServiceState, updates: dict[str, Any], key: str):
    return updates.get(key) if key in updates else state.get(key)


def _refresh_customer_profile(
    state: CustomerServiceState,
    updates: dict[str, Any],
) -> None:
    updates["customer_profile"] = _compact_dict(
        {
            "product_type": _view_value(state, updates, "product_type"),
            "model_name": _view_value(state, updates, "model_name"),
            "phone_number": _view_value(state, updates, "phone_number"),
            "serial_number": _view_value(state, updates, "serial_number"),
            "address": _view_value(state, updates, "address"),
            "available_time": _view_value(state, updates, "available_time"),
        }
    )


def _refresh_diagnosis_state(
    state: CustomerServiceState,
    updates: dict[str, Any],
) -> None:
    updates["diagnosis_state"] = _compact_dict(
        {
            "user_issue_desc": _view_value(state, updates, "user_issue_desc"),
            "symptom_category": _view_value(state, updates, "symptom_category"),
            "symptom_confidence": _view_value(state, updates, "symptom_confidence"),
            "symptom_candidates": _view_value(state, updates, "symptom_candidates"),
            "symptom_clarification_count": _view_value(
                state, updates, "symptom_clarification_count"
            ),
            "hrm": _compact_dict(
                {
                    "consent": bool(_view_value(state, updates, "hrm_consent")),
                    "decision": _view_value(state, updates, "hrm_decision"),
                    "decision_code": _view_value(state, updates, "hrm_decision_code"),
                    "description": _view_value(state, updates, "hrm_description"),
                    "raw_code": _view_value(state, updates, "hrm_raw_code"),
                    "technical_summary": _view_value(
                        state, updates, "hrm_technical_summary"
                    ),
                }
            ),
        }
    )


def _refresh_fulfillment_state(
    state: CustomerServiceState,
    updates: dict[str, Any],
) -> None:
    updates["fulfillment_state"] = _compact_dict(
        {
            "as_booking_confirmed": bool(
                _view_value(state, updates, "as_booking_confirmed")
            ),
            "as_booking_details": _view_value(state, updates, "as_booking_details"),
            "final_outcome": _view_value(state, updates, "final_outcome"),
        }
    )


def _record_external_result(
    state: CustomerServiceState,
    updates: dict[str, Any],
    service_name: str,
    result: dict[str, Any],
) -> None:
    existing = dict(state.get("external_results") or {})
    existing.update(updates.get("external_results") or {})
    existing[service_name] = _compact_dict(result)
    updates["external_results"] = existing


def apply_tool_state_updates(
    tool_name: str,
    tool_args: dict,
    tool_result: dict,
    updates: dict[str, Any],
    state: CustomerServiceState,
) -> None:
    """Mirror tool results back into graph state.

    Called once per tool invocation inside ``conversation_node``. The set
    of recognized tools matches ``tools.ALL_TOOLS``; unknown names are
    ignored so the tool list can grow without forcing changes here.

    ``state`` is the read-only snapshot from before this turn started; it
    is needed for counters that persist across turns (e.g. symptom
    clarification attempts) so we can increment from the right baseline.
    """
    if tool_name == "execute_hrm_check":
        _record_external_result(
            state,
            updates,
            "hrm",
            {
                "status": tool_result.get("status"),
                "decision": tool_result.get("hrm_decision"),
                "decision_code": tool_result.get("hrm_decision_code"),
                "description": tool_result.get("hrm_description"),
                "raw_code": tool_result.get("raw_code"),
                "technical_summary": tool_result.get("technical_summary"),
                "phone_used": tool_result.get("phone_used"),
                "serial_used": tool_result.get("serial_used"),
                "error_code": tool_result.get("error_code"),
                "retryable": tool_result.get("retryable"),
            },
        )
        if tool_result.get("status") == "ok":
            updates["hrm_consent"] = True
            updates["hrm_decision"] = tool_result.get("hrm_decision")
            updates["hrm_decision_code"] = tool_result.get("hrm_decision_code")
            updates["hrm_description"] = tool_result.get("hrm_description")
            updates["hrm_raw_code"] = tool_result.get("raw_code")
            updates["hrm_technical_summary"] = tool_result.get("technical_summary")
            phone_used = tool_result.get("phone_used") or tool_args.get("phone_number")
            serial_used = tool_result.get("serial_used") or tool_args.get("serial_number")
            if phone_used:
                updates.setdefault("phone_number", _normalize_phone(str(phone_used)))
            if serial_used:
                updates.setdefault("serial_number", str(serial_used).upper())
            _refresh_customer_profile(state, updates)
            _refresh_diagnosis_state(state, updates)
        return

    if tool_name == "request_as_dispatch":
        _record_external_result(
            state,
            updates,
            "as_dispatch",
            {
                "status": tool_result.get("status"),
                "booking_id": tool_result.get("booking_id"),
                "address": tool_result.get("address"),
                "available_time": tool_result.get("available_time"),
                "phone_number": tool_result.get("phone_number"),
                "missing": tool_result.get("missing"),
                "error_code": tool_result.get("error_code"),
                "retryable": tool_result.get("retryable"),
            },
        )
        if tool_result.get("status") == "booked":
            updates["as_booking_confirmed"] = True
            updates["as_booking_details"] = {
                k: tool_result.get(k)
                for k in ("booking_id", "address", "available_time", "phone_number")
            }
            updates["final_outcome"] = "as_dispatch_booked"
            # Backfill slots in case they were only provided to the tool.
            for slot in ("address", "available_time", "phone_number"):
                value = tool_result.get(slot) or tool_args.get(slot)
                if value:
                    updates[slot] = value
            _refresh_customer_profile(state, updates)
            _refresh_fulfillment_state(state, updates)
        return

    if tool_name == "transfer_to_human":
        reason = (
            tool_result.get("reason")
            or tool_args.get("reason")
            or "사람 상담원 연결 요청"
        )
        updates["final_outcome"] = "human_handoff"
        updates["human_handoff_reason"] = reason
        updates["human_handoff_payload"] = build_handoff_payload(
            _state_with_updates(state, updates), reason
        )
        _refresh_fulfillment_state(state, updates)
        append_audit_events(
            state, updates, make_event("HANDOFF_TRIGGERED", reason=reason)
        )
        return

    if tool_name == "classify_symptom":
        status = tool_result.get("status")
        # Bump the clarification counter on every productive call so the
        # LLM (via the state snapshot) knows when to stop asking and hand off.
        if status in {"matched", "low_confidence"}:
            # Baseline is the persisted state, plus any earlier increment
            # within this same turn (in case the LLM calls classify_symptom
            # more than once in one round of tool calls).
            baseline = int(state.get("symptom_clarification_count") or 0)
            current = int(updates.get("symptom_clarification_count", baseline))
            updates["symptom_clarification_count"] = max(baseline, current) + 1
        if status == "matched":
            updates["symptom_category"] = tool_result.get("symptom_id")
            confidence = tool_result.get("confidence")
            if confidence is not None:
                updates["symptom_confidence"] = float(confidence)
            candidates = tool_result.get("candidates")
            if isinstance(candidates, list) and candidates:
                updates["symptom_candidates"] = candidates
            _refresh_diagnosis_state(state, updates)
        elif status == "low_confidence":
            confidence = tool_result.get("confidence")
            if confidence is not None:
                updates["symptom_confidence"] = float(confidence)
            candidates = tool_result.get("candidates")
            if isinstance(candidates, list) and candidates:
                updates["symptom_candidates"] = candidates
            _refresh_diagnosis_state(state, updates)
        return

    if tool_name == "update_customer_info":
        recorded = tool_result.get("recorded") or {}
        for key in (
            "product_type",
            "model_name",
            "phone_number",
            "serial_number",
            "address",
            "available_time",
            "user_issue_desc",
        ):
            value = recorded.get(key)
            if value:
                updates[key] = value
        if recorded:
            _refresh_customer_profile(state, updates)
            if "user_issue_desc" in recorded:
                _refresh_diagnosis_state(state, updates)
        return

    # search_manual has no state side-effects.


def _match_tool_messages_to_calls(
    ai_msg: AIMessage,
    tool_messages: list[ToolMessage],
) -> list[tuple[dict, ToolMessage]]:
    """Pair AIMessage.tool_calls entries with their resulting ToolMessages."""
    by_id: dict[str, ToolMessage] = {
        tm.tool_call_id: tm for tm in tool_messages if isinstance(tm, ToolMessage)
    }
    paired: list[tuple[dict, ToolMessage]] = []
    for call in (ai_msg.tool_calls or []):
        tm = by_id.get(call.get("id"))
        if tm is not None:
            paired.append((call, tm))
    return paired


def _build_llm_with_tools():
    llm = build_ollama_chat_model()
    return llm.bind_tools(ALL_TOOLS)


def _last_ai_text(messages: list[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = message_content_as_text(msg).strip()
            if text:
                return text
    return ""


def conversation_node(state: CustomerServiceState) -> Command[ConversationTarget] | dict:
    """One customer turn: build prompt, run LLM (+ tool loop), update state.

    The loop is bounded by ``MAX_TOOL_ROUNDS_PER_TURN`` so a misbehaving
    model can never stall a voice call.
    """
    debug_log("--- conversation ---")

    if DISABLE_OLLAMA:
        # Safe fallback for tests / offline smoke runs.
        return {
            "messages": [
                AIMessage(
                    content=(
                        "현재 자동 상담 시스템이 비활성화되어 있습니다. "
                        "곧 사람 상담원에게 연결해 드리겠습니다."
                    )
                )
            ],
            "final_outcome": "human_handoff",
            "human_handoff_reason": "AI_CALL_AGENT_DISABLE_OLLAMA=1",
        }

    system_prompt = build_system_prompt(state)
    history_messages = list(state.get("messages", []))
    prompt_messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        *history_messages,
    ]

    llm_with_tools = _build_llm_with_tools()

    new_messages: list[BaseMessage] = []
    state_updates: dict[str, Any] = {}

    for round_idx in range(MAX_TOOL_ROUNDS_PER_TURN):
        ai_msg = llm_with_tools.invoke(prompt_messages)
        new_messages.append(ai_msg)
        prompt_messages.append(ai_msg)

        if not getattr(ai_msg, "tool_calls", None):
            break

        debug_log(
            f"Tool round {round_idx}: {[c.get('name') for c in ai_msg.tool_calls]}"
        )

        tool_msgs = [
            _run_tool_call(call, state, state_updates)
            for call in (ai_msg.tool_calls or [])
        ]
        new_messages.extend(tool_msgs)
        prompt_messages.extend(tool_msgs)
    else:
        # Loop completed without the model producing a tool-call-free
        # response. Safety net so a misbehaving model can't stall voice.
        debug_log("Tool-round budget exhausted; ending turn.")

    # If the very last message is empty, attach a polite filler so the
    # voice channel never goes silent.
    if not _last_ai_text(new_messages):
        new_messages.append(
            AIMessage(content="잠시만요, 한 번 더 확인해 보겠습니다.")
        )

    final_outcome = state_updates.get("final_outcome")
    if final_outcome:
        return Command(
            goto="finalize",
            update={**state_updates, "messages": new_messages},
        )

    return {**state_updates, "messages": new_messages}


# ---------------------------------------------------------------------------
# Finalize / session persistence
# ---------------------------------------------------------------------------


def _serialize_messages(messages: list[BaseMessage]) -> list[dict]:
    return [
        {"type": type(msg).__name__, "content": message_content_as_text(msg)}
        for msg in messages
    ]


def _save_session(state: CustomerServiceState) -> None:
    if state.get("session_persisted"):
        return
    try:
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        debug_log(f"Failed to ensure sessions dir: {exc}")
        return
    session_id = state.get("session_id") or f"unknown-{uuid.uuid4().hex[:8]}"
    record = {
        "session_id": session_id,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "final_outcome": state.get("final_outcome"),
        "human_handoff_reason": state.get("human_handoff_reason"),
        "human_handoff_payload": state.get("human_handoff_payload")
        or (
            build_handoff_payload(state, state.get("human_handoff_reason") or "")
            if state.get("final_outcome") == "human_handoff"
            else None
        ),
        "sentiment_summary": state.get("sentiment_summary"),
        "customer_info": {
            "product_type": state.get("product_type"),
            "model_name": state.get("model_name"),
            "phone_number": state.get("phone_number"),
            "serial_number": state.get("serial_number"),
            "address": state.get("address"),
            "available_time": state.get("available_time"),
        },
        "structured_state": {
            "customer_profile": state.get("customer_profile"),
            "diagnosis_state": state.get("diagnosis_state"),
            "fulfillment_state": state.get("fulfillment_state"),
        },
        "external_results": state.get("external_results"),
        "audit_events": state.get("audit_events") or [],
        "hrm": {
            "consent": bool(state.get("hrm_consent")),
            "decision": state.get("hrm_decision"),
            "decision_code": state.get("hrm_decision_code"),
            "description": state.get("hrm_description"),
            "raw_code": state.get("hrm_raw_code"),
            "technical_summary": state.get("hrm_technical_summary"),
        },
        "defect": {
            "user_issue_desc": state.get("user_issue_desc"),
        },
        "as_dispatch": {
            "booking_confirmed": bool(state.get("as_booking_confirmed")),
            "booking_details": state.get("as_booking_details"),
        },
        "transcript": _serialize_messages(state.get("messages", [])),
    }
    path = SESSIONS_DIR / f"{session_id}.json"
    try:
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        debug_log(f"Session saved to {path}")
    except OSError as exc:
        debug_log(f"Failed to save session: {exc}")


def finalize_node(state: CustomerServiceState) -> dict:
    debug_log("--- finalize ---")
    _save_session(state)
    return {"session_persisted": True}


# ---------------------------------------------------------------------------
# Graph wiring
# ---------------------------------------------------------------------------


def build_customer_service_graph():
    workflow = StateGraph(CustomerServiceState)
    workflow.add_node("monitor", monitor_node)
    workflow.add_node("conversation", conversation_node)
    workflow.add_node("finalize", finalize_node)

    workflow.add_edge(START, "monitor")
    # `monitor` and `conversation` both return Command(goto=...) at runtime,
    # so they don't need static outgoing edges here.
    workflow.add_edge("conversation", END)
    workflow.add_edge("finalize", END)
    return workflow.compile()


graph = build_customer_service_graph()
agent = graph


@lru_cache(maxsize=1)
def get_agent_executor():
    return graph
