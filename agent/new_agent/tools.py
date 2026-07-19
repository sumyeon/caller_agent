"""Tools the conversation LLM can call."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Optional

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from ..symptom_catalog import SYMPTOM_CATALOG, SymptomDefinition
from .config import (
    DISABLE_OLLAMA,
    DISABLE_RAG,
    SYMPTOM_CONFIDENCE_THRESHOLD,
    build_ollama_chat_model,
    debug_log,
)
from .manual_registry import get_manual_entry, manual_path
from .schemas import (
    ASDispatchRequest,
    ASDispatchResult,
    CustomerInfoUpdateResult,
    HRMRequest,
    HumanHandoffResult,
    ManualSearchResult,
    SymptomClassificationResult,
    ToolResult,
    ToolStatus,
)
from .services.as_dispatch import get_as_dispatch_service
from .services.hrm import get_hrm_service


def _tool_json(result: ToolResult) -> str:
    return json.dumps(result.to_json_dict(), ensure_ascii=False)


@lru_cache(maxsize=4)
def _get_retriever_for(manual_file: str):
    from ..retriever import setup_retriever

    entry = get_manual_entry(manual_file)
    if entry is not None:
        path = manual_path(entry)
    else:
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "data" / manual_file
    return setup_retriever(str(path))


@tool
def search_manual(query: str, product_type: Optional[str] = None) -> str:
    """제품 매뉴얼(사용법, 기능, 스펙, 에러 코드, 자가 점검 등)을 검색합니다."""
    debug_log(f"Tool call: search_manual(query={query!r}, product_type={product_type!r})")
    if DISABLE_RAG:
        return _tool_json(ManualSearchResult(status=ToolStatus.DISABLED.value))

    entry = get_manual_entry(product_type)
    if entry is None:
        return _tool_json(
            ManualSearchResult(
                status=ToolStatus.MANUAL_NOT_AVAILABLE.value,
                message=f"'{product_type or '미확인 제품'}' 매뉴얼은 아직 등록되어 있지 않습니다.",
                product_type=product_type,
            )
        )

    try:
        retriever = _get_retriever_for(entry.file_name)
        docs = retriever.invoke(query)
    except Exception as exc:  # noqa: BLE001 - RAG dependencies are environment-specific.
        debug_log(f"Manual search failed: {exc}")
        return _tool_json(
            ManualSearchResult(
                status=ToolStatus.ERROR.value,
                error=str(exc),
                retryable=True,
                product_type=entry.product_type,
                manual_file=entry.file_name,
            )
        )

    if not docs:
        return _tool_json(
            ManualSearchResult(
                status=ToolStatus.NOT_FOUND.value,
                product_type=entry.product_type,
                manual_file=entry.file_name,
            )
        )

    chunks: list[str] = []
    for doc in docs:
        page = doc.metadata.get("page", "?")
        if isinstance(page, int):
            page += 1
        content = doc.page_content.replace("\n", " ").strip()
        chunks.append(f"[매뉴얼 p.{page}] {content}")

    return _tool_json(
        ManualSearchResult(
            status=ToolStatus.OK.value,
            manual="\n\n".join(chunks),
            product_type=entry.product_type,
            manual_file=entry.file_name,
        )
    )


@tool
def execute_hrm_check(
    phone_number: Optional[str] = None,
    serial_number: Optional[str] = None,
    product_type: Optional[str] = None,
    model_name: Optional[str] = None,
) -> str:
    """제품 원격 진단(HRM)을 1회 실행합니다."""
    debug_log(
        "Tool call: execute_hrm_check("
        f"phone={phone_number!r}, serial={serial_number!r}, "
        f"product={product_type!r}, model={model_name!r})"
    )
    request = HRMRequest(
        phone_number=phone_number,
        serial_number=(serial_number or "").upper() or None,
        product_type=product_type,
        model_name=model_name,
    )
    try:
        return json.dumps(get_hrm_service().check(request).to_tool_payload(), ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        debug_log(f"HRM adapter failed: {exc}")
        return _tool_json(
            ToolResult(
                status=ToolStatus.ERROR.value,
                message="원격 진단 시스템 호출 중 오류가 발생했습니다.",
                error=str(exc),
                error_code="hrm_adapter_error",
            )
        )


_PHONE_PATTERN = re.compile(r"(\d{2,4}[-\s]?\d{3,4}[-\s]?\d{4})")


def _normalize_phone(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    match = _PHONE_PATTERN.search(value)
    if not match:
        return value.strip() or None
    return match.group(1).replace(" ", "-")


@tool
def request_as_dispatch(
    address: str,
    available_time: str,
    phone_number: str,
    product_type: Optional[str] = None,
    model_name: Optional[str] = None,
) -> str:
    """AS 기사 방문 일정을 예약합니다."""
    debug_log(
        "Tool call: request_as_dispatch("
        f"address={address!r}, time={available_time!r}, phone={phone_number!r})"
    )
    request = ASDispatchRequest(
        address=address,
        available_time=available_time,
        phone_number=_normalize_phone(phone_number) or phone_number,
        product_type=product_type,
        model_name=model_name,
    )
    try:
        return _tool_json(get_as_dispatch_service().book(request))
    except Exception as exc:  # noqa: BLE001
        debug_log(f"AS dispatch adapter failed: {exc}")
        return _tool_json(
            ASDispatchResult(
                status=ToolStatus.ERROR.value,
                message="AS 접수 시스템 호출 중 오류가 발생했습니다.",
                error=str(exc),
                error_code="as_dispatch_adapter_error",
            )
        )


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


def _extract_json_object(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("LLM response did not contain a JSON object.")
    return json.loads(text[start : end + 1])


def _classify_symptom_with_llm(
    product_type: str,
    user_issue_desc: str,
    candidate_ids: Optional[list[str]] = None,
) -> dict:
    symptoms = _symptoms_for(product_type)
    if candidate_ids:
        scoped = [s for s in symptoms if s["id"] in set(candidate_ids)]
        if scoped:
            symptoms = scoped

    symptoms_text = "\n".join(
        f"- id: {s['id']}\n  label: {s['label']}\n  description: {s['description']}"
        for s in symptoms
    )
    prompt = f"""
        가전제품 AS 상담의 증상 분류기입니다.
        고객 설명을 아래 증상 목록 중 가장 잘 맞는 한 항목으로 분류하세요.
        애매하면 symptom_id를 null로 두고 confidence를 낮게 주세요.
        candidates에는 가능성 높은 후보 id를 최대 3개 넣으세요.

        제품: {product_type}
        고객 설명:
        {user_issue_desc}

        증상 목록:
        {symptoms_text}

        반드시 JSON 객체만 반환하세요.
        형식:
        {{
          "symptom_id": "위 목록의 id 또는 null",
          "confidence": 0.0~1.0 사이 숫자,
          "candidates": ["후보 id 최대 3개"],
          "reason": "한국어 한 줄 사유"
        }}
        """.strip()

    if DISABLE_OLLAMA:
        return {
            "symptom_id": None,
            "confidence": 0.0,
            "candidates": [s["id"] for s in symptoms[:3]],
            "reason": "LLM 비활성화 상태(AI_CALL_AGENT_DISABLE_OLLAMA=1)",
        }

    llm = build_ollama_chat_model()
    response = llm.invoke([HumanMessage(content=prompt)])
    content = response.content if isinstance(response.content, str) else str(response.content)
    debug_log(f"classify_symptom LLM raw: {content[:200]}")
    payload = _extract_json_object(content)

    valid_ids = {s["id"] for s in _symptoms_for(product_type)}
    symptom_id = payload.get("symptom_id")
    if symptom_id not in valid_ids:
        symptom_id = None

    try:
        confidence = float(payload.get("confidence", 0) or 0)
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


@tool
def classify_symptom(
    user_issue_desc: str,
    product_type: str,
    candidate_symptom_ids: Optional[list[str]] = None,
) -> str:
    """고객이 호소한 증상 설명을 제품의 증상 카탈로그에 매핑합니다."""
    debug_log(
        f"Tool call: classify_symptom(product_type={product_type!r}, "
        f"issue={user_issue_desc!r}, candidates={candidate_symptom_ids!r})"
    )
    if not user_issue_desc or not user_issue_desc.strip():
        return _tool_json(
            SymptomClassificationResult(
                status="missing_input",
                message="증상 설명이 비어있습니다. 고객에게 증상을 더 들어보세요.",
                retryable=True,
            )
        )
    if not _symptoms_for(product_type):
        return _tool_json(
            SymptomClassificationResult(
                status="unsupported_product",
                message=f"'{product_type}' 증상 카탈로그가 없습니다.",
            )
        )

    try:
        result = _classify_symptom_with_llm(
            product_type=product_type,
            user_issue_desc=user_issue_desc,
            candidate_ids=candidate_symptom_ids,
        )
    except Exception as exc:  # noqa: BLE001
        debug_log(f"classify_symptom failed: {exc}")
        return _tool_json(
            SymptomClassificationResult(
                status=ToolStatus.ERROR.value,
                error=str(exc),
                message="증상 분류 중 오류가 발생했습니다.",
                retryable=True,
            )
        )

    confidence = float(result.get("confidence") or 0.0)
    candidates = result.get("candidates") or []
    candidate_details = [
        {"id": s["id"], "label": s["label"], "description": s["description"]}
        for cid in candidates
        for s in [_symptom_by_id(product_type, cid)]
        if s is not None
    ]

    matched = _symptom_by_id(product_type, result.get("symptom_id"))
    if matched and confidence >= SYMPTOM_CONFIDENCE_THRESHOLD:
        return _tool_json(
            SymptomClassificationResult(
                status="matched",
                symptom_id=matched["id"],
                label=matched["label"],
                description=matched["description"],
                solution=matched["solution"],
                needs_as=bool(matched["needs_as"]),
                confidence=confidence,
                threshold=SYMPTOM_CONFIDENCE_THRESHOLD,
                candidates=candidates,
            )
        )

    return _tool_json(
        SymptomClassificationResult(
            status="low_confidence",
            confidence=confidence,
            threshold=SYMPTOM_CONFIDENCE_THRESHOLD,
            candidates=candidates,
            candidate_details=candidate_details,
            reason=result.get("reason") or "",
            message=(
                "신뢰도가 임계값보다 낮아 증상을 확정하기 어렵습니다. "
                "후보 증상을 구분할 수 있는 추가 질문을 하나만 고객에게 하세요."
            ),
            retryable=True,
        )
    )


@tool
def transfer_to_human(reason: str) -> str:
    """사람 상담원에게 통화를 인계합니다."""
    debug_log(f"Tool call: transfer_to_human(reason={reason!r})")
    return _tool_json(
        HumanHandoffResult(
            status=ToolStatus.HANDOFF_REQUESTED.value,
            reason=reason or "사람 상담원 연결 요청",
        )
    )


@tool
def update_customer_info(
    product_type: Optional[str] = None,
    model_name: Optional[str] = None,
    phone_number: Optional[str] = None,
    serial_number: Optional[str] = None,
    address: Optional[str] = None,
    available_time: Optional[str] = None,
    user_issue_desc: Optional[str] = None,
) -> str:
    """고객으로부터 새로운 정보를 들었을 때, 그 정보를 시스템에 기록합니다."""
    debug_log(
        "Tool call: update_customer_info("
        f"product_type={product_type!r}, model={model_name!r}, "
        f"phone={phone_number!r}, serial={serial_number!r}, "
        f"address={address!r}, time={available_time!r}, "
        f"issue={user_issue_desc!r})"
    )
    recorded = {
        k: v
        for k, v in {
            "product_type": product_type,
            "model_name": (model_name or "").upper() or None,
            "phone_number": _normalize_phone(phone_number),
            "serial_number": (serial_number or "").upper() or None,
            "address": (address or "").strip() or None,
            "available_time": (available_time or "").strip() or None,
            "user_issue_desc": (user_issue_desc or "").strip() or None,
        }.items()
        if v
    }
    return _tool_json(CustomerInfoUpdateResult(status=ToolStatus.OK.value, recorded=recorded))


ALL_TOOLS = [
    search_manual,
    execute_hrm_check,
    classify_symptom,
    request_as_dispatch,
    transfer_to_human,
    update_customer_info,
]
