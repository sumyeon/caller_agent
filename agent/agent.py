from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from typing import Annotated, List, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from .symptom_catalog import (
    START_WORDS,
    SYMPTOM_CATALOG,
    SymptomDefinition,
)


class CustomerServiceState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

    product_type: Optional[str]
    model_name: Optional[str]
    user_issue_desc: Optional[str]
    symptom_category: Optional[str]
    symptom_confidence: Optional[float]
    symptom_candidates: Optional[List[str]]
    symptom_clarification_count: int
    human_handoff_reason: Optional[str]

    serial_number: Optional[str]
    phone_number: Optional[str]

    hrm_checked: bool
    hrm_is_connected: Optional[bool]
    hrm_error_code: Optional[str]
    hrm_cause: Optional[str]

    rag_solution: Optional[str]
    eval_result: Optional[str]
    next_node: str


DEFAULT_OLLAMA_MODEL = os.getenv("AI_CALL_AGENT_OLLAMA_MODEL", "gemma4:31b")
SYMPTOM_CONFIDENCE_THRESHOLD = float(
    os.getenv("AI_CALL_AGENT_SYMPTOM_CONFIDENCE_THRESHOLD", "0.85")
)
MAX_SYMPTOM_CLARIFICATION_QUESTIONS = int(
    os.getenv("AI_CALL_AGENT_MAX_SYMPTOM_CLARIFICATION_QUESTIONS", "4")
)

DEBUG_MODE = os.getenv("AI_CALL_AGENT_DEBUG_MODE", "0") == "1"

def _debug_log(msg: str):
    if DEBUG_MODE:
        print(f"[DEBUG] {msg}", file=sys.stderr)  
                      


def build_ollama_chat_model(model: str = DEFAULT_OLLAMA_MODEL, temperature: float = 0):
    from langchain_ollama.chat_models import ChatOllama

    return ChatOllama(model=model, base_url="http://10.88.167.121:11434", temperature=temperature)
    #return ChatOllama(model=model, base_url="http://localhost:11434", temperature=temperature)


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


def _latest_user_text(state: CustomerServiceState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return _message_content_as_text(message).strip()
    return ""


def _normalize_text(text: str) -> str:
    return text.strip().lower()


def _extract_product_type(text: str) -> Optional[str]:
    payload = _call_llm_for_json(f"""
        고객 발화에서 가전제품 종류를 추출하세요. (예: 로봇청소기, 식기세척기, 공기청정기, 냉장고, 세탁기, 건조기, 에어컨, 청소기, TV)
        반드시 JSON 형식으로 반환하세요. 추출할 수 없으면 null을 반환하세요.
        형식: {{"product_type": "세탁기" 또는 null}}
        발화: {text}
    """.strip())
    product = payload.get("product_type")
    if product:
        return product
    return None

def _maybe_issue_desc(text: str, product_type: Optional[str]) -> Optional[str]:
    stripped = text.strip()
    if not stripped or stripped in START_WORDS:
        return None

    payload = _call_llm_for_json(f"""
        고객 발화가 가전제품({product_type or '알 수 없음'})의 고장, 문의, 또는 불편 증상을 설명하고 있는지 판단하세요.
        증상이나 문의 내용이 맞다면 true, 단순한 인사나 제품명만 있는 경우 false를 반환하세요.
        반드시 JSON 형식으로 반환하세요.
        형식: {{"is_issue": true 또는 false}}
        발화: {stripped}
    """.strip())
    if "is_issue" in payload:
        return stripped if payload.get("is_issue") else None
    return None


def _extract_model_name(text: str, product_type: Optional[str]) -> Optional[str]:
    stripped = text.strip()

    payload = _call_llm_for_json(f"""
        고객 발화에서 가전제품({product_type or '알 수 없음'})의 모델명을 추출하세요.
        모델명은 주로 영문 대문자와 숫자, 하이픈(-) 조합입니다. 
        반드시 JSON 형식으로 반환하세요. 모델명이 없으면 null을 반환하세요.
        형식: {{"model_name": "추출된 모델명" 또는 null}}
        발화: {stripped}
    """.strip())
    model = payload.get("model_name")
    if model:
        return str(model).upper()
    return None


def _extract_identifier_slots(state: CustomerServiceState, text: str) -> dict:
    updates: dict[str, str] = {}
    need_phone_number = not state.get("phone_number")
    need_serial = not state.get("serial_number")

    if need_phone_number or need_serial:
        payload = _call_llm_for_json(f"""
            고객 발화에서 다음 정보를 추출하세요:
            1. 사용자 전화번호 (XXX-XXXX-XXXX 형식)
            2. 시리얼 번호 (S/N, S/No, 영어 대문자와 숫자 조합 등)
            반드시 JSON 형식으로 반환하세요. 없으면 null을 반환하세요.
            형식: {{"phone_number": "전화번호" 또는 null, "serial_number": "시리얼" 또는 null}}
            발화: {text}
        """.strip())
        
        phone_number = payload.get("phone_number")
        if need_phone_number and phone_number:
            updates["phone_number"] = str(phone_number)
        
        serial = payload.get("serial_number")
        if need_serial and serial:
            updates["serial_number"] = str(serial).upper()

    return updates


def _is_question(text: str) -> bool:
    payload = _call_llm_for_json(f"""
        고객의 발화가 질문인지 판단하세요.
        반드시 JSON 형식으로 반환하세요.
        형식: {{"is_question": true 또는 false}}
        발화: {text}
    """.strip())
    if "is_question" in payload:
        return bool(payload.get("is_question", False))
    return False


def _is_farewell(text: str) -> bool:
    payload = _call_llm_for_json(f"""
        고객의 발화가 대화를 종료하는 끝맺음 말이나 감사 인사인지 판단하세요.
        (예: 고맙습니다, 감사합니다, 수고하세요, 알겠습니다, 안녕히 계세요 등)
        반드시 JSON 형식으로 반환하세요.
        형식: {{"is_farewell": true 또는 false}}
        발화: {text}
    """.strip())
    if "is_farewell" in payload:
        return bool(payload.get("is_farewell", False))
    return False


def _symptoms_for(product_type: Optional[str]) -> list[SymptomDefinition]:
    if product_type and product_type in SYMPTOM_CATALOG:
        return SYMPTOM_CATALOG[product_type]
    return []


def _symptom_by_id(product_type: Optional[str], symptom_id: Optional[str]) -> Optional[SymptomDefinition]:
    if not symptom_id:
        return None
    for symptom in _symptoms_for(product_type):
        if symptom["id"] == symptom_id:
            return symptom
    return None


def _valid_symptom_ids(product_type: Optional[str]) -> set[str]:
    return {symptom["id"] for symptom in _symptoms_for(product_type)}


def _format_symptom_options(product_type: Optional[str], candidates: Optional[list[str]] = None) -> str:
    symptoms = _symptoms_for(product_type)
    if candidates:
        candidate_set = set(candidates)
        filtered = [symptom for symptom in symptoms if symptom["id"] in candidate_set]
        if filtered:
            symptoms = filtered

    lines = []
    for index, symptom in enumerate(symptoms, 1):
        lines.append(f"{index}. {symptom['label']} - {symptom['description']}")
    return "\n".join(lines)


def _symptoms_from_ids(
    product_type: Optional[str],
    symptom_ids: Optional[list[str]],
) -> list[SymptomDefinition]:
    symptoms = _symptoms_for(product_type)
    if not symptom_ids:
        return symptoms
    symptom_id_set = set(symptom_ids)
    filtered = [symptom for symptom in symptoms if symptom["id"] in symptom_id_set]
    return filtered or symptoms


def _select_symptom_from_user_reply(
    state: CustomerServiceState,
    latest_user_text: str,
) -> Optional[SymptomDefinition]:
    product_type = state.get("product_type")
    candidates = state.get("symptom_candidates") or []
    symptoms = _symptoms_for(product_type)
    if candidates:
        candidate_set = set(candidates)
        symptoms = [symptom for symptom in symptoms if symptom["id"] in candidate_set]

    symptoms_text = "\n".join(
        f"- id: {symptom['id']}, label: {symptom['label']}, description: {symptom['description']}"
        for symptom in symptoms
    )
    payload = _call_llm_for_json(f"""
        고객 발화가 다음 증상 후보 중 하나를 명확히 선택하고 있는지 판단하세요.
        고객이 번호로 답하거나 증상을 묘사한 경우 가장 일치하는 증상의 id를 반환하세요. 일치하는 증상이 없으면 null을 반환하세요.
        반드시 JSON 형식으로 반환하세요.
        형식: {{"selected_id": "증상 id" 또는 null}}
        후보 증상:
        {symptoms_text}
        발화: {latest_user_text}
    """.strip())
    selected_id = payload.get("selected_id")
    if selected_id:
        for symptom in symptoms:
            if symptom["id"] == selected_id:
                return symptom
    return None


def _merge_issue_desc(existing: Optional[str], latest_user_text: str) -> Optional[str]:
    latest = latest_user_text.strip()
    if not latest or latest in START_WORDS:
        return existing
    
    payload = _call_llm_for_json(f"""
        고객의 새로운 발화가 기존 고장 증상을 구체화하거나 추가적인 정보를 제공하는지 판단하세요.
        단순한 번호 선택, "네/아니오" 같은 짧은 대답, 의미 없는 인사인 경우 false를 반환하세요.
        반드시 JSON 형식으로 반환하세요.
        형식: {{"is_new_info": true 또는 false}}
        발화: {latest}
    """.strip())

    if not payload.get("is_new_info", True):
        return existing

    if not existing:
        return latest
    return f"{existing}\n추가 답변: {latest}"


def _serial_location_for(product_type: Optional[str]) -> str:
    locations = {
        "세탁기": "도어를 열었을 때 입구 테두리 안쪽 또는 제품 뒷면 라벨",
        "건조기": "도어 안쪽 테두리 또는 제품 측면 라벨",
        "냉장고": "냉장실 문을 열었을 때 좌측 벽면 또는 내부 라벨",
        "에어컨": "실내기 측면 라벨 또는 리모컨 덮개 안쪽 안내 라벨",
        "로봇청소기": "먼지통을 분리한 안쪽 라벨 또는 제품 바닥면",
        "청소기": "먼지통 분리부 안쪽 또는 제품 바닥면 라벨",
        "식기세척기": "문을 열었을 때 도어 측면 또는 상단 테두리 라벨",
        "공기청정기": "필터 커버 안쪽 또는 제품 뒷면 라벨",
        "TV": "제품 뒷면 라벨 또는 설정 메뉴의 제품 정보 화면",
    }
    return locations.get(product_type or "", "제품 뒷면, 측면, 또는 도어 안쪽의 라벨")


def _build_symptom_classifier_prompt(
    product_type: str,
    model_name: str,
    user_issue_desc: str,
    candidate_ids: Optional[list[str]] = None,
) -> str:
    symptoms = _symptoms_from_ids(product_type, candidate_ids)
    symptoms_text = "\n".join(
        f"- id: {symptom['id']}\n  label: {symptom['label']}\n  description: {symptom['description']}"
        for symptom in symptoms
    )
    candidate_rule = (
        "이전 분류에서 남은 후보군 안에서 우선 판단하세요. "
        "후보군 밖의 증상이 명백하면 candidates에 후보군 밖 id를 포함할 수 있습니다."
        if candidate_ids
        else "전체 증상 목록에서 판단하세요."
    )
    return f"""
        가전제품 AS 상담용 증상 분류기입니다.
        고객의 누적 설명을 아래 상담 가능한 symptom id 중 하나로 분류하세요.
        {candidate_rule}
        증상이 모호하면 symptom_id를 null로 두고 confidence를 낮게 주세요.
        후속 질문이 필요하면 candidates에 구분해야 할 상위 후보를 2~3개 넣으세요.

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
        "confidence": 0.0부터 1.0 사이 숫자,
        "candidates": ["가능성 높은 id를 최대 3개"],
        "reason": "symptom_id나 candidates 선정한 짧은 한국어 이유"
        }}
""".strip()


def _extract_json_object(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("LLM response did not contain a JSON object.")
    return json.loads(text[start : end + 1])


def _call_llm_for_json(prompt: str) -> dict:
    if os.getenv("AI_CALL_AGENT_DISABLE_OLLAMA", "0") == "1":
        _debug_log("Ollama disabled via AI_CALL_AGENT_DISABLE_OLLAMA")
        return {}
    try:
        _debug_log(f"LLM Prompt:\n{prompt}")
        llm = build_ollama_chat_model()
        response = llm.invoke([HumanMessage(content=prompt)])
        content = _message_content_as_text(response)
        _debug_log(f"LLM Response:\n{content}")
        return _extract_json_object(content)
    except Exception as e:
        _debug_log(f"LLM Call Exception: {e}")
        return {}


def _generate_empathetic_response(user_text: str, base_message: str) -> str:
    stripped_user = user_text.strip()
    if not stripped_user or stripped_user in START_WORDS:
        return base_message
        
    payload = _call_llm_for_json(f"""
        당신은 친절한 가전제품 AS 상담원입니다.
        고객의 마지막 발화에 대해 짧고 자연스럽게 호응하거나 공감하는 말을 먼저 하고,
        이어서 제시된 '전달할 내용'을 부드럽게 이어서 하나의 자연스러운 응답으로 작성해 주세요.
        (예: "네, 확인해 주셔서 감사합니다.", "아, 그런 상황이시군요.", "말씀하신 부분 이해했습니다." 등)
        
        고객 마지막 발화: {stripped_user}
        전달할 내용: {base_message}
        
        반드시 JSON 형식으로 반환하세요.
        형식: {{"response": "자연스러운 최종 메시지"}}
    """.strip())
    return payload.get("response") or base_message


def _classify_symptom_with_ollama(
    product_type: str,
    model_name: str,
    user_issue_desc: str,
    candidate_ids: Optional[list[str]] = None,
) -> dict:
    if os.getenv("AI_CALL_AGENT_DISABLE_OLLAMA", "0") == "1":
        raise RuntimeError("Ollama symptom classifier is disabled.")

    llm = build_ollama_chat_model()
    prompt = _build_symptom_classifier_prompt(
        product_type,
        model_name,
        user_issue_desc,
        candidate_ids,
    )
    _debug_log(f"Classifier Prompt:\n{prompt}")
    response = llm.invoke([HumanMessage(content=prompt)])
    content = _message_content_as_text(response)
    _debug_log(f"Classifier Response:\n{content}")
    payload = _extract_json_object(content)

    valid_ids = _valid_symptom_ids(product_type)
    symptom_id = payload.get("symptom_id")
    if symptom_id not in valid_ids:
        symptom_id = None

    raw_confidence = payload.get("confidence", 0)
    try:
        confidence = float(raw_confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence > 1:
        confidence = confidence / 100.0
    confidence = max(0.0, min(confidence, 1.0))

    candidates = payload.get("candidates") or []
    if not isinstance(candidates, list):
        candidates = []
    candidates = [candidate for candidate in candidates if candidate in valid_ids]
    if symptom_id and symptom_id not in candidates:
        candidates = [symptom_id, *candidates]
    candidates = list(dict.fromkeys(candidates))[:3]

    return {
        "symptom_id": symptom_id,
        "confidence": confidence,
        "candidates": candidates,
        "reason": str(payload.get("reason") or ""),
    }


def _build_symptom_followup_prompt(
    product_type: str,
    model_name: str,
    user_issue_desc: str,
    candidate_ids: list[str],
    reason: str,
) -> str:
    symptoms_text = "\n".join(
        f"- option_number: {index}\n  id: {symptom['id']}\n  label: {symptom['label']}\n  distinguishing_point: {symptom['description']}"
        for index, symptom in enumerate(_symptoms_from_ids(product_type, candidate_ids), 1)
    )
    return f"""
        가전제품 AS 상담원입니다.
        아래 후보 증상 중 어떤 증상인지 구분하기 위해 고객에게 물어볼 후속 질문 1개를 작성하세요.
        질문은 짧고 자연스러운 한국어여야 하며, 고객이 번호나 짧은 문장으로 답할 수 있어야 합니다.
        후보 증상은 2~3개만 제시하세요.

        제품: {product_type}
        모델명: {model_name}
        고객 누적 설명:
        {user_issue_desc}
        분류가 어려운 이유: {reason or "설명이 충분히 구체적이지 않음"}

        후보 증상:
        {symptoms_text}

        반드시 JSON 객체만 반환하세요.
        형식:
        {{
        "question": "고객에게 물어볼 구분 질문",
        "options": [
            {{"symptom_id": "후보 id", "text": "고객에게 보여줄 선택지 문장"}}
        ]
        }}
""".strip()


def _generate_symptom_followup_with_ollama(
    product_type: str,
    model_name: str,
    user_issue_desc: str,
    candidate_ids: list[str],
    reason: str,
) -> str:
    if os.getenv("AI_CALL_AGENT_DISABLE_OLLAMA", "0") == "1":
        raise RuntimeError("Ollama symptom follow-up generator is disabled.")

    llm = build_ollama_chat_model()
    prompt = _build_symptom_followup_prompt(  # 증상 판단 안되서, 관련된 증상으로 문의하는 프롬프트
        product_type,
        model_name,
        user_issue_desc,
        candidate_ids,
        reason,
    )
    _debug_log(f"Followup Prompt:\n{prompt}")
    response = llm.invoke([HumanMessage(content=prompt)])
    content = _message_content_as_text(response)
    _debug_log(f"Followup Response:\n{content}")
    payload = _extract_json_object(content) # <== 소비자에게 물어본 질문 뼈대

    question = str(payload.get("question") or "").strip()
    if not question:
        raise ValueError("LLM follow-up response did not include a question.")

    # Keep option numbering tied to symptom_candidates so a later "1번" reply maps
    # to the same candidate order stored in state.
    options_text = _format_symptom_options(product_type, candidate_ids)
    return f"{question}\n{options_text}"  # <== 소비자에게 물어본 질문 최종 완성


def _fallback_symptom_followup(
    product_type: Optional[str],
    candidate_ids: list[str],
    reason: str,
) -> str:
    options = _format_symptom_options(product_type, candidate_ids)
    reason_text = f"\n분류 사유: {reason}" if reason else ""
    return (
        "아래 후보 중 어디에 가장 가까운지 번호로 선택하거나, 차이를 알 수 있게 더 설명해 주세요.\n"
        f"{options}"
        f"{reason_text}"
    )


def _symptom_clarification_count(state: CustomerServiceState) -> int:
    try:
        return int(state.get("symptom_clarification_count") or 0)
    except (TypeError, ValueError):
        return 0


def _next_symptom_clarification_count(state: CustomerServiceState) -> int:
    return _symptom_clarification_count(state) + 1


def _should_handoff_symptom(state: CustomerServiceState) -> bool:
    return _symptom_clarification_count(state) >= MAX_SYMPTOM_CLARIFICATION_QUESTIONS


def _symptom_handoff_reason(state: CustomerServiceState, confidence: Optional[float]) -> str:
    product_type = state.get("product_type") or "제품"
    model_name = state.get("model_name") or "모델 미확인"
    count = _symptom_clarification_count(state)
    confidence_text = "N/A" if confidence is None else f"{confidence:.2f}"
    return (
        f"{product_type}({model_name}) 증상을 {count}회 확인했지만 "
        f"confidence={confidence_text}로 기준에 미달했습니다."
    )


def router_node(state: CustomerServiceState) -> dict:
    _debug_log("--- ENTER router_node ---")
    latest_user_text = _latest_user_text(state)
    _debug_log(f"Latest user text: {latest_user_text}")
    updates = {}
    if state.get("symptom_category"):
        updates = _extract_identifier_slots(state, latest_user_text)
        _debug_log(f"Extracted identifier slots: {updates}")

    is_completed = state.get("human_handoff_reason") is not None or state.get("eval_result") is not None

    if is_completed and _is_farewell(latest_user_text):
        next_node = "conversation_end_node"
    elif state.get("human_handoff_reason"):
        next_node = "human_handoff_node"
    elif state.get("product_type") is None:
        next_node = "product_info_node"
    elif state.get("model_name") is None:
        next_node = "model_info_node"
    elif state.get("symptom_category") is None:
        next_node = "symptom_clarification_node"
    elif state.get("hrm_checked", False) is False:
        serial_number = updates.get("serial_number") or state.get("serial_number")
        phone_number = updates.get("phone_number") or state.get("phone_number")
        if serial_number is None and phone_number is None:
            if _is_question(latest_user_text):
                next_node = "faq_clarification_node"
            else:
                next_node = "identifier_request_node"
        else:
            next_node = "hrm_check_node"
    elif state.get("rag_solution") is None:
        next_node = "rag_solution_node"
    elif state.get("eval_result") is None:
        next_node = "evaluation_node"
    elif state.get("eval_result") == "needs_as":
        next_node = "as_dispatch_node"
    else:
        next_node = END

    _debug_log(f"Routing to: {next_node}")
    return {**updates, "next_node": next_node}


def product_info_node(state: CustomerServiceState) -> dict:
    _debug_log("--- ENTER product_info_node ---")
    latest_user_text = _latest_user_text(state)
    product_type = state.get("product_type") or _extract_product_type(latest_user_text)
    _debug_log(f"Extracted product type: {product_type}")
    updates = {}
    if product_type:
        updates["product_type"] = product_type
        issue_desc = _maybe_issue_desc(latest_user_text, product_type)
        if issue_desc and not state.get("user_issue_desc"):
            updates["user_issue_desc"] = issue_desc
        base_msg = f"제품 종류는 '{product_type}'로 확인했습니다."
    else:
        base_msg = "AS 상담을 위해 먼저 제품 종류를 알려주세요. 예: 세탁기, 냉장고, 에어컨, TV"

    message = _generate_empathetic_response(latest_user_text, base_msg)
    return {**updates, "messages": [AIMessage(content=message)]}


def model_info_node(state: CustomerServiceState) -> dict:
    _debug_log("--- ENTER model_info_node ---")
    latest_user_text = _latest_user_text(state)
    model_name = state.get("model_name") or _extract_model_name(
        latest_user_text,
        state.get("product_type"),
    )
    _debug_log(f"Extracted model name: {model_name}")
    if model_name:
        base_msg = f"모델명은 '{model_name}'로 확인했습니다."
        message = _generate_empathetic_response(latest_user_text, base_msg)
        return {
            "model_name": model_name,
            "messages": [AIMessage(content=message)],
        }
    
    base_msg = (
        f"{state.get('product_type') or '제품'} 모델명을 알려주세요. "
        "제품 라벨이나 앱의 제품 정보 화면에서 확인할 수 있습니다."
    )
    message = _generate_empathetic_response(latest_user_text, base_msg)
    return {
        "messages": [AIMessage(content=message)]
    }


def symptom_clarification_node(state: CustomerServiceState) -> dict:
    _debug_log("--- ENTER symptom_clarification_node ---")
    latest_user_text = _latest_user_text(state)
    product_type = state.get("product_type")
    model_name = state.get("model_name")
    _debug_log(f"State: product_type={product_type}, model_name={model_name}")

    # 사용자 최근 발화에서 LLM 사용 가장 유망한 symptom 1개를 구해옴, 일치 증상 없으면 NULL이 리턴
    # NOTE: 최근 발화 - latest_user_text - 만 고려해서 symptom 선정 시도
    selected = _select_symptom_from_user_reply(state, latest_user_text)
    _debug_log(f"Directly selected symptom from reply: {selected}")

    # 사용자 발화에서 symptom이 명확하게 나올 때, 끝
    if selected:
        base_msg = f"증상은 '{selected['label']}'로 확인했습니다."
        message = _generate_empathetic_response(latest_user_text, base_msg)
        return {
            "symptom_category": selected["id"],
            "symptom_confidence": 1.0,
            "symptom_candidates": [selected["id"]],
            "messages": [
                AIMessage(content=message)
            ],
        }

    # ELSE:
    #  사용자 발화에서 symptom을 명확하게 구분할 수 없을 때
    
    # 기존 정리된 issue 가져옴
    existing_issue_desc = state.get("user_issue_desc")

    # 마지막 사용자 text에 이슈 항목이 있으면 내용 return, 아니면 None 리턴
    latest_issue_desc = _maybe_issue_desc(latest_user_text, product_type)
    _debug_log(f"Existing issue desc: {existing_issue_desc}")
    _debug_log(f"Latest issue desc extracted: {latest_issue_desc}")

    if existing_issue_desc:
        issue_desc = _merge_issue_desc(existing_issue_desc, latest_user_text)
    else:
        issue_desc = latest_issue_desc
    _debug_log(f"Merged issue desc: {issue_desc}")

    # 현재 까지 사용자 발화 중에 이슈로 판단되는 내용이 없을 때 (참고로, 발화 전체를 추가)
    if not issue_desc:
        if _should_handoff_symptom(state):  # threshold 이상 대화 시도 했음
            _debug_log("Handoff triggered due to max clarifications.")
            return {
                "human_handoff_reason": _symptom_handoff_reason(state, None),  # reason 문장 생성
                "next_node": "human_handoff_node",
            }

        # threshold 미만 대화 시도했을 경우, 증상을 알려달라고 요청
        _debug_log(f"Requesting more symptom details. Count: {_symptom_clarification_count(state)}")
        options = _format_symptom_options(product_type)
        base_msg = (
            "증상을 구체적으로 알려주세요. 아래 상담 가능한 증상 중 하나에 가깝게 설명해 주세요.\n"
            f"{options}"
        )
        message = _generate_empathetic_response(latest_user_text, base_msg)
        return {
            "symptom_clarification_count": _next_symptom_clarification_count(state),
            "symptom_candidates": [symptom["id"] for symptom in _symptoms_for(product_type)],
            "messages": [AIMessage(content=message)],
        }

    # ELSE:   <== 현재까지 사용자 발화 중에 이슈 내용은 있는데, 정확한 symptom로 판단 불가할 경우
    # 
    product = product_type or ""
    model = model_name or ""
    previous_candidates = state.get("symptom_candidates") or None
    _debug_log(f"Calling Ollama classifier with previous_candidates: {previous_candidates}")

    # 현재 까지의 이슈 관련 발화 내용으로 다시 classification 시도
    try:
        classification = _classify_symptom_with_ollama(
            product,
            model,
            issue_desc,
            previous_candidates,
        )
    except Exception as exc:
        _debug_log(f"Ollama classification failed: {exc}")
        classification = {
            "symptom_id": None,
            "confidence": 0.0,
            "candidates": previous_candidates
            or [symptom["id"] for symptom in _symptoms_for(product_type)],
            "reason": f"Ollama 분류 실패: {exc}",
        }
    _debug_log(f"Classification result: {classification}")

    symptom = _symptom_by_id(product_type, classification["symptom_id"])
    confidence = classification["confidence"]

    # threshold 이상인 symptom이 있을 때, 
    if symptom and confidence >= SYMPTOM_CONFIDENCE_THRESHOLD:
        _debug_log(f"Symptom resolved: {symptom['id']} (confidence: {confidence})")
        base_msg = (
            f"증상은 '{symptom['label']}'로 판단했습니다. "
            f"(confidence={confidence:.2f})"
        )
        message = _generate_empathetic_response(latest_user_text, base_msg)
        return {
            "user_issue_desc": issue_desc,
            "symptom_category": symptom["id"],
            "symptom_confidence": confidence,
            "symptom_candidates": classification["candidates"] or [symptom["id"]],
            "messages": [AIMessage(content=message)],
        }

    # symptom이 없거나 threshold 미만일 때는, LLM 준 candidate를 쓰거나 product_type의 모든 증상을 후보로 등재
    candidate_ids = classification["candidates"] or [
        symptom["id"] for symptom in _symptoms_for(product_type)
    ]
    reason = classification.get("reason") or ""
    _debug_log(f"Confidence below threshold. Candidates: {candidate_ids}, Reason: {reason}")

    if _should_handoff_symptom(state):  #  증상이 있는데 정확하지 않은 상태에서, threshold 초과
        _debug_log("Handoff triggered due to max clarifications after classification.")
        return {
            "user_issue_desc": issue_desc,
            "symptom_confidence": confidence,
            "symptom_candidates": candidate_ids,
            "human_handoff_reason": _symptom_handoff_reason(state, confidence),
            "next_node": "human_handoff_node",
        }

    # 증상이 있는데 정확하지 않은 상태에서, threshold 미만
    try:
        # 사용자에게 후보 symptoms를 가지고 물어볼 질문을 LLM 통해 생성
        _debug_log("Generating follow-up question.")
        followup_message = _generate_symptom_followup_with_ollama(
            product,
            model,
            issue_desc,
            candidate_ids,
            reason,
        )
    except Exception:  # <== 어떤 경우에 여기로 올까? 이해가 안되네.
        # 우아하지 아니한 무식한 질문 생성
        _debug_log("Follow-up generation failed. Using fallback.")
        followup_message = _fallback_symptom_followup(
            product_type,
            candidate_ids,
            reason,
        )
    _debug_log(f"Follow-up message: {followup_message}")
    reason = classification.get("reason")
    base_msg = (
        f"아직 증상을 확정하기 어렵습니다. (confidence={confidence:.2f})\n"
        f"{followup_message}"
    )
    message = _generate_empathetic_response(latest_user_text, base_msg)
    return {
        "user_issue_desc": issue_desc,
        "symptom_confidence": confidence,
        "symptom_candidates": candidate_ids,
        "symptom_clarification_count": _next_symptom_clarification_count(state),
        "messages": [AIMessage(content=message)],
    }


def identifier_request_node(state: CustomerServiceState) -> dict:
    _debug_log("--- ENTER identifier_request_node ---")
    product_type = state.get("product_type") or "제품"
    latest_user_text = _latest_user_text(state)
    base_msg = (
        f"{product_type} 원격 진단을 위해 시리얼 번호나 "
        "전화 번호를 알려주세요."
    )
    message = _generate_empathetic_response(latest_user_text, base_msg)
    return {
        "messages": [AIMessage(content=message)]
    }


def faq_clarification_node(state: CustomerServiceState) -> dict:
    _debug_log("--- ENTER faq_clarification_node ---")
    product_type = state.get("product_type")
    latest_user_text = _latest_user_text(state)
    location = _serial_location_for(product_type)
    base_msg = (
        f"{product_type or '제품'}의 시리얼 번호는 보통 {location}에서 "
        "확인할 수 있습니다."
    )
    message = _generate_empathetic_response(latest_user_text, base_msg)
    return {
        "messages": [AIMessage(content=message)]
    }


def hrm_check_node(state: CustomerServiceState) -> dict:
    _debug_log("--- ENTER hrm_check_node ---")
    latest_user_text = _latest_user_text(state)
    if not state.get("serial_number") and not state.get("phone_number"):
        base_msg = "원격 진단을 위해 식별 정보가 먼저 필요합니다."
        message = _generate_empathetic_response(latest_user_text, base_msg)
        return {
            "next_node": "identifier_request_node",
            "messages": [AIMessage(content=message)],
        }

    symptom = _symptom_by_id(state.get("product_type"), state.get("symptom_category"))
    base_msg = (
        "원격 진단을 완료했습니다. "
        f"진단 원인은 '{symptom['hrm_cause'] if symptom else '확인된 증상 기반 원인'}'입니다."
    )
    message = _generate_empathetic_response(latest_user_text, base_msg)
    return {
        "hrm_checked": True,
        "hrm_is_connected": True,
        "hrm_error_code": symptom["hrm_error_code"] if symptom else "E00",
        "hrm_cause": symptom["hrm_cause"] if symptom else "확인된 증상 기반 원인",
        "messages": [AIMessage(content=message)],
    }


def rag_solution_node(state: CustomerServiceState) -> dict:
    _debug_log("--- ENTER rag_solution_node ---")
    symptom = _symptom_by_id(state.get("product_type"), state.get("symptom_category"))
    solution = (
        symptom["solution"]
        if symptom
        else f"{state.get('hrm_cause') or '확인된 증상'}에 대한 기본 점검을 진행해 주세요."
    )

    payload = _call_llm_for_json(f"""
        친절한 가전제품 AS 상담원으로서, 고객의 고장 증상에 대해 아래 해결책을 안내하는 부드럽고 자연스러운 대화체 문장을 작성해 주세요.
        반드시 JSON 형식으로 반환하세요.
        형식: {{"response": "안내할 메시지"}}
        해결책: {solution}
    """.strip())
    message = payload.get("response") or f"먼저 다음 조치를 시도해 주세요. {solution}"

    return {
        "rag_solution": solution,
        "messages": [AIMessage(content=message)],
    }


def evaluation_node(state: CustomerServiceState) -> dict:
    _debug_log("--- ENTER evaluation_node ---")
    symptom = _symptom_by_id(state.get("product_type"), state.get("symptom_category"))
    needs_as = bool(symptom and symptom["needs_as"])
    eval_result = "needs_as" if needs_as else "resolved"
    base_msg = (
        "자가 조치로 해결되기 어려운 증상으로 판단되어 AS 접수를 진행하겠습니다."
        if needs_as
        else "안내드린 조치로 해결 가능한 증상으로 판단됩니다."
    )

    payload = _call_llm_for_json(f"""
        친절한 가전제품 AS 상담원으로서, 현재 상황을 고객에게 부드럽고 자연스러운 대화체로 안내해 주세요.
        반드시 JSON 형식으로 반환하세요.
        형식: {{"response": "안내할 메시지"}}
        상황: {base_msg}
    """.strip())
    message = payload.get("response") or base_msg

    return {
        "eval_result": eval_result,
        "messages": [AIMessage(content=message)],
    }


def as_dispatch_node(state: CustomerServiceState) -> dict:
    _debug_log("--- ENTER as_dispatch_node ---")
    product_type = state.get("product_type") or "제품"
    model_name = state.get("model_name") or "모델 미확인"
    symptom = _symptom_by_id(state.get("product_type"), state.get("symptom_category"))
    symptom_label = symptom["label"] if symptom else "확인된 증상"
    
    base_msg = (
        f"{product_type}({model_name}) AS 접수가 완료되었습니다. "
        f"접수 증상은 '{symptom_label}'이며, 담당 엔지니어가 순차적으로 연락드릴 예정입니다."
    )
    
    payload = _call_llm_for_json(f"""
        친절한 가전제품 AS 상담원으로서, 고객에게 AS 접수 완료를 안내하는 부드럽고 자연스러운 대화체 문장을 작성해 주세요.
        반드시 JSON 형식으로 반환하세요.
        형식: {{"response": "안내할 메시지"}}
        안내할 내용: {base_msg}
    """.strip())
    message = payload.get("response") or base_msg

    return {
        "messages": [
            AIMessage(content=message)
        ]
    }


def human_handoff_node(state: CustomerServiceState) -> dict:
    _debug_log("--- ENTER human_handoff_node ---")
    product_type = state.get("product_type") or "제품 미확인"
    model_name = state.get("model_name") or "모델 미확인"
    issue_desc = state.get("user_issue_desc") or "증상 미확인"
    reason = state.get("human_handoff_reason") or "자동 상담으로 증상 확정이 어렵습니다."
    return {
        "messages": [
            AIMessage(
                content=(
                    "정확한 상담을 위해 사람 상담원에게 연결하겠습니다. "
                    f"제품: {product_type}, 모델명: {model_name}, "
                    f"현재까지 확인한 내용: {issue_desc}. "
                    f"전환 사유: {reason}"
                )
            )
        ]
    }


def conversation_end_node(state: CustomerServiceState) -> dict:
    _debug_log("--- ENTER conversation_end_node ---")
    base_msg = "이용해 주셔서 감사합니다. 좋은 하루 보내세요."
    latest_user_text = _latest_user_text(state)
    message = _generate_empathetic_response(latest_user_text, base_msg)
    return {
        "messages": [
            AIMessage(content=message)
        ]
    }


def route_next_node(state: CustomerServiceState) -> str:
    return state.get("next_node", END)


def route_after_product_info(state: CustomerServiceState) -> str:
    if state.get("product_type"):
        return "router_node"
    return END


def route_after_model_info(state: CustomerServiceState) -> str:
    if state.get("model_name"):
        return "router_node"
    return END


def route_after_symptom_clarification(state: CustomerServiceState) -> str:
    if state.get("human_handoff_reason"):
        return "human_handoff_node"
    if state.get("symptom_category"):
        return "router_node"
    return END


def build_customer_service_graph():
    workflow = StateGraph(CustomerServiceState)

    workflow.add_node("router_node", router_node)
    workflow.add_node("product_info_node", product_info_node)
    workflow.add_node("model_info_node", model_info_node)
    workflow.add_node("symptom_clarification_node", symptom_clarification_node)
    workflow.add_node("identifier_request_node", identifier_request_node)
    workflow.add_node("faq_clarification_node", faq_clarification_node)
    workflow.add_node("hrm_check_node", hrm_check_node)
    workflow.add_node("rag_solution_node", rag_solution_node)
    workflow.add_node("evaluation_node", evaluation_node)
    workflow.add_node("as_dispatch_node", as_dispatch_node)
    workflow.add_node("human_handoff_node", human_handoff_node)
    workflow.add_node("conversation_end_node", conversation_end_node)

    workflow.set_entry_point("router_node")
    workflow.add_conditional_edges(
        "router_node",
        route_next_node,
        {
            "product_info_node": "product_info_node",
            "model_info_node": "model_info_node",
            "symptom_clarification_node": "symptom_clarification_node",
            "identifier_request_node": "identifier_request_node",
            "faq_clarification_node": "faq_clarification_node",
            "hrm_check_node": "hrm_check_node",
            "rag_solution_node": "rag_solution_node",
            "evaluation_node": "evaluation_node",
            "as_dispatch_node": "as_dispatch_node",
            "human_handoff_node": "human_handoff_node",
            "conversation_end_node": "conversation_end_node",
            END: END,
        },
    )
    workflow.add_conditional_edges(
        "product_info_node",
        route_after_product_info,
        {"router_node": "router_node", END: END},
    )
    workflow.add_conditional_edges(
        "model_info_node",
        route_after_model_info,
        {"router_node": "router_node", END: END},
    )
    workflow.add_conditional_edges(
        "symptom_clarification_node",
        route_after_symptom_clarification,
        {
            "router_node": "router_node",
            "human_handoff_node": "human_handoff_node",
            END: END,
        },
    )
    workflow.add_edge("hrm_check_node", "router_node")
    workflow.add_edge("rag_solution_node", "router_node")
    workflow.add_edge("evaluation_node", "router_node")

    workflow.add_edge("identifier_request_node", END)
    workflow.add_edge("faq_clarification_node", END)
    workflow.add_edge("as_dispatch_node", END)
    workflow.add_edge("human_handoff_node", END)
    workflow.add_edge("conversation_end_node", END)

    return workflow.compile()


graph = build_customer_service_graph()
agent = graph


@lru_cache(maxsize=1)
def get_agent_executor():
    return graph
