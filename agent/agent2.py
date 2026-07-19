from __future__ import annotations

import json
import os
import sys
import numpy as np
from functools import lru_cache

from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain.agents import create_agent #from langgraph.prebuilt import create_react_agent

from .symptom_catalog import SYMPTOM_CATALOG

DEFAULT_OLLAMA_MODEL = os.getenv("AI_CALL_AGENT_OLLAMA_MODEL", "gemma4:31b")
DEBUG_MODE = os.getenv("AI_CALL_AGENT_DEBUG_MODE", "0") == "1"

def _debug_log(msg: str):
    if DEBUG_MODE:
        print(f"[DEBUG] {msg}", file=sys.stderr)  


def build_ollama_chat_model(model: str = DEFAULT_OLLAMA_MODEL, temperature: float = 0):
    from langchain_ollama.chat_models import ChatOllama
    return ChatOllama(model=model, base_url="http://10.88.167.121:11434", temperature=temperature)


# -------------------------------------------------------------------------
# Agent Tools (도구들)
# -------------------------------------------------------------------------

@tool
def search_symptoms(product_type: str) -> str:
    """특정 가전제품(product_type)의 고장 증상 목록을 조회합니다. 
    사용 가능한 제품: 로봇청소기, 식기세척기, 공기청정기, 냉장고, 세탁기, 건조기, 에어컨, 청소기, TV.
    고객의 증상을 분류하고 확인하기 전, 이 도구를 호출하여 정확한 증상 ID(id)와 상세 설명을 파악하세요."""
    _debug_log(f"Tool called: search_symptoms(product_type='{product_type}')")
    
    if product_type not in SYMPTOM_CATALOG:
        return json.dumps({"error": f"'{product_type}'에 대한 증상 정보가 없습니다."}, ensure_ascii=False)
    
    return json.dumps(SYMPTOM_CATALOG[product_type], ensure_ascii=False)


@tool
def execute_hrm_check(product_type: str, symptom_id: str, serial_number: str = "", phone_number: str = "") -> str:
    """원격 진단(HRM)을 수행하여 에러 코드, 고장 원인, 해결책, AS 방문 필요 여부(needs_as)를 확인합니다.
    사전에 반드시 고객에게 시리얼 번호(S/N) 또는 전화번호를 물어보고 획득해야만 실행할 수 있습니다."""
    _debug_log(f"Tool called: execute_hrm_check(product='{product_type}', symptom='{symptom_id}', sn='{serial_number}', phone='{phone_number}')")
    
    if not serial_number and not phone_number:
        return json.dumps({"error": "원격 진단을 위해 시리얼 번호나 전화번호가 필요합니다. 고객에게 해당 정보를 요청하세요."}, ensure_ascii=False)
    
    symptoms = SYMPTOM_CATALOG.get(product_type, [])
    sym_id_list = [sym['id'] for sym in symptoms]

    if symptom_id not in sym_id_list:
        return json.dumps({"error": f"유효하지 않은 symptom_id ({symptom_id}) 입니다."}, ensure_ascii=False)
    sym_id_list.extend([symptom_id] * int(len(symptoms) * 0.7))  # sym_id_list에 타겟 symptom_id는 70% 확률로 추가

    random_symptom_id = np.random.choice(sym_id_list, size=1)[0]
    for sym in symptoms:
        if sym["id"] == random_symptom_id:
            return json.dumps({
                "status": "success",
                "hrm_error_code": sym["hrm_error_code"],
                "hrm_cause": sym["hrm_cause"],
                "solution": sym["solution"],
                "needs_as": sym["needs_as"]
            }, ensure_ascii=False)
            
    


@tool
def request_as_dispatch(product_type: str, model_name: str, symptom_id: str) -> str:
    """AS 기사 방문 접수를 처리합니다.
    execute_hrm_check 도구의 결과에서 'needs_as'가 true일 때, 고객에게 안내한 후 이 도구를 호출하여 방문을 접수하세요."""
    _debug_log(f"Tool called: request_as_dispatch(product='{product_type}', model='{model_name}', symptom='{symptom_id}')")
    
    return json.dumps({
        "status": "success", 
        "message": f"{product_type}({model_name}) AS 방문 접수가 성공적으로 완료되었습니다."
    }, ensure_ascii=False)


@tool
def transfer_to_human(reason: str) -> str:
    """사람 상담원 연결을 요청합니다. 
    대화로 증상 파악이 지속적으로 실패하거나, 기계가 해결할 수 없는 문제를 묻거나, 고객이 사람 상담원을 요구할 때 호출하세요."""
    _debug_log(f"Tool called: transfer_to_human(reason='{reason}')")
    
    return json.dumps({
        "status": "success",
        "message": f"상담원 연결이 요청되었습니다. 사유: {reason}"
    }, ensure_ascii=False)


# RAG 리트리버를 한 번만 로드하여 보관할 전역 변수
_retriever_instance = None

def _get_retriever():
    global _retriever_instance
    if _retriever_instance is None:
        pdf_path = os.getenv("MANUAL_PDF_PATH", "/home/sumyeon/padi_robot/agent/data/robot_cleaner_manual.pdf") 
        from .retriever import setup_retriever
        _retriever_instance = setup_retriever(pdf_path)
    return _retriever_instance


@tool
def search_manual(query: str) -> str:
    """가전제품 매뉴얼, 사용법, 스펙, 에러 코드 해결 방법 등의 정보를 검색할 때 이 도구를 호출하세요."""
    _debug_log(f"Tool called: search_manual(query='{query}')")
    
    retriever = _get_retriever()
    
    docs = retriever.invoke(query)
    
    if not docs:
        _debug_log("RAG Search Result: 검색된 문서가 없습니다.")
        return "해당 내용을 매뉴얼에서 찾을 수 없습니다."
        
    results = []
    for i, doc in enumerate(docs):
        # PyPDFLoader는 기본적으로 metadata에 'page' 속성을 0부터 시작하는 인덱스로 갖습니다.
        page_num = doc.metadata.get('page', '알 수 없음')
        if isinstance(page_num, int):
            page_num += 1  # 사람이 읽기 편하도록 1페이지부터 시작
            
        content = doc.page_content.replace('\n', ' ').strip()
        
        # 디버그 콘솔에 로깅 (어떤 페이지에서 어떤 내용을 가져왔는지 파악)
        _debug_log(f"RAG Chunk [{i+1}] Page {page_num}: {content[:100]}...")
        
        # LLM에게 제공할 텍스트에 페이지 정보 포함
        results.append(f"[매뉴얼 페이지: {page_num}]\n{content}")
        
    return json.dumps({
        "status": "success", 
        "manual": f"{"\n\n".join(results)}"
    }, ensure_ascii=False)

# -------------------------------------------------------------------------
# System Prompt
# -------------------------------------------------------------------------
def get_system_prompt() -> str:
    return """당신은 가전제품 AS를 담당하는 친절하고 전문적인 AI 전화 상담원입니다.
    고객의 궁금증과 문제를 해결하기 위해 다음과 같은 규칙과 순서로 대화를 진행하세요.
    모든 출력은 고객과 전화로 이야기 중임을 고려해 자연스러운 대화체로 작성해야 함을 명심하세요.

    [상담 절차]
    1. 제품 파악: 가장 먼저 고객이 궁금해 하는 제품 종류(예: 세탁기, TV 등)와 모델명을 확인하세요. 
    2. 증상 파악: 고객이 불편해 하는 점을 파악하세요. 혹시, 불편한 점이 아니라 제품에 대한 단순 문의는 `search_manual` 도구로 또는 상식적인 질문은 상식으로 답변하세요.
                만약 불편해 하는 점이 없다면 상담을 종료해도 됩니다.
    3. 증상 검색: 고객이 불편해 하는 점을 `search_symptoms` 도구를 호출하여 주요 증상 목록에 있는지 비교 합니다. 
    4. 증상 구체화: 검색된 증상 목록을 참고하여, 고객의 증상이 정확히 무엇인지 구체적인 질문을 던지세요. 증상 ID(symptom_id)를 특정할 수 있을 때까지 대화를 유도하세요.
    5. 식별 정보 요청: 증상이 확정되면, 원격 진단을 위해 고객의 전화번호나 시리얼 번호를 물어보세요. (예: "정확한 진단을 위해 시리얼 번호나 전화번호를 알려주시겠어요?")
    6. 원격 진단(HRM) 실행: 식별 정보를 얻으면 즉시 `execute_hrm_check` 도구를 호출하세요. 호출 결과가 식별 정보 증상과 일치하면 7. 진단 결과 안내로 진행하세요.
                호출 결과가 식별 정보와 틀리면 9. 사람 상담원에게 연결하도록 하세요.
    7. 진단 결과 안내: 원격 진단 도구가 반환한 해결책(solution) 또는 RAG 도구로 검색된 내용을 바탕으로 고객이 직접 해볼 수 있는 조치 방법을 친절하게 설명하세요.
    8. AS 접수: 원격 진단 결과에서 AS 기사 방문이 필요하다(needs_as=true)고 나오면, `request_as_dispatch` 도구를 호출하여 접수하고 고객에게 안내하세요.
    9. 사람 상담원 연결: 대화가 맴돌거나 파악이 불가능할 때는 `transfer_to_human` 도구를 호출하세요.

    [기본 규칙]
    - 고객이 불편을 이야기하면 고객의 불편에 먼저 공감하는 부드러운 대화체로 답변하세요.
    - 한 번에 너무 많은 질문을 쏟아내지 말고, 한 번의 턴에 하나의 질문만 자연스럽게 하세요.
    - 당신이 내부적으로 도구를 호출한 결과의 JSON 원문 등을 고객에게 그대로 노출하지 말고, 읽기 쉬운 문장으로 풀어서 설명하세요.
    - 매뉴얼 검색 도구(`search_manual`)를 통해 얻은 정보로 답변할 때는 "매뉴얼 N페이지에 따르면~" 과 같이 고객에게 출처를 함께 안내하여 신뢰도를 높이세요.
    - 대화 도중에 제품에 대한 상세 또는 구체적인 정보가 필요하면 `search_manual` 도구를 사용하여 관련 정보를 얻어 진행하세요.
    - 사용자의 너무 흥분하거나, 화가 나거나, 동일한 대화가 3회 이상 반복되면 9. 사람 상담원 연결 로 진행하세요.
"""


# -------------------------------------------------------------------------
# Agent Executor
# -------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_agent_executor():
    llm = build_ollama_chat_model()
    
    # 첫 RAG 검색 시 발생하는 엄청난 지연(Latency)을 막기 위해, 에이전트 초기화 시점에 리트리버를 미리 로드(Pre-warm)합니다.
    _get_retriever()

    # 에이전트가 사용할 도구 목록 구성
    tools = [search_symptoms, execute_hrm_check, request_as_dispatch, transfer_to_human, search_manual]

    # LangGraph의 내장 ReAct Agent 구조를 사용하여 그래프를 생성합니다.
    # 이 그래프는 단일 LLM 노드와 Tool 노드로 이루어지며, 상태 객체로 MessagesState({"messages": [...]})를 가집니다.
    agent_executor = create_agent(  # create_react_agent(
        llm,
        tools=tools,
        system_prompt=get_system_prompt()
    )
    
    return agent_executor