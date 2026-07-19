# Appliance AS AI Agent Architecture

이 문서는 `agent/` 아래 샘플 코드의 현재 기준 구조를 다른 agent가 빠르게 이해하고 재사용할 수 있도록 정리한 문서입니다.

분석 범위에서 `agent.py`, `agent2.py`, `agent4.py`, `agent_rulepatch.py`, `__pycache__`, 저장된 세션 로그는 제외합니다. 핵심 구현은 `new_agent/`입니다.

## 1. 전체 목적

이 코드는 가전제품 전화 상담의 1차 상담원을 AI agent로 대체하기 위한 샘플입니다.

상담원 agent는 고객의 제품과 문의 내용을 듣고 다음 흐름으로 처리합니다.

```text
단순 사용법/스펙 문의
  -> 제품 매뉴얼 검색
  -> 짧은 자연어 답변

고장/이상 동작 의심
  -> 증상 정리
  -> 원격 진단 HRM 동의 및 식별 정보 확보
  -> HRM 실행
  -> 자가 조치 안내 또는 AS 방문 접수

AI 처리 곤란/반복/강한 불만/고객 요청
  -> 사람 상담원 연결
```

현재 HRM과 AS 접수는 실제 외부 시스템 연동이 아니라 stub입니다. 실서비스 연동 시 해당 도구 구현을 교체하면 됩니다.

## 2. 디렉터리 구조

```text
agent/
├── main.py                  # FastAPI WebSocket 서버 진입점
├── demo_client.py           # 터미널용 WebSocket 테스트 클라이언트
├── retriever.py             # PDF 매뉴얼 기반 RAG retriever
├── tools.py                 # 구형 retriever tool wrapper
├── symptom_catalog.py       # 제품군별 증상 카탈로그
├── requirements.txt         # Python 의존성
├── data/
│   ├── robot_cleaner_manual.pdf
│   └── sessions/            # 종료된 상담 세션 JSON 저장 위치
├── web_tester/              # 브라우저 테스트 UI
│   ├── app.py               # UI-only 서버
│   ├── host.py              # UI + agent WebSocket 통합 서버
│   └── static/
└── new_agent/               # 핵심 agent 구현
    ├── __init__.py          # 공개 진입점: get_agent_executor()
    ├── config.py            # 환경변수, LLM factory, threshold 설정
    ├── state.py             # LangGraph 공유 상태 정의
    ├── monitor.py           # 반복/감정/핸드오프 사전 안전 검사
    ├── prompts.py           # 시스템 프롬프트 생성
    ├── graph.py             # LangGraph 노드/라우팅/상태 반영
    └── tools.py             # LLM이 호출하는 상담 도구들
```

## 3. 실행 흐름

`main.py`가 WebSocket 요청을 받고, 환경변수에 따라 사용할 agent 버전을 고릅니다.

```bash
AI_CALL_AGENT_VERSION=new_agent
```

위 값이 `new_agent`, `new`, `agent5` 중 하나이면 `agent.new_agent.get_agent_executor()`를 사용합니다. 그 외 값은 기존 `agent4`로 fallback합니다.

전체 런타임 흐름은 다음과 같습니다.

```text
Client
  -> WebSocket /ws/{client_id}
  -> main.py
  -> conversation_state에 HumanMessage 추가
  -> agent_executor.ainvoke(conversation_state)
  -> 새 AIMessage 추출
  -> {"type": "agent_response", "text": "..."} 반환
```

## 4. new_agent 핵심 구조

`new_agent`는 LangGraph 기반이며, 큰 노드는 3개입니다.

```text
START
  -> monitor
  -> conversation
  -> finalize 또는 END
```

### monitor

LLM이 답변하기 전에 실행되는 안전망입니다.

주요 역할:

- 최초 세션 ID 생성
- 최근 고객 발화 window 갱신
- 같은 말 반복 감지
- 강한 부정 감정 키워드 감지
- 필요 시 LLM으로 감정/반복 여부 확인
- 사람 상담원 연결 제안에 대한 고객의 yes/no 응답 분류

정상 경로에서는 문자열 비교와 키워드 검사만 수행합니다. 불만이나 반복 신호가 누적될 때만 LLM을 추가 호출합니다.

### conversation

실제 상담 답변을 만드는 노드입니다.

주요 순서:

```text
1. 현재 state로 system prompt 생성
2. LLM에 tools를 bind
3. LLM 응답 생성
4. tool_calls가 있으면 ToolNode 실행
5. 도구 결과 JSON을 파싱해서 state에 반영
6. 도구 호출이 없거나 라운드 한도에 도달하면 턴 종료
```

도구 호출 라운드는 `MAX_TOOL_ROUNDS_PER_TURN`으로 제한됩니다. 기본값은 4입니다.

### finalize

상담이 종료되면 세션을 JSON 파일로 저장합니다.

저장 위치:

```text
agent/data/sessions/{session_id}.json
```

저장 내용:

- 세션 ID
- 종료 시각
- 최종 결과
- 사람 상담원 연결 사유
- 고객 정보
- HRM 결과
- 고객 증상 설명
- AS 예약 정보
- 전체 대화 transcript

## 5. 상태 모델

`new_agent/state.py`의 `CustomerServiceState`가 모든 노드의 공유 상태입니다.

주요 필드는 다음 범주로 나뉩니다.

```text
messages
  대화 이력

session_id
  세션 식별자

고객 정보
  product_type
  model_name
  phone_number
  serial_number

증상/고장 정보
  user_issue_desc
  symptom_category
  symptom_confidence
  symptom_candidates
  symptom_clarification_count

HRM 정보
  hrm_consent
  hrm_decision
  hrm_description

AS 접수 정보
  address
  available_time
  as_booking_confirmed
  as_booking_details

monitor 내부 상태
  recent_user_messages
  sentiment_strikes
  sentiment_summary
  pending_human_handoff_offer

종료 상태
  human_handoff_reason
  final_outcome
  session_persisted
```

프롬프트에는 전체 state를 그대로 넣지 않고, `state_snapshot_for_prompt()`로 상담에 필요한 핵심 값만 추려 넣습니다.

## 6. 프롬프트 구조

`new_agent/prompts.py`는 매 턴 system prompt를 동적으로 생성합니다.

프롬프트는 크게 네 부분입니다.

```text
[역할]
  한국 가전제품 AS 콜센터의 1차 AI 상담원

[현재 통화 상태]
  제품, 모델, 증상, HRM 결과, AS 접수 상태 등

[상담 절차]
  단순 문의 -> 매뉴얼 검색
  고장 의심 -> HRM
  HRM 결과별 분기
  HRM=NotEnough -> 증상 카탈로그 분류
  고객 요청/처리 곤란 -> 사람 상담원 연결

[음성 응답 규칙]
  짧은 한국어 대화체
  한 턴에 하나만 질문 또는 안내
  JSON/표/코드/비음성 요소 금지
  도구 결과를 자연어로 풀어 설명
```

이 agent는 전화 상담을 전제로 하므로, 텍스트 챗봇보다 응답 길이와 형식을 강하게 제한합니다.

## 7. 도구 목록

`new_agent/tools.py`에는 LLM이 호출할 수 있는 도구가 정의되어 있습니다.

### search_manual

제품 매뉴얼을 검색합니다.

현재는 로봇청소기 매뉴얼 PDF가 기본이며, 다른 제품도 fallback으로 같은 매뉴얼을 사용합니다.

반환 예:

```json
{
  "status": "ok",
  "manual": "[매뉴얼 p.3] ..."
}
```

### execute_hrm_check

원격 진단 HRM을 실행하는 stub입니다.

전화번호 또는 시리얼 번호 중 하나가 필요합니다. 현재는 아래 결과 중 하나를 랜덤으로 반환합니다.

```text
Defect
NoDefect/Normal
Unsupported
NotEnough
check_NA
```

실서비스에서는 이 함수를 실제 HRM API 호출로 교체하면 됩니다.

### classify_symptom

고객의 자유 발화 증상 설명을 `symptom_catalog.py`의 증상 ID로 매핑합니다.

반환 상태:

```text
matched
  confidence가 threshold 이상이라 증상을 특정함

low_confidence
  후보는 있지만 추가 질문 필요

unsupported_product
  해당 제품군 카탈로그 없음

missing_input
  증상 설명 부족

error
  분류 중 오류
```

### request_as_dispatch

AS 방문 접수 stub입니다.

필수값:

```text
address
available_time
phone_number
```

성공 시 랜덤 booking ID를 생성합니다.

실서비스에서는 이 함수를 실제 AS 접수 시스템 API 호출로 교체하면 됩니다.

### transfer_to_human

사람 상담원에게 연결합니다.

호출되면 `final_outcome`이 `human_handoff`로 설정되고 세션이 종료됩니다.

### update_customer_info

고객에게서 새 정보를 들었을 때 state에 기록하기 위한 도구입니다.

기록 가능한 값:

```text
product_type
model_name
phone_number
serial_number
address
available_time
user_issue_desc
```

모델명과 시리얼은 대문자로 정규화하고, 전화번호는 간단한 패턴으로 정규화합니다.

## 8. 도구 결과와 state 반영 방식

이 코드의 중요한 설계는 도구가 직접 state를 수정하지 않는다는 점입니다.

도구는 JSON 문자열을 반환하고, `graph.py`의 `apply_tool_state_updates()`가 그 결과를 해석해 state에 반영합니다.

```text
LLM tool call
  -> ToolNode 실행
  -> ToolMessage(JSON string)
  -> apply_tool_state_updates()
  -> CustomerServiceState 업데이트
```

이 방식의 장점:

- 도구를 LangChain `@tool` 함수로 단순하게 유지
- `bind_tools`와 호환
- 도구별 상태 업데이트 로직이 한 곳에 모임
- 도구 단위 테스트가 쉬움

주요 상태 반영:

```text
execute_hrm_check
  -> hrm_consent, hrm_decision, hrm_description

request_as_dispatch
  -> as_booking_confirmed, as_booking_details, final_outcome

transfer_to_human
  -> final_outcome, human_handoff_reason

classify_symptom
  -> symptom_category, symptom_confidence, symptom_candidates,
     symptom_clarification_count

update_customer_info
  -> 고객 슬롯 정보 갱신

search_manual
  -> 상태 변경 없음
```

## 9. 증상 카탈로그

`symptom_catalog.py`는 제품군별 증상 데이터를 담고 있습니다.

현재 포함 제품군:

```text
세탁기
건조기
냉장고
에어컨
로봇청소기
청소기
식기세척기
공기청정기
TV
```

각 증상은 다음 정보를 가집니다.

```text
id
label
description
hrm_error_code
hrm_cause
solution
needs_as
```

`needs_as=true`이면 자가 조치 안내 후 AS 방문 접수로 이어지는 것이 기본 흐름입니다.

## 10. RAG 구조

`retriever.py`는 PDF 매뉴얼을 FAISS retriever로 만드는 코드입니다.

```text
PDF
  -> PyPDFLoader
  -> RecursiveCharacterTextSplitter
  -> HuggingFaceEmbeddings
  -> FAISS
  -> retriever
```

기본 임베딩 모델 경로:

```text
/home/sumyeon/model/bge-m3
```

retriever는 `lru_cache(maxsize=4)`로 캐시됩니다.

## 11. 테스트 도구

### demo_client.py

터미널에서 WebSocket으로 메시지를 보내는 간단한 클라이언트입니다.

예:

```bash
python -m agent.demo_client --interactive
python -m agent.demo_client --text "상담 시작" --text "로봇청소기 충전이 안 돼요"
```

### web_tester

브라우저에서 agent를 테스트하기 위한 UI입니다.

`app.py`:

- 정적 UI만 제공
- 별도 실행 중인 `agent.main` WebSocket에 연결

`host.py`:

- UI와 agent WebSocket을 한 프로세스/한 포트에서 제공
- 외부 테스터에게 URL 하나만 공유할 때 적합

## 12. 주요 환경변수

```text
AI_CALL_AGENT_VERSION
  new_agent 사용 여부

AI_CALL_AGENT_OLLAMA_MODEL
  Ollama 모델명

AI_CALL_AGENT_OLLAMA_BASE_URL
  Ollama 서버 URL

AI_CALL_AGENT_DEBUG_MODE
  디버그 로그 출력 여부

AI_CALL_AGENT_DISABLE_OLLAMA
  LLM 호출 비활성화

AI_CALL_AGENT_DISABLE_RAG
  매뉴얼 검색 비활성화

AI_CALL_AGENT_REPETITION_THRESHOLD
  동일 발화 반복 핸드오프 기준

AI_CALL_AGENT_REPETITION_WINDOW
  반복 검사 window 크기

AI_CALL_AGENT_SENTIMENT_STRIKE_THRESHOLD
  부정 감정 키워드 누적 기준

AI_CALL_AGENT_SYMPTOM_CONFIDENCE_THRESHOLD
  증상 분류 confidence 기준

AI_CALL_AGENT_MAX_SYMPTOM_CLARIFICATION
  증상 추가 질문 최대 횟수

AI_CALL_AGENT_MAX_TOOL_ROUNDS
  한 턴의 tool call round 상한
```

## 13. 실행 예시

서버 실행:

```bash
AI_CALL_AGENT_VERSION=new_agent python -m agent.main
```

브라우저 테스트 서버:

```bash
AI_CALL_AGENT_VERSION=new_agent python -m agent.web_tester.host
```

RAG와 Ollama 없이 흐름만 확인:

```bash
AI_CALL_AGENT_VERSION=new_agent \
AI_CALL_AGENT_DISABLE_RAG=1 \
AI_CALL_AGENT_DISABLE_OLLAMA=1 \
python -m agent.main
```

## 14. 확장 포인트

실서비스로 확장할 때 우선 교체하거나 강화할 지점입니다.

```text
execute_hrm_check
  랜덤 stub -> 실제 HRM API

request_as_dispatch
  랜덤 booking ID -> 실제 AS 접수 시스템

search_manual
  로봇청소기 단일 매뉴얼 -> 제품군별 매뉴얼 매핑

symptom_catalog.py
  Python dict -> DB 또는 관리자 UI

session 저장
  로컬 JSON -> DB, 로그 시스템, 상담 대시보드

WebSocket text
  STT/TTS 연동을 통한 실제 전화 상담 채널
```

## 15. 요약

이 코드에서 실제로 집중해야 할 축은 다음 네 가지입니다.

```text
main.py
  통신 입구

new_agent/
  상담 두뇌

symptom_catalog.py + retriever.py
  상담 지식

demo_client.py + web_tester/
  테스트 도구
```

`new_agent`의 핵심 아이디어는 간단합니다.

```text
Monitor가 위험 상황을 먼저 걸러내고,
Conversation이 LLM과 도구로 상담을 진행하며,
Finalize가 종료된 상담을 저장한다.
```
