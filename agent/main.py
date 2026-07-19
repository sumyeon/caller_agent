from __future__ import annotations

import json
import sys
import os

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from langchain_core.messages import AIMessage, HumanMessage


AGENT_VERSION = os.getenv("AI_CALL_AGENT_VERSION", "agent4").lower()
if AGENT_VERSION in ("new_agent", "new", "agent5"):
    from .new_agent import get_agent_executor
else:
    from .agent4 import get_agent_executor


DEFAULT_DEMO_TEXT = "상담 시작"

DEBUG_MODE = os.getenv("AI_CALL_AGENT_DEBUG_MODE", "0") == "1"

def _debug_log(msg: str):
    if DEBUG_MODE:
        print(f"[DEBUG] {msg}", file=sys.stderr)  

app = FastAPI(title="Text Customer Service Agent Demo")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await websocket.accept()

    agent_executor = get_agent_executor()
    agent_executor.get_graph().draw_png("/home/sumyeon/padi_robot/agent/agent_workflow2.png")
    conversation_state = {"messages": []}

    try:
        while True:
            raw_text = await websocket.receive_text()
            user_text = parse_user_text(raw_text)
            
            _debug_log(f" ##USER_TEXT## => {user_text}")

            if user_text is None:
                continue

            previous_message_count = len(conversation_state.get("messages", []))
            conversation_state = {
                **conversation_state,
                "messages": [
                    *conversation_state.get("messages", []),
                    HumanMessage(content=user_text),
                ],
            }
            conversation_state = await agent_executor.ainvoke(conversation_state)
            response_text = extract_final_text(
                conversation_state,
                after_index=previous_message_count + 1,
            )

            _debug_log(f" ##AGENT_TEXT## => {response_text}")

            await websocket.send_json(
                {
                    "type": "agent_response",
                    "client_id": client_id,
                    "text": response_text,
                }
            )
    except WebSocketDisconnect:
        return


def parse_user_text(raw_text: str) -> str | None:
    stripped = raw_text.strip()

    if not stripped:
        return None

    if stripped == "__demo_text__":
        return DEFAULT_DEMO_TEXT

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return stripped

    if not isinstance(payload, dict):
        return stripped

    if payload.get("type") != "text":
        return None
    payload_text = str(payload.get("text") or "").strip()
    return payload_text or None


def extract_final_text(agent_result, after_index: int = 0) -> str:
    messages = agent_result.get("messages", [])
    new_ai_messages: list[str] = []
    for message in messages[after_index:]:
        content = getattr(message, "content", "")
        if isinstance(message, AIMessage) and isinstance(content, str) and content.strip():
            new_ai_messages.append(content)
    if new_ai_messages:
        return "\n".join(new_ai_messages)

    for message in reversed(messages):
        content = getattr(message, "content", "")
        if isinstance(message, AIMessage) and isinstance(content, str) and content.strip():
            return content
    return "I could not generate a response. Please try again."


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "agent.main:app",
        host="0.0.0.0",
        port=8901,
        reload=False,
    )
