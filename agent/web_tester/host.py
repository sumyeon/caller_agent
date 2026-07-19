"""All-in-one server: chat UI + agent WebSocket on a single port.

Run this **once on your server**. Testers only open a browser URL — they do
not install Python or run any local process.

Example::

    $env:AI_CALL_AGENT_VERSION="new_agent"
    python -m agent.web_tester.host

Then share: http://<your-server-ip>:8901/

Environment variables
---------------------
AI_CALL_AGENT_HOST_PORT       default 8901
AI_CALL_AGENT_VERSION         agent4 | new_agent  (same as agent.main)
AI_CALL_AGENT_DEBUG_MODE      0 | 1
(all other AI_CALL_AGENT_* vars apply to the agent itself)
"""

from __future__ import annotations

import os
import sys

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage

from agent.main import extract_final_text, parse_user_text

from .app import STATIC_DIR


DEFAULT_PORT = int(os.getenv("AI_CALL_AGENT_HOST_PORT", "8901"))
DEBUG_MODE = os.getenv("AI_CALL_AGENT_DEBUG_MODE", "0") == "1"

AGENT_VERSION = os.getenv("AI_CALL_AGENT_VERSION", "agent4").lower()
if AGENT_VERSION in ("new_agent", "new", "agent5"):
    from agent.new_agent import get_agent_executor
else:
    from agent.agent4 import get_agent_executor


def _debug_log(msg: str) -> None:
    if DEBUG_MODE:
        print(f"[DEBUG host] {msg}", file=sys.stderr)


app = FastAPI(title="AS Agent Tester (Hosted)", docs_url=None, redoc_url=None)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "role": "hosted_tester",
        "agent_version": AGENT_VERSION,
    }


@app.get("/config")
async def config():
    return {
        "mode": "hosted",
        "auto_connect": True,
        "agent_version": AGENT_VERSION,
        "hint": "페이지를 열면 자동으로 상담에 연결됩니다.",
    }


@app.get("/")
async def index():
    index_path = STATIC_DIR / "index.html"
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await websocket.accept()
    _debug_log(f"WebSocket connected: client_id={client_id}")

    agent_executor = get_agent_executor()
    conversation_state: dict = {"messages": []}

    try:
        while True:
            raw_text = await websocket.receive_text()
            user_text = parse_user_text(raw_text)
            _debug_log(f"USER => {user_text!r}")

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
            _debug_log(f"AGENT => {response_text[:120]!r}...")

            await websocket.send_json(
                {
                    "type": "agent_response",
                    "client_id": client_id,
                    "text": response_text,
                }
            )
    except WebSocketDisconnect:
        _debug_log(f"WebSocket disconnected: client_id={client_id}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "agent.web_tester.host:app",
        host="0.0.0.0",
        port=DEFAULT_PORT,
        reload=False,
    )
