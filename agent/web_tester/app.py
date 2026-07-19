"""UI-only web server (local dev). For tester deployment use ``host.py`` instead.

See ``agent.web_tester.host`` — one process serves both the chat page and
the agent WebSocket so testers only need a browser URL.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_WS_URL = os.getenv(
    "AI_CALL_AGENT_WS_URL", "ws://127.0.0.1:8901/ws/web-tester"
)
DEFAULT_PORT = int(os.getenv("AI_CALL_AGENT_WEB_TESTER_PORT", "8902"))

app = FastAPI(title="AS Agent Web Tester", docs_url=None, redoc_url=None)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/health")
async def health():
    return {"status": "ok", "role": "web_tester"}


@app.get("/config")
async def config():
    """Expose defaults so the page can pre-fill settings without hard-coding."""
    return {
        "default_ws_url": DEFAULT_WS_URL,
        "hint": "에이전트 서버(agent.main)가 먼저 실행 중이어야 합니다.",
    }


@app.get("/")
async def index():
    index_path = STATIC_DIR / "index.html"
    if index_path.is_file():
        return FileResponse(index_path, media_type="text/html; charset=utf-8")
    return HTMLResponse(
        "<h1>web_tester static files missing</h1>",
        status_code=500,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "agent.web_tester.app:app",
        host="0.0.0.0",
        port=DEFAULT_PORT,
        reload=False,
    )
