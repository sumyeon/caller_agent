from __future__ import annotations

import argparse
import asyncio
import json
import sys


DEFAULT_URI = "ws://127.0.0.1:8901/ws/demo-client"
DEFAULT_TEXT = "상담 시작"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Text-only WebSocket demo client.")
    parser.add_argument("--uri", default=DEFAULT_URI)
    parser.add_argument(
        "--text",
        action="append",
        help="Text message to send. Repeat this option to send multiple turns.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Read text messages from stdin until an empty line is entered.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Send queued demo messages and exit without reading follow-up replies.",
    )
    parser.add_argument(
        "--receive-timeout",
        type=float,
        default=600.0,
        help="Seconds to wait for a response after each message.",
    )
    return parser


def should_read_stdin(args: argparse.Namespace) -> bool:
    if args.once:
        return False
    return args.interactive or sys.stdin.isatty()


def require_websockets():
    try:
        import websockets
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency: websockets. Install agent dependencies with "
            "`python -m pip install -r agent\\requirements.txt`, or run this "
            "client with the project environment that already has them installed "
            "(.venv-uv in this workspace)."
        ) from exc
    return websockets


async def send_and_print_response(websocket, text: str, timeout: float):
    await websocket.send(text)
    raw_response = await asyncio.wait_for(websocket.recv(), timeout=timeout)
    print(format_response(raw_response))


def format_response(raw_response: str) -> str:
    try:
        payload = json.loads(raw_response)
    except json.JSONDecodeError:
        return raw_response

    if payload.get("type") == "agent_response":
        return str(payload.get("text") or "")
    return raw_response


async def run_scripted_inputs(websocket, args: argparse.Namespace):
    text_inputs = args.text or [DEFAULT_TEXT]
    for text in text_inputs:
        await send_and_print_response(websocket, text, args.receive_timeout)


async def run_interactive_inputs(websocket, args: argparse.Namespace):
    print("Enter a reply for the agent. Submit an empty line to exit.")
    while True:
        try:
            text = await asyncio.to_thread(input, "> ")
        except EOFError:
            break
        if not text.strip():
            break
        await send_and_print_response(websocket, text.strip(), args.receive_timeout)


async def main():
    args = build_parser().parse_args()
    websockets = require_websockets()
    read_stdin = should_read_stdin(args)

    async with websockets.connect(args.uri, open_timeout=30) as websocket:
        # await run_scripted_inputs(websocket, args)
        if read_stdin:
            await run_interactive_inputs(websocket, args)


if __name__ == "__main__":
    asyncio.run(main())
