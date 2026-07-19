# AI Call Agent Demo

Real-time AI call center demo code.

## Files

- `main.py`: FastAPI app, WebSocket endpoint, orchestration
- `agent.py`: LangGraph agent
- `retriever.py`: PDF-based RAG retriever
- `tools.py`: retriever tool wrapper
- `audio_processing.py`: VAD-based utterance segmentation
- `demo_client.py`: simple WebSocket demo client
- `data/product_manual.pdf`: sample manual

## Run

1. Install dependencies

```powershell
pip install -r agent\requirements.txt
```

2. Start the server

```powershell
python -m agent.main
```

3. Run the demo client

```powershell
python -m agent.demo_client
```

For a dependency-light demo, you can disable RAG and Ollama:

```powershell
$env:AI_CALL_AGENT_DISABLE_RAG="1"
$env:AI_CALL_AGENT_DISABLE_OLLAMA="1"
python -m agent.main
```

## WebSocket

- Endpoint: `ws://localhost:8000/ws/demo-client`
- Audio input: 16kHz / 16-bit mono PCM binary chunks
- Demo shortcut: JSON text `{"type":"demo_utterance","text":"..."}` or `"__demo_utterance__"`
- Output: JSON events

## Notes

- STT/TTS are mocked for the demo.
- The LLM is configured to use local Ollama model `repair-agent`.
- RAG uses `BAAI/bge-m3` and FAISS.
