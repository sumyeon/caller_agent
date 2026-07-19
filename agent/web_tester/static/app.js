(() => {
  "use strict";

  const STORAGE_KEY = "as_agent_web_tester_v1";

  const chatLog = document.getElementById("chatLog");
  const wsUrlInput = document.getElementById("wsUrl");
  const clientIdInput = document.getElementById("clientId");
  const reconnectBtn = document.getElementById("reconnectBtn");
  const newSessionBtn = document.getElementById("newSessionBtn");
  const messageForm = document.getElementById("messageForm");
  const messageInput = document.getElementById("messageInput");
  const sendBtn = document.getElementById("sendBtn");
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  const settingsHint = document.getElementById("settingsHint");

  let socket = null;
  let waitingForReply = false;
  let typingEl = null;
  let hostedMode = true;
  let autoConnect = true;

  function loadSettings() {
    try {
      return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    } catch {
      return {};
    }
  }

  function saveSettings() {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        clientId: clientIdInput.value.trim(),
      })
    );
  }

  function randomClientId() {
    return `tester-${Math.random().toString(36).slice(2, 10)}`;
  }

  function defaultWsUrl(clientId) {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const encoded = encodeURIComponent(clientId);
    return `${protocol}//${window.location.host}/ws/${encoded}`;
  }

  function setStatus(kind, text) {
    statusDot.className = `status-dot ${kind}`;
    statusText.textContent = text;
  }

  function setComposerEnabled(enabled) {
    messageInput.disabled = !enabled || waitingForReply;
    sendBtn.disabled = !enabled || waitingForReply;
    document.querySelectorAll(".chip").forEach((btn) => {
      btn.disabled = !enabled || waitingForReply;
    });
  }

  function scrollToBottom() {
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function formatTime(date = new Date()) {
    return date.toLocaleTimeString("ko-KR", {
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function appendMessage(role, text, metaLabel) {
    const el = document.createElement("div");
    el.className = `message ${role}`;
    if (metaLabel) {
      const meta = document.createElement("span");
      meta.className = "message-meta";
      meta.textContent = `${metaLabel} · ${formatTime()}`;
      el.appendChild(meta);
    }
    const body = document.createElement("div");
    body.textContent = text;
    el.appendChild(body);
    chatLog.appendChild(el);
    scrollToBottom();
    return el;
  }

  function showTyping() {
    hideTyping();
    typingEl = document.createElement("div");
    typingEl.className = "typing";
    typingEl.textContent = "상담원이 답변 중입니다…";
    chatLog.appendChild(typingEl);
    scrollToBottom();
  }

  function hideTyping() {
    if (typingEl) {
      typingEl.remove();
      typingEl = null;
    }
  }

  function setWaiting(wait) {
    waitingForReply = wait;
    if (wait) {
      showTyping();
    } else {
      hideTyping();
    }
    setComposerEnabled(socket && socket.readyState === WebSocket.OPEN);
  }

  function sendText(text) {
    const trimmed = text.trim();
    if (!trimmed || !socket || socket.readyState !== WebSocket.OPEN) {
      return;
    }
    if (waitingForReply) {
      return;
    }

    appendMessage("user", trimmed, "나");
    socket.send(JSON.stringify({ type: "text", text: trimmed }));
    setWaiting(true);
    messageInput.value = "";
    messageInput.focus();
  }

  function handleAgentPayload(raw) {
    let payload;
    try {
      payload = JSON.parse(raw);
    } catch {
      appendMessage("agent", raw, "상담원");
      return;
    }

    if (payload.type === "agent_response") {
      appendMessage("agent", String(payload.text || ""), "상담원");
      return;
    }

    appendMessage("system", raw, "시스템");
  }

  function disconnect() {
    if (socket) {
      socket.close();
      socket = null;
    }
  }

  function connect() {
    if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) {
      return;
    }

    const clientId = clientIdInput.value.trim() || randomClientId();
    clientIdInput.value = clientId;
    saveSettings();

    const url = hostedMode
      ? defaultWsUrl(clientId)
      : wsUrlInput.value.trim() || defaultWsUrl(clientId);
    wsUrlInput.value = url;

    setStatus("connecting", "연결 중…");
    setComposerEnabled(false);
    newSessionBtn.disabled = true;

    socket = new WebSocket(url);

    socket.addEventListener("open", () => {
      setStatus("connected", "연결됨");
      newSessionBtn.disabled = false;
      setComposerEnabled(true);
      if (!chatLog.dataset.connectedOnce) {
        appendMessage(
          "system",
          "AI 상담원과 연결되었습니다. 아래 예시 버튼을 누르거나 직접 메시지를 입력해 보세요.",
          "안내"
        );
        chatLog.dataset.connectedOnce = "1";
      }
    });

    socket.addEventListener("message", (event) => {
      setWaiting(false);
      handleAgentPayload(event.data);
    });

    socket.addEventListener("close", () => {
      setWaiting(false);
      setStatus("disconnected", "연결 끊김");
      setComposerEnabled(false);
      newSessionBtn.disabled = true;
      socket = null;
      appendMessage(
        "system",
        "연결이 끊어졌습니다. 잠시 후 자동으로 다시 연결을 시도합니다.",
        "시스템"
      );
      if (hostedMode && autoConnect) {
        window.setTimeout(connect, 2500);
      }
    });

    socket.addEventListener("error", () => {
      setWaiting(false);
      setStatus("error", "연결 오류");
      appendMessage(
        "error",
        "서버 연결에 실패했습니다. 잠시 후 다시 시도합니다.",
        "오류"
      );
    });
  }

  function resetSession() {
    disconnect();
    clientIdInput.value = randomClientId();
    saveSettings();
    chatLog.innerHTML = "";
    delete chatLog.dataset.connectedOnce;
    connect();
  }

  async function bootstrap() {
    const saved = loadSettings();

    try {
      const res = await fetch("/config");
      if (res.ok) {
        const cfg = await res.json();
        hostedMode = cfg.mode === "hosted" || cfg.auto_connect === true;
        autoConnect = cfg.auto_connect !== false;
        if (cfg.hint) {
          settingsHint.textContent = cfg.hint;
        }
      }
    } catch {
      hostedMode = true;
    }

    clientIdInput.value = saved.clientId || randomClientId();
    wsUrlInput.value = defaultWsUrl(clientIdInput.value);

    if (hostedMode) {
      connect();
    } else {
      appendMessage(
        "system",
        "연결 버튼을 눌러 대화를 시작하세요.",
        "안내"
      );
    }
  }

  reconnectBtn.addEventListener("click", () => {
    disconnect();
    window.setTimeout(connect, 200);
  });
  newSessionBtn.addEventListener("click", resetSession);

  messageForm.addEventListener("submit", (event) => {
    event.preventDefault();
    sendText(messageInput.value);
  });

  messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendText(messageInput.value);
    }
  });

  document.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      sendText(btn.dataset.text || "");
    });
  });

  bootstrap();
})();
