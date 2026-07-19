/* global fetch */

let state = {
  index: 0,
  digitBuffer: "",
  digitTimer: null,
  currentFn: "",
};

const zoom = {
  scale: 1,
  tx: 0,
  ty: 0,
  minS: 0.05,
  maxS: 24,
  userAdjusted: false,
};

let panDrag = null;

function $(id) {
  return document.getElementById(id);
}

function clampScale(s) {
  return Math.min(zoom.maxS, Math.max(zoom.minS, s));
}

function applyMapTransform() {
  const el = $("map-transform");
  if (!el) return;
  el.style.transform = `translate(${zoom.tx}px, ${zoom.ty}px) scale(${zoom.scale})`;
}

function fitMapToViewport() {
  const vp = $("map-viewport");
  const img = $("map-img");
  if (!vp || !img) return;
  const iw = img.naturalWidth;
  const ih = img.naturalHeight;
  if (!iw || !ih) return;
  const vw = vp.clientWidth;
  const vh = vp.clientHeight;
  if (vw < 2 || vh < 2) return;
  const s = Math.min(vw / iw, vh / ih);
  zoom.scale = s;
  zoom.tx = (vw - iw * s) / 2;
  zoom.ty = (vh - ih * s) / 2;
  zoom.userAdjusted = false;
  applyMapTransform();
}

function zoomAboutPoint(factor, mx, my) {
  const prev = zoom.scale;
  const next = clampScale(prev * factor);
  const r = next / prev;
  zoom.tx = mx - r * (mx - zoom.tx);
  zoom.ty = my - r * (my - zoom.ty);
  zoom.scale = next;
  zoom.userAdjusted = true;
  applyMapTransform();
}

function zoomAboutCenter(factor) {
  const vp = $("map-viewport");
  if (!vp) return;
  const mx = vp.clientWidth / 2;
  const my = vp.clientHeight / 2;
  zoomAboutPoint(factor, mx, my);
}

let resizeFitTimer = null;
function scheduleFitIfNotUser() {
  if (zoom.userAdjusted) return;
  clearTimeout(resizeFitTimer);
  resizeFitTimer = setTimeout(() => fitMapToViewport(), 120);
}

function setupMapImage(url, useBust) {
  const img = $("map-img");
  const bust = useBust ? (url.includes("?") ? "&" : "?") + "t=" + Date.now() : "";
  const finalUrl = url + bust;

  const onload = () => {
    fitMapToViewport();
    img.removeEventListener("load", onload);
  };
  img.addEventListener("load", onload);
  img.src = finalUrl;
  if (img.complete && img.naturalWidth) {
    onload();
  }
}

function initZoomPan() {
  const vp = $("map-viewport");
  const stage = $("stage-map");
  if (!vp || !stage || stage.dataset.zoomBound) return;
  stage.dataset.zoomBound = "1";

  /* 마우스 휠: 이미지 칸(stage-map) 전체에 매핑(path-note 포함). 컨트롤 줄은 제외 */
  stage.addEventListener(
    "wheel",
    (e) => {
      if (e.target.closest && e.target.closest(".map-controls")) return;
      e.preventDefault();
      const rect = vp.getBoundingClientRect();
      let mx = e.clientX - rect.left;
      let my = e.clientY - rect.top;
      if (mx < 0 || mx > rect.width || my < 0 || my > rect.height) {
        mx = rect.width / 2;
        my = rect.height / 2;
      }
      const dy = e.deltaY;
      const factor = dy > 0 ? 1 / 1.12 : 1.12;
      zoomAboutPoint(factor, mx, my);
    },
    { passive: false }
  );

  vp.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    vp.setPointerCapture(e.pointerId);
    vp.classList.add("dragging");
    panDrag = {
      pid: e.pointerId,
      sx: e.clientX,
      sy: e.clientY,
      stx: zoom.tx,
      sty: zoom.ty,
    };
    zoom.userAdjusted = true;
  });

  vp.addEventListener("pointermove", (e) => {
    if (!panDrag || e.pointerId !== panDrag.pid) return;
    const dx = e.clientX - panDrag.sx;
    const dy = e.clientY - panDrag.sy;
    zoom.tx = panDrag.stx + dx;
    zoom.ty = panDrag.sty + dy;
    applyMapTransform();
  });

  const endPan = (e) => {
    if (!panDrag || e.pointerId !== panDrag.pid) return;
    vp.releasePointerCapture(e.pointerId);
    vp.classList.remove("dragging");
    panDrag = null;
  };
  vp.addEventListener("pointerup", endPan);
  vp.addEventListener("pointercancel", endPan);

  new ResizeObserver(() => scheduleFitIfNotUser()).observe(vp);
  window.addEventListener("resize", () => scheduleFitIfNotUser());

  $("zoom-in").addEventListener("click", () => zoomAboutCenter(1.15));
  $("zoom-out").addEventListener("click", () => zoomAboutCenter(1 / 1.15));
  $("zoom-reset").addEventListener("click", () => {
    zoom.userAdjusted = false;
    fitMapToViewport();
  });
}

const LAYOUT_MIN_MAP = 160;
const LAYOUT_MIN_TEXT = 200;

function initLayoutResizer() {
  const main = document.querySelector(".layout-main");
  const resizer = $("layout-resizer");
  if (!main || !resizer) return;

  function applySplitFromClientX(clientX) {
    const rect = main.getBoundingClientRect();
    const rw = resizer.offsetWidth;
    let mapW = clientX - rect.left - rw / 2;
    const maxMap = rect.width - rw - LAYOUT_MIN_TEXT;
    mapW = Math.max(LAYOUT_MIN_MAP, Math.min(mapW, maxMap));
    main.style.gridTemplateColumns = `${mapW}px ${rw}px minmax(0, 1fr)`;
  }

  resizer.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    if (resizer.offsetParent === null) return;
    e.preventDefault();
    resizer.setPointerCapture(e.pointerId);
    resizer.classList.add("dragging");

    const pid = e.pointerId;

    const onMove = (ev) => {
      if (ev.pointerId !== pid) return;
      applySplitFromClientX(ev.clientX);
      scheduleFitIfNotUser();
    };

    const onEnd = (ev) => {
      if (ev.pointerId !== pid) return;
      resizer.releasePointerCapture(ev.pointerId);
      resizer.classList.remove("dragging");
      resizer.removeEventListener("pointermove", onMove);
      resizer.removeEventListener("pointerup", onEnd);
      resizer.removeEventListener("pointercancel", onEnd);
      scheduleFitIfNotUser();
    };

    resizer.addEventListener("pointermove", onMove);
    resizer.addEventListener("pointerup", onEnd);
    resizer.addEventListener("pointercancel", onEnd);
  });
}

function fillSelect(el, values, withAll = true) {
  el.innerHTML = "";
  if (withAll) {
    const o = document.createElement("option");
    o.value = "";
    o.textContent = "(전체)";
    el.appendChild(o);
  }
  for (const v of values) {
    const o = document.createElement("option");
    o.value = v;
    o.textContent = v;
    el.appendChild(o);
  }
}

function queryParams() {
  const p = new URLSearchParams();
  const model = $("filter-model").value;
  const g53 = $("filter-g53").value;
  const cat = $("filter-cat").value;
  const memoOnly = $("filter-memo-only").checked;
  if (model) p.set("model", model);
  if (g53) p.set("grade53_category", g53);
  if (cat) p.set("category", cat);
  if (memoOnly) p.set("memo_only", "1");
  p.set("index", String(state.index));
  return p;
}

async function loadMeta() {
  const r = await fetch("/api/meta");
  const j = await r.json();
  fillSelect($("filter-model"), j.models);
  fillSelect($("filter-g53"), j.grade53_categories);
  fillSelect($("filter-cat"), j.categories);
}

async function browse() {
  const r = await fetch("/api/browse?" + queryParams().toString());
  const j = await r.json();
  $("upper-text").textContent = j.upper_text || "";
  $("lower-text").textContent = j.lower_text || "";
  $("nav-label").textContent =
    j.total > 0 ? `${j.index + 1} / ${j.total}` : "0 / 0";
  $("path-note").textContent = j.fn
    ? `fn: ${j.fn}\n${j.path_note || ""}`
    : "(표시할 행 없음)";
  state.currentFn = j.fn || "";
  $("memo-body").value = j.memo || "";
  $("memo-status").textContent = "";

  zoom.userAdjusted = false;
  if (j.image_url) {
    setupMapImage(j.image_url, true);
  } else {
    setupMapImage("/static/placeholder.png", true);
  }
}

function scheduleDigit(ch) {
  state.digitBuffer += ch;
  if (state.digitTimer) clearTimeout(state.digitTimer);
  state.digitTimer = setTimeout(() => {
    state.digitBuffer = "";
  }, 900);
}

async function jumpToOneBased(n) {
  if (!Number.isFinite(n) || n < 1) return;
  state.index = n - 1;
  await browse();
}

async function saveMemo() {
  const body = $("memo-body").value;
  const fn = state.currentFn;
  if (!fn) return;
  $("memo-status").textContent = "저장 중…";
  const r = await fetch("/api/memo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fn, body }),
  });
  const j = await r.json();
  if (j.ok) $("memo-status").textContent = "저장됨";
  else $("memo-status").textContent = j.error || "실패";
}

function inputsFocused() {
  const a = document.activeElement;
  return a && (a.tagName === "TEXTAREA" || a.tagName === "INPUT");
}

document.addEventListener("keydown", async (ev) => {
  if (inputsFocused()) return;
  if (ev.key === "ArrowLeft" || ev.key === "ArrowUp") {
    ev.preventDefault();
    state.index = Math.max(0, state.index - 1);
    await browse();
    return;
  }
  if (ev.key === "ArrowRight" || ev.key === "ArrowDown") {
    ev.preventDefault();
    state.index = state.index + 1;
    await browse();
    return;
  }
  if (/^[0-9]$/.test(ev.key)) {
    scheduleDigit(ev.key);
    return;
  }
  if (ev.key === "Enter" && state.digitBuffer.length > 0) {
    const n = parseInt(state.digitBuffer, 10);
    state.digitBuffer = "";
    await jumpToOneBased(n);
  }
});

$("btn-prev").addEventListener("click", async () => {
  state.index = Math.max(0, state.index - 1);
  await browse();
});
$("btn-next").addEventListener("click", async () => {
  state.index = state.index + 1;
  await browse();
});

["filter-model", "filter-g53", "filter-cat"].forEach((id) => {
  $(id).addEventListener("change", async () => {
    state.index = 0;
    await browse();
  });
});
$("filter-memo-only").addEventListener("change", async () => {
  state.index = 0;
  await browse();
});

$("jump-input").addEventListener("keydown", async (ev) => {
  if (ev.key === "Enter") {
    const n = parseInt($("jump-input").value.trim(), 10);
    $("jump-input").value = "";
    await jumpToOneBased(n);
  }
});

$("btn-save-memo").addEventListener("click", saveMemo);

(async () => {
  initZoomPan();
  initLayoutResizer();
  await loadMeta();
  await browse();
})();
