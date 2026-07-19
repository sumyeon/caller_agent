"""
Flask server for the map viewer. Run from repo root:

  pip install -r map_viewer/requirements.txt
  py -3 -m map_viewer.server

  Debug: MAP_VIEWER_DEBUG=1 (Unix) or PowerShell: $env:MAP_VIEWER_DEBUG='1'; py -3.12 -m map_viewer
  LAN access: default bind is 0.0.0.0 (all interfaces). Local-only: MAP_VIEWER_HOST=127.0.0.1
  Port: MAP_VIEWER_PORT=8765 (default). Allow the port in Windows Firewall if others cannot connect.

  Clear all memo rows (console only): py -3.12 -m map_viewer.reset_memos

Only files under map_viewer/ are part of this tool; map code is imported from the repo `map/` package.
"""
from __future__ import annotations

import os
import socket
import sys
from pathlib import Path
from urllib.parse import quote

MAP_VIEWER_ROOT = Path(__file__).resolve().parent
REPO_ROOT = MAP_VIEWER_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flask import Flask, jsonify, request, send_file, send_from_directory  # noqa: E402
from map_viewer.data_pipeline import load_frames  # noqa: E402
from map_viewer.display_blocks import (  # noqa: E402
    build_lower_panel_lines,
    build_upper_panel_lines,
    capture_blockage_print,
    capture_om_print_summary,
    compute_id_ratio_list,
)
from map_viewer.map_resolve import resolve_map_file  # noqa: E402
from map_viewer.memo_store import fns_with_memos, get_memo, set_memo  # noqa: E402

app = Flask(
    __name__,
    static_folder=str(MAP_VIEWER_ROOT / "static"),
    static_url_path="/static",
)

_FRAMES = None


def get_frames():
    global _FRAMES
    if _FRAMES is None:
        _FRAMES = load_frames()
    return _FRAMES


def preload_frames() -> None:
    """Load CSV/parquet once at startup so the console shows progress before HTTP listens."""
    global _FRAMES
    if _FRAMES is not None:
        return
    print("[map_viewer] 데이터 로드를 시작합니다.")
    print("[map_viewer] CSV·parquet 로딩 및 전처리 중입니다. (대용량이면 시간이 걸릴 수 있습니다)")
    _FRAMES = load_frames()
    n = len(_FRAMES.fdf)
    print(f"[map_viewer] 데이터 로딩이 완료되었습니다. (표시 후보 행: {n})")


def _filtered_mask(fdf, model: str, g53: str, cat: str, memo_only: bool):
    m = fdf.copy()
    if model:
        m = m[m["model"].astype(str) == model]
    if g53:
        m = m[m["grade53_category"].astype(str) == g53]
    if cat:
        m = m[m["category"].astype(str) == cat]
    if memo_only:
        mem = fns_with_memos()
        m = m[m["fn"].isin(mem)]
    return m


def _row_series(fdf, fn: str):
    hit = fdf[fdf["fn"] == fn]
    if len(hit) == 0:
        return None
    return hit.iloc[0]


def _build_panels(fn: str) -> dict:
    import map.map_analyze as analyze
    import map.map_utils as utils
    import map.onlinemap as onlinemap

    fdf = get_frames().fdf
    row = _row_series(fdf, fn)
    if row is None:
        return {"error": "unknown fn"}

    map_path, png_path, path_note = resolve_map_file(fn)
    om = None
    summary_txt = ""
    split_ids: object = []
    blockage_txt = ""

    if map_path is not None:
        try:
            om = onlinemap.OnlineMap.fromfile(str(map_path))
            om.readmeta()
            summary_txt = capture_om_print_summary(om)
            split_ids = utils.get_split_room_ids(om)
        except Exception as e:
            summary_txt = f"(OnlineMap 로드 실패: {e!r})"
            split_ids = []
    else:
        summary_txt = "(맵 파일 없음 — basename 매칭 및 원본 경로 확인 필요)"
        path_note = path_note or "unresolved"

    area_list = row["area_list"]
    success_room_list = list(row["success_room_list"])
    fail_room_list = list(row["fail_room_list"])
    di = row["di"]
    utc_starttime, utc_endtime = row['utc_startdt'], row['utc_enddt']

    triples = []
    for item in area_list:
        if hasattr(item, "id"):
            triples.append((item.id, item.name, item.manual))
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            triples.append((item[0], item[1], item[2]))
    target_names = set(success_room_list) | set(fail_room_list)
    room_id_list = [
        tid for (tid, nm, _) in triples if nm in target_names
    ]
    success_room_ids = [
        tid for (tid, nm, _) in triples if nm in success_room_list
    ]

    id_ratio_list = compute_id_ratio_list(row)
    
    upper_lines = build_upper_panel_lines(
        logical_fn=fn,
        grade53=row["grade53"],
        om_summary_text=summary_txt,
        area_list=area_list,
        success_room_list=success_room_list,
        fail_room_list=fail_room_list,
        room_id_list=room_id_list,
        success_room_ids=success_room_ids,
        split_room_ids=split_ids,
        end_region_id=row.get("end_region_id"),
        path_resolution_note=path_note,
        compensated_total_coverage=row.get("compensated_total_coverage"),
        id_ratio_list=id_ratio_list,
        di = di,
        utc_startdt = utc_starttime,
        utc_enddt = utc_endtime
    )


    if om is not None:
        try:
            result = analyze.analyze_trajectory_endpoint_blockage(
                om,
                pool_size=4,
                local_search_radius=2,
                flood_fill_max_cells=100000,
                direction_resolution=16,
            )
            blockage_txt = capture_blockage_print(analyze, result)
        except Exception as e:
            blockage_txt = f"(analyze_trajectory_endpoint_blockage 실패: {e!r})"
    else:
        blockage_txt = "(OnlineMap 없음 — 차단 분석 생략)"

    lower_lines = build_lower_panel_lines(
        compensated_subregion_coverage=row.get("compensated_subregion_coverage"),
        blockage_analysis_text=blockage_txt,
        end_cause=row.get("end_cause"),
        error_alarm=row.get("error_alarm"),
    )

    return {
        "fn": fn,
        "upper_text": "\n".join(upper_lines),
        "lower_text": "\n".join(lower_lines),
        "path_note": path_note,
        "memo": get_memo(fn),
    }


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/meta")
def api_meta():
    fdf = get_frames().fdf
    models = sorted(fdf["model"].dropna().astype(str).unique().tolist())
    g53 = sorted(fdf["grade53_category"].dropna().astype(str).unique().tolist())
    cats = sorted(fdf["category"].dropna().astype(str).unique().tolist())
    return jsonify(
        {
            "models": models,
            "grade53_categories": g53,
            "categories": cats,
            "count": int(len(fdf)),
        }
    )


@app.route("/api/browse")
def api_browse():
    model = request.args.get("model", "").strip()
    g53 = request.args.get("grade53_category", "").strip()
    cat = request.args.get("category", "").strip()
    memo_only = request.args.get("memo_only", "").lower() in ("1", "true", "yes")
    idx = int(request.args.get("index", "0"))

    fdf = get_frames().fdf
    m = _filtered_mask(fdf, model, g53, cat, memo_only)
    fns = m["fn"].tolist()
    total = len(fns)
    if total == 0:
        return jsonify(
            {
                "index": 0,
                "total": 0,
                "fn": None,
                "upper_text": "",
                "lower_text": "",
                "image_url": None,
                "memo": "",
                "path_note": None,
            }
        )
    idx = max(0, min(idx, total - 1))
    fn = fns[idx]
    detail = _build_panels(fn)
    _, preview_p, _ = resolve_map_file(fn)
    if preview_p is not None and preview_p.is_file():
        image_url = f"/api/map-image?fn={quote(fn, safe='')}"
    else:
        image_url = "/static/placeholder.png"

    return jsonify(
        {
            "index": idx,
            "total": total,
            "fn": fn,
            "upper_text": detail["upper_text"],
            "lower_text": detail["lower_text"],
            "image_url": image_url,
            "memo": detail["memo"],
            "path_note": detail.get("path_note"),
        }
    )


@app.route("/api/map-image")
def api_map_image():
    fn = request.args.get("fn") or ""
    _map_path, preview_path, _note = resolve_map_file(fn)
    if preview_path is not None and preview_path.is_file():
        return send_file(str(preview_path), mimetype="image/png")
    return send_file(str(MAP_VIEWER_ROOT / "static" / "placeholder.png"), mimetype="image/png")


@app.route("/api/memo", methods=["POST"])
def api_memo_save():
    data = request.get_json(force=True, silent=True) or {}
    fn = (data.get("fn") or "").strip()
    body = data.get("body", "")
    if not isinstance(body, str):
        return jsonify({"ok": False, "error": "body must be string"}), 400
    if not fn:
        return jsonify({"ok": False, "error": "fn required"}), 400
    try:
        set_memo(fn, body)
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    return jsonify({"ok": True})


def _guess_lan_ipv4() -> str | None:
    """Best-effort primary IPv4 for hinting URLs to other PCs (no guaranteed accuracy)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.25)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip if ip and not ip.startswith("127.") else None
    except OSError:
        return None


def main():
    # Use Python 3.12+ with wheels for pandas/numpy/scipy when possible (e.g. py -3.12 -m map_viewer).
    # Debug: set MAP_VIEWER_DEBUG=1 or FLASK_DEBUG=1 (tracebacks in browser, auto-reload on code change).
    debug = os.environ.get("MAP_VIEWER_DEBUG", "").lower() in (
        "1",
        "true",
        "yes",
    ) or os.environ.get("FLASK_DEBUG", "").lower() in ("1", "true", "yes")
    # Listen on all interfaces so other machines on the LAN can connect. Local-only: MAP_VIEWER_HOST=127.0.0.1
    host = os.environ.get("MAP_VIEWER_HOST", "0.0.0.0")
    port = int(os.environ.get("MAP_VIEWER_PORT", "8765"))

    if debug:
        print("Debug mode ON (MAP_VIEWER_DEBUG or FLASK_DEBUG)")
    preload_frames()
    print(f"[map_viewer] 바인드: http://{host}:{port}/")
    print(f"  이 PC에서: http://127.0.0.1:{port}/")
    if host == "0.0.0.0":
        lan = _guess_lan_ipv4()
        if lan:
            print(f"  다른 PC(LAN 힌트): http://{lan}:{port}/")
        else:
            print("  다른 PC: 이 호스트의 IPv4와 포트", port, "로 접속")
    print("[map_viewer] HTTP 서버 준비 완료 - 브라우저에서 접속할 수 있습니다.")
    app.run(host=host, port=port, debug=debug, threaded=True)


if __name__ == "__main__":
    main()
