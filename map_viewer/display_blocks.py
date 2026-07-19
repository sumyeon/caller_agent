"""
Text panels mirroring robotcleaner_oneday3_error53_analyze_v1.ipynb cells (3–14) and (16–23).
Kept as small formatting helpers so you can adjust labels/layout easily later.
"""
from __future__ import annotations

import contextlib
import io
from typing import Any
from datetime import datetime
import pandas as pd


def _format_area_list(area_list: Any) -> str:
    return repr(area_list)


def build_upper_panel_lines(
    *,
    logical_fn: str,
    grade53: Any,
    om_summary_text: str,
    area_list: Any,
    success_room_list: Any,
    fail_room_list: Any,
    room_id_list: list[Any],
    success_room_ids: list[Any],
    split_room_ids: Any,
    end_region_id: Any,
    path_resolution_note: str | None = None,
    compensated_total_coverage: Any,
    id_ratio_list: list[tuple[Any, Any]],
    di : str,
    utc_startdt : str,
    utc_enddt : str
) -> list[str]:
    lines: list[str] = []
    #lines.append("# --- Upper panel (notebook lines 3–14 style) ---")
    #lines.append("")
    #lines.append(f"logical_fn = {logical_fn!r}")
    #if path_resolution_note:
    #    lines.append(f"# path_resolution: {path_resolution_note}")

    lines.append("")
    lines.append(f"di   {di}")
    lines.append(f"start_dt, end_dt (UTC)    {utc_startdt.to_pydatetime().replace(tzinfo=None)} , {utc_enddt.to_pydatetime().replace(tzinfo=None)}")
    lines.append("")
    lines.append(f"타겟 room id 리스트   {room_id_list}")
    lines.append(f"성공 room id 리스트   {success_room_ids}")
    lines.append(f"** 다중 구역 room id 리스트 (BDC) => {split_room_ids}")
    lines.append(f"** 청소 종료된 room id (BDC)=> {end_region_id}")
    lines.append("")
    lines.append(f"** 전체 청소율 (BDC) = {compensated_total_coverage}")
    lines.append(f"** 방별 청소율 (BDC) = {id_ratio_list}")

    lines.append("")
    lines.append("")
    lines.append("맵 관련 정보 요약")
    lines.append(om_summary_text.rstrip())
    #lines.append(f"area_list = {_format_area_list(area_list)}")
    # lines.append(f"success_room_list = {success_room_list!r}")
    # lines.append(f"fail_room_list = {fail_room_list!r}")
    lines.append("")
    lines.append("")
    lines.append(f"** 상세 분류 (BDC)= {grade53!r}")

    return lines


def build_lower_panel_lines(
    *,
    compensated_subregion_coverage: Any,
    blockage_analysis_text: str,
    end_cause: Any,
    error_alarm: Any,
) -> list[str]:
    lines: list[str] = []
    # lines.append("# --- Lower panel (notebook lines 16–23 style) ---")
    # lines.append("")
    # lines.append(
    #     "# id_ratio_list = [(id, round(ratio,2)) for (id,ratio) in fdf[fdf.fn==file_name]['compensated_region_coverage'].values[0]]"
    # )
    # lines.append(
    #     f"total_coverage (BDC) =>  {compensated_total_coverage!r}"
    # )
    # first6 = id_ratio_list
    # rest = id_ratio_list

    lines.append("** 이하 BDC 분석 내용 **")
    # lines.append(
    #     f"compensated_subregion_coverage = {compensated_subregion_coverage!r}"
    # )
    # lines.append("")
    # lines.append("# analyze.analyze_trajectory_endpoint_blockage(...) / print_blockage_analysis")
    lines.append(blockage_analysis_text.rstrip())
    lines.append("")
    lines.append("HRM end_cause, alarm_vs 추정 정보")
    lines.append(f"end_cause = {end_cause!r}")
    lines.append(f"error_alarm = {error_alarm.encode('utf-8').decode('unicode_escape')}")
    return lines


def capture_om_print_summary(om) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        om.print_summary()
    return buf.getvalue()


def capture_blockage_print(analyze_mod, result) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analyze_mod.print_blockage_analysis(result)
    return buf.getvalue()


def compute_id_ratio_list(row: pd.Series) -> list[tuple[Any, Any]]:
    cov = row.get("compensated_region_coverage")
    if not isinstance(cov, (list, tuple)) or len(cov) == 0:
        return []
    out: list[tuple[Any, Any]] = []
    for item in cov:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            rid, ratio = item[0], item[1]
            out.append((rid, round(float(ratio), 2)))
    return out
