"""
Build tdf / fdf from oneday3_feature_v1.csv-style exports (notebook-aligned).
"""
from __future__ import annotations

import ast
from collections import namedtuple
from pathlib import Path


def _csv_eval_namespace() -> dict:
    """Symbols referenced inside CSV feature strings (see notebook)."""
    area = namedtuple("area_name", ["id", "name", "manual"])
    Carpet = namedtuple(
        "Carpet",
        ["id", "type", "theta", "center_x", "center_y", "min_x", "min_y", "max_x", "max_y"],
    )
    Climbzone = namedtuple(
        "Climbzone",
        [
            "id",
            "type",
            "theta",
            "isSuccess",
            "center_x",
            "center_y",
            "min_x",
            "min_y",
            "max_x",
            "max_y",
        ],
    )
    return {"area": area, "Carpet": Carpet, "Climbzone": Climbzone}


_EVAL_NS = _csv_eval_namespace()


def _eval_feature(expr: str):
    return eval(expr, {"__builtins__": {}}, _EVAL_NS)
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import ANALYZE_PARQUET, ERROR_ALARM_PARQUET, FEATURE_CSV


def prepare_stat_df(stat_df: pd.DataFrame) -> pd.DataFrame:
    stat_df = stat_df.copy()
    stat_df["region_coverage"] = stat_df["region_coverage"].apply(
        lambda x: _eval_feature(x if not pd.isnull(x) else "[]")
    )

    if "compensated_region_coverage" in stat_df:
        stat_df["compensated_region_coverage"] = stat_df[
            "compensated_region_coverage"
        ].apply(lambda x: _eval_feature(x if not pd.isnull(x) else "[]"))

    if "compensated_region_moving_coverage" in stat_df:
        stat_df["compensated_region_moving_coverage"] = stat_df[
            "compensated_region_moving_coverage"
        ].apply(lambda x: _eval_feature(x if not pd.isnull(x) else "[]"))

    if "compensated_subregion_coverage" in stat_df:
        stat_df["compensated_subregion_coverage"] = stat_df[
            "compensated_subregion_coverage"
        ].apply(lambda x: _eval_feature(x if not pd.isnull(x) else "[]"))

    stat_df["success_room_list"] = stat_df["success_room_list"].apply(
        lambda x: ast.literal_eval(x if not pd.isnull(x) else "[]")
    )
    stat_df["fail_room_list"] = stat_df["fail_room_list"].apply(
        lambda x: ast.literal_eval(x if not pd.isnull(x) else "[]")
    )

    if "split_room_ids" in stat_df:
        stat_df["split_room_ids"] = stat_df["split_room_ids"].apply(
            lambda x: ast.literal_eval(x if not pd.isnull(x) else "[]")
        )

    stat_df["area_list"] = stat_df["area_list"].apply(
        lambda x: _eval_feature(x if not pd.isnull(x) else "[]")
    )

    stat_df["climbzone_list"] = stat_df["climbzone_list"].apply(
        lambda x: _eval_feature(x if not pd.isnull(x) else "[]")
    )

    stat_df["carpet_list"] = stat_df["carpet_list"].apply(
        lambda x: _eval_feature(x if not pd.isnull(x) else "[]")
    )

    stat_df["startdt"] = stat_df.starttime.apply(
        lambda x: datetime.fromtimestamp(x, tz=timezone.utc)
    )
    stat_df["enddt"] = stat_df.endtime.apply(
        lambda x: datetime.fromtimestamp(x, tz=timezone.utc)
    )

    stat_df["utc_startdt"] = stat_df.apply(
        lambda row: row["startdt"] - timedelta(seconds=int(row["startTimeOffset"])),
        axis=1,
    )

    stat_df["utc_enddt"] = stat_df.apply(
        lambda row: row["enddt"] - timedelta(seconds=int(row["startTimeOffset"])),
        axis=1,
    )

    stat_df["shour"] = stat_df.startdt.dt.hour

    stat_df.sort_values(by=["di", "starttime", "endtime"], inplace=True)

    stat_df["do"] = stat_df.groupby("di").cumcount().transform(lambda x: x + 1)
    stat_df["co"] = stat_df.groupby(["di", "starttime"]).cumcount().transform(
        lambda x: x + 1
    )

    stat_df["max_do"] = stat_df.groupby("di").do.transform("max")
    stat_df["max_co"] = stat_df.groupby(["di", "starttime"]).co.transform("max")

    stat_df["full_target"] = stat_df.apply(
        lambda row: 1 if row["num_room"] == row["num_target_room"] else 0,
        axis=1,
    )

    stat_df["tz_diff"] = stat_df["startTimeOffset"].apply(lambda x: x // 3600)

    return stat_df


def grade_err53_case(row: pd.Series) -> str:
    if row["error"] != 53:
        return "NA_NOT53"
    if (row["num_target_room"] == -1) or (
        (row["num_sucess_room"] + row["num_fail_room"]) == 0
    ):
        return "NA_타겟OR성공실패없음"
    if not len(row["compensated_region_coverage"]):
        return "NA_CVRG정보없음"
    elif len(row["compensated_region_coverage"]) < len(row["success_room_list"]) + len(
        row["fail_room_list"]
    ):
        return "NA_CVRG정보부족"

    area_name2id = {name: id for (id, name, _) in row["area_list"]}
    room_coverage2ratio = {
        id: ratio for (id, ratio) in row["compensated_region_coverage"]
    }
    if "compensated_region_moving_coverage" in row:
        room_moving_coverage2ratio = {
            id: ratio for (id, ratio) in row["compensated_region_moving_coverage"]
        }
    else:
        room_moving_coverage2ratio = {}

    all_ratio_list = np.array(list(room_coverage2ratio.values()))

    def area_id_resolve(name2id_dict, area_name):
        if area_name in name2id_dict.keys():
            return area_name2id[area_name]
        elif len(area_name.split(" ")) > 1:
            return int(area_name.split(" ")[1])
        elif len(area_name.split(" ")) == 1:
            return 1
        else:
            raise ValueError(f"area name {area_name} not in map data")

    success_room_id_list = [
        area_id_resolve(area_name2id, name) for name in row["success_room_list"]
    ]
    fail_room_id_list = [
        area_id_resolve(area_name2id, name) for name in row["fail_room_list"]
    ]

    success_ratio_list = np.array(
        [
            room_coverage2ratio.get(area_id_resolve(area_name2id, name), 0)
            for name in row["success_room_list"]
        ]
    )

    fail_ratio_list = np.array(
        [
            room_coverage2ratio.get(area_id_resolve(area_name2id, name), 0)
            for name in row["fail_room_list"]
        ]
    )

    if "compensated_region_moving_coverage" in row:
        moving_only_list = [
            id
            for id in fail_room_id_list + success_room_id_list
            if (id in room_moving_coverage2ratio)
            and room_moving_coverage2ratio[id] > 0.05
            and room_coverage2ratio[id] <= 0.05
        ]
    else:
        moving_only_list = []

    if row["num_trajectory"] == 0:
        return "BAD_궤적없음(청소시작불가)"
    elif np.max(all_ratio_list) == 0:
        return (
            "BAD_지도바깥이동(시작)"
            if row["end_region_id"] == -1
            else "BAD_시작방고장갇힘"
        )
    elif not len(success_ratio_list):
        if np.max(fail_ratio_list) == 0:
            return "NORM_시작방이동막힘"
        elif np.mean(fail_ratio_list) >= 0.8:
            return "NORM_시작방청소G"
        else:
            return "BAD_시작방고장갇힘"

    elif not len(fail_ratio_list):
        return "BAD_모든방성공"

    elif (
        np.mean(success_ratio_list) >= 0.95
        and np.mean(fail_ratio_list) <= 0.05
        and np.max(fail_ratio_list) < 0.1
    ):
        return "BEST_95OR0"
    elif (
        np.mean(success_ratio_list) >= 0.8
        and np.mean(fail_ratio_list) <= 0.05
        and np.max(fail_ratio_list) < 0.1
    ):
        return "NORM_80OR0"

    elif np.mean(fail_ratio_list) >= 0.8:
        return "BAD_실패방청소G"
    else:
        if row["end_region_id"] in success_room_id_list:
            return "BAD_성공방고장갇힘"
        elif row["end_region_id"] in fail_room_id_list:
            return "BAD_실패방고장갇힘"
        else:
            return "BAD_다른방고장갇힘"


def _load_anal_df() -> pd.DataFrame:
    if not ANALYZE_PARQUET.is_file():
        raise FileNotFoundError(f"missing analyze parquet: {ANALYZE_PARQUET}")
    # 푸터만 읽어 컬럼 존재 여부 확인 후, fn(+category)만 로드해 대용량 파일 I/O 최소화
    schema_names = set(pq.read_schema(str(ANALYZE_PARQUET)).names)
    if "fn" not in schema_names:
        raise ValueError("anal_df must contain column 'fn'")
    if "category" in schema_names:
        anal_df = pd.read_parquet(ANALYZE_PARQUET, columns=["fn", "category"])
    else:
        anal_df = pd.read_parquet(ANALYZE_PARQUET, columns=["fn"])
        anal_df = anal_df.copy()
        anal_df["category"] = None
    return anal_df


def _load_ea_df(fns: np.ndarray) -> pd.DataFrame:
    if ERROR_ALARM_PARQUET.is_file():
        ea = pd.read_parquet(ERROR_ALARM_PARQUET)
        need = ["fn", "end_cause", "alarm", "error_alarm"]
        for c in need:
            if c not in ea.columns:
                raise ValueError(f"ea_df missing column {c}")
        return ea[need].copy()
    u = pd.DataFrame({"fn": np.unique(fns)})
    u["end_cause"] = None
    u["alarm"] = False
    u["error_alarm"] = "[]"
    return u


@dataclass
class LoadedFrames:
    tdf: pd.DataFrame
    fdf: pd.DataFrame


def load_frames(
    feature_csv: Path | None = None,
) -> LoadedFrames:
    csv_path = feature_csv or FEATURE_CSV
    if not csv_path.is_file():
        raise FileNotFoundError(f"missing feature csv: {csv_path}")

    stat_df = pd.read_csv(csv_path, index_col=False)
    stat_df = prepare_stat_df(stat_df)
    tdf = stat_df.query("error == 53").copy()
    tdf["grade53"] = tdf.apply(lambda row: grade_err53_case(row), axis=1)

    anal_df = _load_anal_df()
    tdf = tdf.merge(anal_df[["fn", "category"]], on="fn", how="left")
    tdf["category"] = tdf["category"].fillna("(anal 없음)")
    tdf["grade53_category"] = tdf["grade53"].apply(
        lambda x: str(x).split("_")[0] if pd.notna(x) else "NA"
    )

    ea_df = _load_ea_df(tdf["fn"].values)
    fdf = tdf.merge(
        ea_df[["fn", "end_cause", "alarm", "error_alarm"]],
        on="fn",
        how="left",
    )
    return LoadedFrames(tdf=tdf, fdf=fdf)
