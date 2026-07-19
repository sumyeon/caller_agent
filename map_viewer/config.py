"""
Paths and defaults for the map viewer. Override with environment variables when needed.
"""
from __future__ import annotations

import os
from pathlib import Path

MAP_VIEWER_ROOT = Path(__file__).resolve().parent
REPO_ROOT = MAP_VIEWER_ROOT.parent

# CSV / parquet (defaults: repo-root *_sample* files used for local testing)
FEATURE_CSV = Path(
    os.environ.get(
        "MAP_VIEWER_FEATURE_CSV",
        str(REPO_ROOT / "oneday3_feature_v1.csv"),
    )
)
ANALYZE_PARQUET = Path(
    os.environ.get(
        "MAP_VIEWER_ANALYZE_PARQUET",
        str(REPO_ROOT / "oneday3_analyze_v1.parquet"),
    )
)
# Full ea_df export (notebook: oneday3_error_alarm_010.parquet). If missing, synthetic rows are used.
ERROR_ALARM_PARQUET = Path(
    os.environ.get(
        "MAP_VIEWER_ERROR_ALARM_PARQUET",
        str(REPO_ROOT / "oneday3_error_alarm_010.parquet"),
    )
)

# Search local .map / .png under these directories (basename match on logical fn)
MAP_SEARCH_DIRS = [
    Path(p)
    for p in os.environ.get(
        "MAP_VIEWER_MAP_SEARCH_DIRS",
        str(REPO_ROOT / "test"),
    ).split(os.pathsep)
    if p.strip()
]

SQLITE_PATH = Path(
    os.environ.get(
        "MAP_VIEWER_SQLITE",
        str(MAP_VIEWER_ROOT / "map_viewer_memos.sqlite"),
    )
)

MEMO_MAX_LEN = 1000
