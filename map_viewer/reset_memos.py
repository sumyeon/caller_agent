"""
Console-only: delete all rows from the memo SQLite DB.

  py -3.12 -m map_viewer.reset_memos

Optional: MAP_VIEWER_SQLITE=/path/to/map_viewer_memos.sqlite
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from map_viewer.config import SQLITE_PATH
from map_viewer.memo_store import clear_all_memos


def main() -> int:
    raw = os.environ.get("MAP_VIEWER_SQLITE")
    db_path = Path(raw) if raw else None
    resolved = (db_path if db_path is not None else SQLITE_PATH).resolve()
    print("[map_viewer] 메모 DB 전체 삭제를 시작합니다.")
    print(f"[map_viewer] 대상 파일: {resolved}")
    try:
        n = clear_all_memos(db_path)
    except Exception as e:
        print(f"[map_viewer] 오류: {e}", file=sys.stderr)
        return 1
    print(f"[map_viewer] 완료 - 삭제된 행 수: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
