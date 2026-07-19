# Map Viewer — 아키텍처 문서

> 로봇청소기 맵 데이터를 공유하고 리뷰하기 위한 웹 서버

---

## 1. 개요

**map_viewer**는 로봇청소기 청소 실행 데이터(oneday3 feature/analyze export)와 맵 파일(`.map`, `.png`)을 웹 브라우저에서 탐색·분석·리뷰할 수 있게 하는 로컬 웹 애플리케이션이다. 팀원 간 맵 기반 청소 품질 리뷰를 위해 LAN 접속을 지원하며, 각 맵 케이스에 대해 메모를 작성·공유할 수 있다.

### 핵심 기능

| 기능 | 설명 |
|------|------|
| 맵 이미지 뷰어 | 줌/팬/핏이 가능한 맵 미리보기 이미지 표시 |
| 청소 분석 패널 | 상단(맵 메타·청소율)·하단(궤적 차단 분석) 텍스트 패널 |
| 필터링 & 탐색 | 모델, error53 등급, 부적합 추정 원인, 메모 유무로 필터 |
| 메모 | 맵 케이스별 메모 작성/저장 (SQLite, 최대 1000자) |
| LAN 공유 | 자체 개발 서버 ip 바인드로 팀원이 웹 브라우저로 접속 가능 |

---

## 2. 시스템 아키텍처

```
┌─────────────────────────────────────────────────────────────────┐
│                        Browser (Client)                          │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────────────────┐  │
│  │index.html│ │ style.css│ │  app.js  │ │  placeholder.png   │  │
│  └──────────┘ └──────────┘ └─────┬────┘ └────────────────────┘  │
└──────────────────────────────────┼──────────────────────────────┘
                                   │ HTTP (JSON API)
┌──────────────────────────────────┼──────────────────────────────┐
│                        Flask Server (server.py)                  │
│                                  │                              │
│  ┌─────────────── API Routes ────┴───────┐                     │
│  │  GET /            → index.html         │                     │
│  │  GET /api/meta    → 필터 옵션 JSON     │                     │
│  │  GET /api/browse  → 맵 케이스 상세     │                     │
│  │  GET /api/map-image → 맵 PNG 이미지    │                     │
│  │  POST /api/memo   → 메모 저장          │                     │
│  └───────────────────────────────────────┘                     │
│                                                                 │
│  ┌──── Business Logic ─────────────────────┐                   │
│  │  data_pipeline.py  → 데이터 로딩/전처리   │                   │
│  │  display_blocks.py → 패널 텍스트 생성     │                   │
│  │  map_resolve.py    → 파일 경로 해석       │                   │
│  └──────────────────────────────────────────┘                   │
│                                                                 │
│  ┌──── Data Layer ─────────────────────────┐                   │
│  │  memo_store.py → SQLite 메모 CRUD         │                   │
│  │  config.py     → 환경변수 기반 설정        │                   │
│  └───────────────────────────────────────────┘                   │
│                                                                 │
│  ┌──── External Dependency ─────────────────┐                   │
│  │  map/  (map_analyze, map_utils, onlinemap)│                   │
│  └───────────────────────────────────────────┘                   │
└─────────────────────────────────────────────────────────────────┘
         │                │                │
    ┌────▼────┐     ┌─────▼─────┐    ┌─────▼──────┐
    │  CSV    │     │ Parquet   │    │  SQLite    │
    │ (feature)│    │(analyze,  │    │  (memos)   │
    │         │     │ ea_df)    │    │            │
    └─────────┘     └───────────┘    └────────────┘
```

### 레이어 구성

| 레이어 | 구성 요소 | 역할 |
|--------|-----------|------|
| **Presentation** | `static/` (HTML, CSS, JS) | 사용자 인터페이스, 이벤트 처리, API 호출 |
| **API** | `server.py` (Flask routes) | HTTP 엔드포인트, 요청/응답 처리 |
| **Business Logic** | `data_pipeline.py`, `display_blocks.py`, `map_resolve.py` | 데이터 전처리, 분석 등급 분류, 텍스트 포맷팅, 파일 경로 해석 |
| **Data** | `memo_store.py`, `config.py` | 메모 영속화, 설정 관리 |
| **External** | `map/` 패키지 | OnlineMap 파싱, 궤적 차단 분석, split room 탐지 |

---

## 3. 컴포넌트 상세

### 3.1 `server.py` — Flask 웹 서버

애플리케이션의 진입점이자 HTTP 라우팅을 담당한다.

- **시작**: `python -m map_viewer` 또는 `python -m map_viewer.server`
- **프리로드**: 서버 시작 시 `load_frames()`를 호출해 CSV/Parquet를 메모리에 적재한다. 대용량 데이터이므로 시작 시간이 소요될 수 있다.
- **글로벌 캐시**: `_FRAMES` 전역 변수에 `LoadedFrames` 객체를 캐시하여, 매 요청마다 디스크 I/O가 발생하지 않도록 한다.
- **LAN 접속**: 기본 `0.0.0.0:8765` 바인드. LAN IP를 콘솔에 힌트로 출력한다.
- **디버그 모드**: `MAP_VIEWER_DEBUG=1` 설정 시 Flask 디버그 모드 활성화 (브라우저 트레이스백, 코드 변경 시 자동 리로드).

#### 주요 내부 함수

| 함수 | 설명 |
|------|------|
| `get_frames()` | 지연 로딩 + 캐시된 `LoadedFrames` 반환 |
| `preload_frames()` | 서버 시작 시 데이터 프리로드 |
| `_filtered_mask()` | model, grade53_category, category, memo_only 필터 적용 |
| `_row_series()` | `fn` 값으로 DataFrame 행 조회 |
| `_build_panels()` | 맵 케이스의 상단/하단 패널 텍스트 전체 생성 (OnlineMap 로드 → 분석 → 포맷팅) |

### 3.2 `data_pipeline.py` — 데이터 로딩 & 전처리

노트북(`robotcleaner_oneday3_error53_analyze_v1.ipynb`)의 데이터 처리 로직을 재구현한 모듈이다.

#### 데이터 소스

| 소스 | 파일 | 설명 |
|------|------|------|
| Feature CSV | `oneday3_feature_v1.csv` | 청소 실행 통계 (room별 청소율, area list, carpet/climbzone 등) |
| Analyze Parquet | `oneday3_analyze_v1.parquet` | 분석 결과 (fn, category) |
| Error-Alarm Parquet | `oneday3_error_alarm_010.parquet` | HRM end_cause, alarm 정보 |

#### 핵심 처리

1. **`prepare_stat_df()`**: CSV 원본을 전처리
   - 문자열로 저장된 Python 리터럴을 파싱 (`eval` / `ast.literal_eval`)
   - `area`, `Carpet`, `Climbzone` namedtuple을 평가 네임스페이스에 등록
   - 타임스탬프 → datetime 변환 (UTC 보정 포함)
   - 그룹 순서 번호 부여 (`do`, `co`, `max_do`, `max_co`)
   - `full_target` 플래그 계산

2. **`grade_err53_case()`**: error=53 케이스의 상세 등급 분류
   - BEST / NORM / BAD / NA 4단계 등급
   - 청소율, 성공/실패 방 비율, 궤적 존재 여부, 종료 위치 등을 종합 판정
   - 예: `BEST_95OR0` (성공방 평균 ≥95%, 실패방 평균 ≤5%), `BAD_궤적없음`, `BAD_시작방고장갇힘` 등

3. **`load_frames()`**: 전체 파이프라인 실행
   - CSV → `prepare_stat_df()` → error==53 필터링 → `grade53` 부여
   - Analyze Parquet 병합 (category 컬럼)
   - Error-Alarm Parquet 병합 (end_cause, alarm, error_alarm)
   - `LoadedFrames(tdf, fdf)` 반환

### 3.3 `display_blocks.py` — 패널 텍스트 포맷팅

노트북 셀(3–14, 16–23)의 출력을 재현하는 포맷팅 헬퍼이다.

| 함수 | 설명 |
|------|------|
| `build_upper_panel_lines()` | 상단 패널: di, 시간, 타겟/성공/실패 room id, 청소율, 맵 메타 요약, grade53 |
| `build_lower_panel_lines()` | 하단 패널: BDC 분석, 궤적 차단 분석, HRM end_cause/alarm |
| `capture_om_print_summary()` | `OnlineMap.print_summary()` stdout 출력을 캡처 |
| `capture_blockage_print()` | `print_blockage_analysis()` stdout 출력을 캡처 |
| `compute_id_ratio_list()` | `compensated_region_coverage` → `(room_id, ratio)` 리스트 변환 |

### 3.4 `map_resolve.py` — 맵 파일 경로 해석

Feature CSV의 논리적 파일명(`fn`)을 로컬 파일 시스템의 실제 경로로 해석한다.

#### 해석 전략 (우선순위)

1. **절대 경로**: `fn`이 직접 파일로 존재하면 사용
2. **Basename 매칭**: `MAP_SEARCH_DIRS` 디렉토리 트리를 순회하여 basename이 일치하는 파일 탐색
3. **해석 실패**: `None` 반환, path_note에 사유 기록

#### 캐시

- `_basename_index()`: 디렉토리 순회 결과를 `_CACHE` 딕셔너리에 저장하여 반복 탐색 방지
- `clear_search_cache()`: 캐시 무효화 (필요 시 호출)

#### 반환값

`resolve_map_file(fn)` → `(map_path, png_preview_path, note)`

- `png_preview_path`: `map_path.with_suffix('.png')`가 존재하면 반환, 없으면 `None`
- `.map` 파일은 브라우저 이미지로 직접 사용하지 않음

### 3.5 `memo_store.py` — 메모 영속화

SQLite 기반의 간단한 메모 CRUD 모듈이다.

#### 스키마

```sql
CREATE TABLE IF NOT EXISTS map_memos (
    fn TEXT PRIMARY KEY,
    body TEXT NOT NULL,
    updated_at REAL NOT NULL
);
```

| 함수 | 설명 |
|------|------|
| `get_memo(fn)` | fn에 해당하는 메모 본문 반환 (없으면 빈 문자열) |
| `set_memo(fn, body)` | 메모 저장 (UPSERT). 본문 길이 ≤ 1000자 |
| `fns_with_memos()` | 메모가 존재하는 fn 집합 반환 |
| `clear_all_memos()` | 전체 메모 삭제, 삭제된 행 수 반환 |

> **참고**: 각 함수 호출 시 `sqlite3.connect()` → 작업 → `close()` 패턴을 사용한다. Flask의 `threaded=True` 환경에서 스레드 안전을 위해 연결을 풀링하지 않는다.

### 3.6 `config.py` — 설정 관리

모든 경로와 설정값을 환경변수로 오버라이드 가능하게 관리한다.

| 설정 | 환경변수 | 기본값 | 설명 |
|------|----------|--------|------|
| `FEATURE_CSV` | `MAP_VIEWER_FEATURE_CSV` | `{REPO_ROOT}/oneday3_feature_v1.csv` | Feature CSV 경로 |
| `ANALYZE_PARQUET` | `MAP_VIEWER_ANALYZE_PARQUET` | `{REPO_ROOT}/oneday3_analyze_v1.parquet` | Analyze Parquet 경로 |
| `ERROR_ALARM_PARQUET` | `MAP_VIEWER_ERROR_ALARM_PARQUET` | `{REPO_ROOT}/oneday3_error_alarm_010.parquet` | Error-Alarm Parquet 경로 |
| `MAP_SEARCH_DIRS` | `MAP_VIEWER_MAP_SEARCH_DIRS` | `{REPO_ROOT}/test` | 맵 파일 검색 디렉토리 (`os.pathsep` 구분) |
| `SQLITE_PATH` | `MAP_VIEWER_SQLITE` | `{MAP_VIEWER_ROOT}/map_viewer_memos.sqlite` | SQLite DB 파일 경로 |
| `MEMO_MAX_LEN` | — | `1000` | 메모 최대 길이 |

### 3.7 `reset_memos.py` — 메모 초기화 CLI

독립 실행형 CLI 유틸리티. 웹 서버 없이 콘솔에서 메모 DB를 초기화한다.

```bash
python -m map_viewer.reset_memos
# 또는 환경변수 지정:
MAP_VIEWER_SQLITE=/path/to/db.sqlite python -m map_viewer.reset_memos
```

### 3.8 `__main__.py` — 패키지 실행 진입점

```bash
python -m map_viewer   # → server.main() 호출
```

---

## 4. 데이터 흐름

### 4.1 서버 시작 시

```
python -m map_viewer
        │
        ▼
  server.main()
        │
        ├─ preload_frames()
        │      │
        │      ▼
        │  data_pipeline.load_frames()
        │      │
        │      ├─ pd.read_csv(FEATURE_CSV)
        │      ├─ prepare_stat_df()          ← 전처리, 파싱, 시간 변환
        │      ├─ error==53 필터링
        │      ├─ grade_err53_case() 적용     ← 등급 분류
        │      ├─ _load_anal_df()            ← Parquet: fn, category
        │      ├─ _load_ea_df()             ← Parquet: fn, end_cause, alarm
        │      └─ merge → LoadedFrames(tdf, fdf)
        │
        └─ app.run(host, port, debug, threaded=True)
```

### 4.2 맵 브라우징 요청

```
Browser → GET /api/browse?model=...&grade53_category=...&index=N
        │
        ▼
  server.api_browse()
        │
        ├─ get_frames().fdf
        ├─ _filtered_mask()          ← model, g53, cat, memo_only 필터
        ├─ fns[idx] 선택
        │
        ├─ _build_panels(fn)
        │      │
        │      ├─ resolve_map_file(fn)              ← 로컬 .map/.png 경로 해석
        │      │
        │      ├─ [map_path 존재 시]
        │      │      ├─ OnlineMap.fromfile()        ← map/ 패키지
        │      │      ├─ om.readmeta()
        │      │      ├─ capture_om_print_summary()
        │      │      ├─ utils.get_split_room_ids()
        │      │      └─ analyze.analyze_trajectory_endpoint_blockage()
        │      │
        │      ├─ build_upper_panel_lines()         ← 상단 패널 텍스트
        │      ├─ build_lower_panel_lines()         ← 하단 패널 텍스트
        │      └─ get_memo(fn)                      ← SQLite 조회
        │
        ├─ resolve_map_file(fn) → preview_path
        ├─ image_url 결정 (preview 있으면 /api/map-image, 없으면 placeholder)
        │
        └─ JSON 응답: {index, total, fn, upper_text, lower_text, image_url, memo, path_note}
```

### 4.3 메모 저장

```
Browser → POST /api/memo  {fn, body}
        │
        ▼
  server.api_memo_save()
        │
        ├─ 유효성 검사 (fn 필수, body는 string, ≤1000자)
        ├─ memo_store.set_memo(fn, body)   ← SQLite UPSERT
        └─ JSON 응답: {ok: true}
```

---

## 5. API 명세

### `GET /`

메인 HTML 페이지를 반환한다.

### `GET /api/meta`

필터 드롭다운을 채우기 위한 메타데이터를 반환한다.

**응답 예시:**
```json
{
  "models": ["VR05R5050WK", "VR05R5050WK/EV"],
  "grade53_categories": ["BEST", "NORM", "BAD", "NA"],
  "categories": ["시작방고장갇힘", "궤적없음", ...],
  "count": 1234
}
```

### `GET /api/browse`

필터 조건에 맞는 맵 케이스를 인덱스로 탐색한다.

**쿼리 파라미터:**

| 파라미터 | 타입 | 기본값 | 설명 |
|-----------|------|--------|------|
| `model` | string | `""` | 제품 모델 필터 |
| `grade53_category` | string | `""` | error53 등급 필터 |
| `category` | string | `""` | 부적합 추정 원인 필터 |
| `memo_only` | string | `""` | `"1"/"true"/"yes"` 시 메모 있는 케이스만 |
| `index` | int | `0` | 탐색 인덱스 (0-based) |

**응답 예시:**
```json
{
  "index": 0,
  "total": 50,
  "fn": "some_file.map",
  "upper_text": "di   ...",
  "lower_text": "** 이하 BDC 분석 내용 **\n...",
  "image_url": "/api/map-image?fn=some_file.map",
  "memo": "이 케이스는...",
  "path_note": "basename 매칭: /path/to/some_file.map"
}
```

### `GET /api/map-image?fn=<filename>`

맵 미리보기 PNG 이미지를 반환한다. 파일이 없으면 placeholder 이미지를 반환한다.

### `POST /api/memo`

메모를 저장한다.

**요청 본문:**
```json
{
  "fn": "some_file.map",
  "body": "리뷰 메모 내용"
}
```

**응답:**
```json
{"ok": true}
```

**오류 응답 (400):**
```json
{"ok": false, "error": "memo exceeds 1000 characters"}
```

---

## 6. 프론트엔드 아키텍처

### 파일 구성

| 파일 | 역할 |
|------|------|
| `index.html` | 단일 페이지 HTML 구조 (한국어 UI) |
| `app.js` | SPA 로직: API 통신, 줌/팬, 필터, 네비게이션, 메모 |
| `style.css` | 다크 테마 CSS (CSS 변수 기반) |
| `placeholder.png` | 맵 이미지 없을 때 표시할 플레이스홀더 |

### UI 레이아웃

```
┌──────────────────────────────────────────────────────────────┐
│  Toolbar: [모델▼] [#53등급▼] [원인▼] [☑메모만] [◀▶] [index] │
├────────────────────────────┬─┬──────────────────────────────┤
│                            │ │  맵 청소 분석, 맵 메타 정보   │
│   [− ⌂ +]                 │ │  ┌──────────────────────────┐ │
│  ┌──────────────────────┐  │ │  │ upper_text (pre)         │ │
│  │                      │  │ │  └──────────────────────────┘ │
│  │   Map Image          │  ▼ │  궤적 차단 분석 결과          │
│  │  (zoom/pan)          │    │  ┌──────────────────────────┐ │
│  │                      │    │  │ lower_text (pre)         │ │
│  └──────────────────────┘    │  └──────────────────────────┘ │
│  fn: ...  path_note: ...    │  메모 (최대 1000자)           │
├─────────────────────────────┴──┬────────────────────────────┤
│           Map (2fr)            │      Text (1fr)            │
└────────────────────────────────┴────────────────────────────┘
```

- **좌우 분할**: CSS Grid `2fr : 6px : 1fr` (드래그로 비율 조절 가능)
- **좁은 화면** (≤560px): 세로 스택으로 전환

### 주요 기능

| 기능 | 구현 방식 |
|------|-----------|
| **줌/팬** | `map-transform` 요소에 CSS `transform: translate() scale()` 적용. 마우스 휠 = 줌, 드래그 = 팬 |
| **이미지 핏** | `fitMapToViewport()`: 뷰포트에 이미지를 맞춤. 사용자 줌 조작 후 `userAdjusted=true` |
| **레이아웃 리사이저** | 세로 구분선 드래그 → `grid-template-columns` 인라인 변경 |
| **키보드 네비게이션** | ← → ↑ ↓ = 이전/다음, 숫자 입력 후 Enter = 인덱스 점프 |
| **필터** | select change → `state.index=0` → `browse()` 재호출 |
| **메모** | textarea 입력 → 저장 버튼 → `POST /api/memo` |

---

## 7. 외부 의존성

### Python 패키지 (requirements.txt)

| 패키지 | 버전 | 용도 |
|--------|------|------|
| Flask | ≥3.0.0 | 웹 서버 프레임워크 |
| pandas | ≥2.0.0 | 데이터프레임 처리 |
| numpy | ≥1.24.0 | 수치 계산 (등급 분류) |
| pyarrow | ≥14.0.0 | Parquet 파일 읽기 |
| scipy | ≥1.10.0 | 과학 계산 (map_analyze에서 사용) |
| matplotlib | ≥3.7.0 | 시각화 (map_analyze에서 사용) |

### 내부 패키지 의존성

`map_viewer`는 같은 저장소의 `map/` 패키지에 런타임 의존성을 갖는다.

| 모듈 | 사용처 | 용도 |
|------|--------|------|
| `map.onlinemap.OnlineMap` | `server._build_panels()` | `.map` 파일 파싱, 메타데이터 읽기 |
| `map.map_utils.get_split_room_ids()` | `server._build_panels()` | 다중 구역 room ID 탐지 |
| `map.map_analyze.analyze_trajectory_endpoint_blockage()` | `server._build_panels()` | 청소기 궤적 종료/차단 지점 분석 |
| `map.map_analyze.print_blockage_analysis()` | `display_blocks.capture_blockage_print()` | 차단 분석 결과 포맷팅 |

> **참고**: `map/` 패키지는 `server.py`에서 `sys.path`에 `REPO_ROOT`를 추가하여 임포트한다. `map_viewer` 단독으로 배포할 경우 `map/` 패키지를 함께 배포해야 한다.

---

## 8. 설정 및 실행

### 실행 방법

```bash
# 저장소 루트에서 실행
pip install -r map_viewer/requirements.txt
python -m map_viewer
```

### 환경변수

| 변수 | 기본값 | 설명 |
|------|--------|------|
| `MAP_VIEWER_FEATURE_CSV` | `{REPO_ROOT}/oneday3_feature_v1.csv` | Feature CSV 파일 경로 |
| `MAP_VIEWER_ANALYZE_PARQUET` | `{REPO_ROOT}/oneday3_analyze_v1.parquet` | Analyze Parquet 파일 경로 |
| `MAP_VIEWER_ERROR_ALARM_PARQUET` | `{REPO_ROOT}/oneday3_error_alarm_010.parquet` | Error-Alarm Parquet 파일 경로 |
| `MAP_VIEWER_MAP_SEARCH_DIRS` | `{REPO_ROOT}/test` | 맵 파일 검색 디렉토리 (`:` 구분) |
| `MAP_VIEWER_SQLITE` | `{MAP_VIEWER_ROOT}/map_viewer_memos.sqlite` | SQLite DB 파일 경로 |
| `MAP_VIEWER_HOST` | `0.0.0.0` | 바인드 호스트 (`127.0.0.1` = 로컬 전용) |
| `MAP_VIEWER_PORT` | `8765` | 바인드 포트 |
| `MAP_VIEWER_DEBUG` | — | `1`/`true`/`yes` 시 디버그 모드 |
| `FLASK_DEBUG` | — | `1`/`true`/`yes` 시 디버그 모드 |

### 메모 초기화

```bash
python -m map_viewer.reset_memos
```

---

## 9. 디렉토리 구조

```
map_viewer/
├── __init__.py            # 패키지 docstring
├── __main__.py            # python -m map_viewer 진입점
├── config.py              # 환경변수 기반 설정
├── data_pipeline.py       # CSV/Parquet 로딩, 전처리, 등급 분류
├── display_blocks.py      # 분석 결과 텍스트 포맷팅
├── map_resolve.py         # 논리 파일명 → 로컬 경로 해석
├── memo_store.py          # SQLite 메모 CRUD
├── requirements.txt       # Python 의존성
├── reset_memos.py         # 메모 초기화 CLI
├── server.py              # Flask 웹 서버 (메인)
├── map_viewer_memos.sqlite  # 메모 DB (런타임 생성)
└── static/
    ├── index.html         # 메인 페이지
    ├── app.js             # 프론트엔드 로직
    ├── style.css          # 다크 테마 스타일
    └── placeholder.png    # 맵 없음 플레이스홀더 이미지
```
