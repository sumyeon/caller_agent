# Map 모듈 API 정의서

대상: `map/onlinemap.py`, `map/map_utils.py`, `map/map_api.py`, `map/map_analyze.py`.  
진단 스키마 버전: `map.map_api.MAP_DIAGNOSIS_API_VERSION` (현재 코드 기준 **1.5.0**).

---

## 1. 상수

| 이름 | 모듈 | 설명 |
|------|------|------|
| `MAP_DIAGNOSIS_API_VERSION` | `map_api` | 진단 특징 스키마 버전 문자열 |
| `MAP_SIZE_1D_MAX` | `onlinemap` | 맵 그리드 한 변 셀 수 (845) |
| `ONLINE_CELL_BITS` / `ONLINE_CELL_64BITS` | `onlinemap` | 셀 비트마스크 이름 → 값 |
| `META_INFO_KEY_LIST` | `onlinemap` | 메타 JSON에서 읽는 필드 목록 |
| `ERROR_MESSAGE` | `onlinemap` | 에러 코드(문자열 키) → 한글 설명 |

---

## 2. `map_api.MapApi`

클래스 메서드만 사용하는 유틸리티형 API. 인스턴스 상태는 없음.

### 2.1 `categorize_map_errorcode(error_code) -> str`

- **입력**: 메타에서 파싱한 코드 문자열(예: `"None"`, `"-1"`, `"1081"`, `"946"` 등).
- **출력**: `"SUCCESS"` | `"CANCEL"` | `"UNKNOWN"`.

### 2.2 `extract_raw_features(mapobject) -> dict`

- **입력**: `OnlineMap` (메타 로드된 상태 권장).
- **출력**: 세션·메타 기반 필드. 주요 키 예:
  - `driving_pattern`, `timezone`, `time_offset`
  - `start_time`, `end_time` (`datetime`), `start_time_utc`
  - `total_area_count`, `selected_area_count`, `success_area_count`, `fail_area_count`
  - `success_area`, `fail_area`, `success_mop_area`, `fail_mop_area`, `cleaning_method`
  - `elapsed_clean_time`, `expected_clean_time`, `dry_cleaned_cell`, `cleaned_square_meter`
  - `num_of_trajectory`, `micom_mode`, `online_map_version`, `vision_version`
  - `result_code`, `result_category`
- **타입**: JSON 직렬화 전에는 `datetime` 포함. `convert_format_for_json`으로 문자열화.

### 2.3 `extract_analysis_summary(mapobject) -> dict`

- **입력**: `OnlineMap`.
- **출력**: `map_utils` 기반 진단. 주요 키:
  - `circle_count_one`, `circle_count`
  - `linear_distance_pct`, `linear_steps_pct`, `linear_distance_pct_v2`, `linear_steps_pct_v2`
  - `psd_traj_overlap_pct`, `psd_traj_overlap_pct_old`
  - `duped_cell_count`, `duped_cell_ratio`
  - `mastermap_usage_flag`
  - `traj_deviation`, `last_traj_deviation`
  - `flinch_count`, `flinch_cell_count`
  - `raw_trajectory_coverage_ratio`, `trajectory_coverage_ratio`, `trajectory_region_coverage_ratio`
  - `stop_near_dangerous`
  - `slip_cell_pct`, `slip_cell_count`
  - `diagnosis_version` (= `MAP_DIAGNOSIS_API_VERSION`)

### 2.4 `extract_map_info_simple(file_uri: str) -> dict`

- **입력**: S3/경로 문자열. `.../di=.../year=.../map_NNN.map` 형태의 세그먼트를 파싱.
- **출력**: `di`, `year`, `month`, `day`, `id`, `map_number` 등 추출된 키(실패한 키는 생략). `year`/`month`/`day`는 정수 변환 시도.

### 2.5 `extract_di(file_url) -> str`

- **상태**: 스텁/디버그. 운영에서 사용하지 말 것.

### 2.6 `convert_format_for_json(original_dict) -> dict`

- `datetime` 값을 `"%Y-%m-%d %H:%M:%S"` 문자열로 치환. 나머지 키는 그대로.

### 2.7 `extract_features(file_url: str) -> dict`

- **동작**: `OnlineMap.fromfile(file_url)` → `readmeta()` → `extract_raw_features` + `extract_analysis_summary` 병합.
- **출력 최상위 키**: raw 필드 + `map_diagnosis`(분석 요약), `map_url`, `di`(`extract_map_info_simple`), `diagnosis_version`.
- **주의**: `fromfile`이 `None`이면 후속에서 예외 가능 — 호출부 검증 권장.

### 2.8 `determine_status_by_map(feature_dict)`

- 미구현.

---

## 3. `onlinemap.OnlineMap`

### 3.1 팩토리·로드

| 메서드 | 시그니처 | 반환 | 설명 |
|--------|----------|------|------|
| `fromfile` | `(cls, filename)` | `OnlineMap` \| `None` | 바이너리 로드 실패 시 `None` |
| `readmap` | `(self, filename)` | `int` | 0 성공, 음수 에러 코드 |
| `readmeta` | `(self, metafilename=None)` | - | 동일 디렉터리 `*_meta.json` 또는 `.meta` |

### 3.2 셀·궤적 접근

| 메서드 | 설명 |
|--------|------|
| `get_map_bitsize(self) -> int` | 32 또는 64 |
| `get_cell_position(mask_name, scale=1) -> list[tuple]` | 마스크에 해당하는 셀 (x,y)×scale |
| `get_cell_fulldata(mask_name, enlarge_scale=1) -> list` | `(x, y, raw_masked_value)` |
| `get_trajectory(self)` | `[(i,j), ...]` mm 좌표 리스트 |

### 3.3 시각화·출력

| 메서드 | 설명 |
|--------|------|
| `display_online_map(...)` | 주피터용 레이어·슬라이더. `matplotlib` + `ipywidgets` |
| `display_online_simple_map(...)` | 단순화된 렌더링 |
| `get_map_info_title(...)` | 제목 문자열 |
| `print_metadata` / `print_summary` / `print_region_info` / … | 디버그 출력 |

### 3.4 `onlinemap.MetaJson`

| 메서드 | 설명 |
|--------|------|
| `fromfile(filename)` | JSON 메타 로드 |
| `readmeta(filename, silent=True)` | 인스턴스 채움 |
| `print_metadata()` | 사람 읽기 형식 출력 |

---

## 4. `map_utils` 공개 함수 요약

좌표 단위: 궤적은 mm; `trajectories_to_cells`는 **pool_size=40**으로 셀화.

| 함수 | 반환 요약 | 용도 |
|------|-----------|------|
| `display_images(images, ...)` | (부수 효과) 이미지 그리드 표시 | 노트북 PNG 나열 |
| `check_circular_trajectory(...)` | `(end_step, center)` 또는 `None` | 원형 구간 판별 |
| `find_circular_trajectory(map_object, min_freq=2, celltype_filter=True)` | `(list_min1, list_min2)` | 원형 중심 셀 목록(빈도·셀타입 필터) |
| `measure_linear_trajectory_ratios(map_object, ...)` | `(dist_ratio, steps_ratio)` | 긴 직선 구간 비율(거리 기반) |
| `measure_cossimilarity_linear_trajectory_ratios(map_object, ...)` | `(dist_ratio, steps_ratio)` | 코사인 유사도 기반 직선 비율 |
| `coordinate_pooling(positions, pool_size=8)` | 좌표 리스트 | 격자 축소 |
| `get_house_cell_count(map_object, pool_size=4)` | `(count, set)` | 리전 없을 때 집 윤곽 셀 수 |
| `resample_trajectory(trajectory, distance_interval=40, method="linear")` | 좌표 리스트 | 보간 궤적 |
| `measure_coverage(map_object, pool_size=4)` | `(total_ratio, [(region_id, ratio), ...])` | 목표 방 가중 커버리지 |
| `measure_compensated_coverage(map_object, pool_size=4)` | `(total, region_list, subregion_list)` | 분할 방 보정 커버리지 |
| `fill_enclosed_regions_vectorized(boundary_points)` | 채워진 내부 셀 리스트 | 가상벽 내부 fill |
| `cal_end_region_id(map_object)` | `int` | 궤적 끝/스테이션 기준 region id |
| `get_split_room_ids(map_object, pool_size=4)` | `list[int]` | 벽으로 분리된 region id |
| `measure_psd_traj_overlap_ratio(map_object, pool_size=4)` | `(refined_ratio, old_ratio)` | PSD·궤적 겹침 |
| `get_duplicated_trajectories(map_object, dup_count=10)` | `(dup_list, num_distinct_cells)` | 과도 방문 셀 |
| `is_using_mastermap(map_object)` | `bool` | `mapId != 0` |
| `region_ratio_of_map` / `region_ratio_outof_lidarmap` | `float` | 맵 동기 의심 휴리스틱 |
| `cal_trajectory_deviation` / `cal_last_trajectory_deviation` | `float` | 궤적 분산 |
| `detect_flinch(map_object, window_size=40, max_deviation=100)` | `(events, flinch_cells)` | 소구간 정체 |
| `detect_stop_near_dangerous(map_object)` | `bool` | 위험구역 인근 정지 |
| `measure_slip_cells_ratio(map_object)` | `(ratio, count)` | SLIP 셀 비율 |

`_non_wall_subregions_for_region`, `find_connected_components` 등은 `measure_compensated_coverage` / `get_split_room_ids` 내부용으로 노출되어 있으나 동일 모듈에서 재사용 가능하다.

---

## 5. `map_analyze`

### 5.1 `analyze_trajectory_endpoint_blockage(map_object, pool_size=4, local_search_radius=3, flood_fill_max_cells=5000, direction_resolution=16) -> dict`

궤적 **마지막 점** 기준으로 벽·가상벽으로 인한 차단을 분석한다.

**성공 시 키:**

| 키 | 타입 | 설명 |
|----|------|------|
| `category` | `str` | `LOCAL_360`, `LOCAL_270`, `LOCAL_180`, `REGION_ENCLOSED`, `PARTIALLY_BLOCKED`, `NOT_BLOCKED` |
| `endpoint` | `dict` | `mm`, `cell`, `pooled_cell` |
| `local_blockage` | `dict` | `blocked_angle_degrees`, `blocked_directions`, `nearby_wall_type_distribution`, … |
| `regional_blockage` | `dict` | `reachable_area_sqm`, `enclosure_ratio`, `is_enclosed`, `boundary_wall_type_distribution`, … |
| `past_trajectory_blockage` | `dict` | 도달 불가 궤적 셀, `blocking_wall_type_distribution` |

**궤적 없음:** `{"error": "...", "category": "NO_TRAJECTORY"}`.

### 5.2 `print_blockage_analysis(result) -> None`

위 결과를 콘솔에 서술 형식으로 출력.

---

## 6. JSON 출력 스키마 개요 (`MapApi.extract_features`)

최상위 객체는 **플랫한 raw 필드**와 중첩 객체 `map_diagnosis`로 구성된다. 모든 `datetime`은 `convert_format_for_json` 적용 후 문자열이다.

```json
{
  "driving_pattern": "string",
  "timezone": "string",
  "time_offset": "number or string",
  "start_time": "YYYY-MM-DD HH:MM:SS",
  "end_time": "YYYY-MM-DD HH:MM:SS or NaT handling",
  "result_code": "string or number",
  "result_category": "SUCCESS | CANCEL | UNKNOWN",
  "map_url": "string",
  "di": "string",
  "diagnosis_version": "1.5.0",
  "map_diagnosis": {
    "circle_count": 0,
    "circle_count_one": 0,
    "linear_distance_pct": 0.0,
    "trajectory_coverage_ratio": 0.0,
    "trajectory_region_coverage_ratio": [[1, 0.85]],
    "...": "..."
  }
}
```

`trajectory_region_coverage_ratio`는 `(region_id, ratio)` 쌍의 리스트. 정확한 키 전체는 `extract_raw_features` / `extract_analysis_summary` 소스를 기준으로 동기화한다.

---

## 7. 의존성(런타임)

- **필수**: `numpy`, `scipy` (`map_utils`, `onlinemap` 일부)
- **메타/맵 파일**: 로컬 경로 또는 마운트된 S3 경로 등 **파일 시스템 접근 가능한 경로**
- **시각화**: `matplotlib`; 인터랙티브 맵은 `ipywidgets`, `IPython`
- **병렬**: 노트북·`save_online_map`에서 `joblib` 사용 가능

---

## 8. 버전 정책

- 진단 결과 소비자는 `diagnosis_version`(및 최상위 동일 키)으로 스키마를 구분한다.
- 지표 의미 변경 시 주석의 날짜·changelog와 함께 버전을 올리고, 가능하면 **이전 키를 유지**한다.
