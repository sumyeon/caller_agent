# Map 모듈 아키텍처 및 설계 문서

범위: `map/` 이하 Python 모듈 4개, 노트북 `collect_errortarget_map_feature.ipynb`(사용자 표기 `collect_errorgarget_map_feature.ipynb`와 동일 목적으로 간주), `robotcleaner_oneday2_error53_analyze.ipynb`.

---

## 1. 목적과 역할

로봇청소기 **온라인 맵 바이너리**(`.map`)와 동반 **메타 JSON**(`*_meta.json` 또는 구형 `.meta`)을 읽어, 다음을 수행한다.

1. **맵/메타 파싱**: 셀 그리드, 비트마스크, 궤적, 청소 결과·에러 코드 등을 메모리 모델로 적재한다.
2. **궤적·공간 분석**: 원형 주행, 직선 비율, 커버리지, PSD 겹침, 미끄럼·위험 구역 정지 등 **진단용 스칼라·리스트 특징**을 계산한다.
3. **진단 API 집계**: 위 특징을 `MapApi`에서 **JSON 직렬화 가능한 딕셔너리**로 묶어 파이프라인(저장·대시보드·ML)에 넘긴다.
4. **종료 지점 차단 분석**(선택): `map_analyze`에서 궤적 끝점 기준 로컬/영역 차단을 분류한다.

노트북은 **배치 특징 추출·CSV 적재**(`collect_errortarget_map_feature.ipynb`)와 **에러 53(진입 실패) 등 사례 분석·시각화**(`robotcleaner_oneday2_error53_analyze.ipynb`)에 쓰인다.

---

## 2. 계층 구조

```mermaid
flowchart TB
  subgraph notebooks [Notebooks]
    NB1[collect_errortarget_map_feature]
    NB2[robotcleaner_oneday2_error53_analyze]
  end
  subgraph api [Facade]
    MapApi[map_api.MapApi]
  end
  subgraph domain [Domain]
    OM[onlinemap.OnlineMap / MetaJson]
  end
  subgraph analysis [Analysis]
    MU[map_utils]
    MA[map_analyze]
  end
  NB1 --> OM
  NB1 --> MU
  NB2 --> OM
  NB2 --> MU
  NB2 --> MapApi
  MapApi --> OM
  MapApi --> MU
  MA --> MU
  MA --> OM
```

| 계층 | 모듈 | 책임 |
|------|------|------|
| 데이터 적재 | `onlinemap.py` | `.map` 바이너리, 셀 비트, 궤적, 메타 JSON 파싱; 시각화(주피터) |
| 분석 알고리즘 | `map_utils.py` | 궤적/셀 기하, 커버리지, 원형·직선·PSD·flinch 등 |
| 진단 집계 | `map_api.py` | raw + `map_diagnosis` 특징 병합, 버전·에러 분류, URL 파싱 |
| 종료점 차단 | `map_analyze.py` | flood fill·ray 기반 차단 카테고리(OnlineMap + map_utils 재사용) |

---

## 3. 데이터 모델

### 3.1 바이너리 맵 (`OnlineMap`)

- 고정 그리드 한 변 길이: `MAP_SIZE_1D_MAX` (= 845).
- `cell_data`: `uint32` 또는 `uint64` 2D 배열. 셀당 비트 필드는 `ONLINE_CELL_BITS` / `ONLINE_CELL_64BITS`로 해석한다.
- `trajectory`: `sPos(i, j)` 리스트. 좌표는 **밀리미터** 단위로 취급되는 경우가 많고, 셀 변환 시 **40mm** 그리드(`trajectories_to_cells` = pool_size 40)를 사용한다.
- `ij_min` / `ij_max`: 맵에 실제로 데이터가 있는 인덱스 범위.
- `metaObj`: `MetaJson` — SmartThings 스타일 키(`x.com.samsung.da.*`)를 읽어 `mapId`, `error`, `selectedAreaCount`, `successArea` / `failArea`, 물걸레용 `successMopArea` / `failMopArea`, `cleanMethod` 등을 보관한다.

### 3.2 REGION_ID 인코딩

- 32비트 맵: region 인덱스는 비트 시프트 **20**.
- 64비트 맵: region 인덱스는 비트 시프트 **52**.
- `get_cell_fulldata("REGION_ID")` 등에서 일관되게 시프트 후 정수 region id로 사용한다.

### 3.3 메타 에러 코드

- `metaObj.error` 형식: `ErrorCode_<코드>` 등. `MapApi`는 `_` 뒤 토큰을 `result_code`로 쓰고, `categorize_map_errorcode`로 `SUCCESS` / `CANCEL` / `UNKNOWN`을 부여한다.

---

## 4. 설계 결정 및 호환성

### 4.1 진단 API 버전 (`MAP_DIAGNOSIS_API_VERSION`)

`map_api.py` 주석에 변경 이력이 있다. 하위 호환을 위해 **동일 지표에 대해 구버전·신버전 키를 병행**하는 경우가 있다.

- **원형 경로**: `circle_count`(min_freq≥2)와 `circle_count_one`(min_freq≥1, 신규 로직).
- **직선 비율**: 거리 기반 `linear_distance_pct` / `linear_steps_pct`와 코사인 유사도 기반 `linear_distance_pct_v2` / `linear_steps_pct_v2`.
- **PSD 겹침**: LiDAR 벽 근처 PSD를 제외한 `psd_traj_overlap_pct`와 구버전 `psd_traj_overlap_pct_old`.
- **커버리지**: 메타의 목표 방(`selectedAreaCount`, 성공/실패 방 이름)에 맞춰 가중 합산. `map_utils.measure_coverage`는 벽 제외 보정 등을 포함한다. `measure_compensated_coverage`는 방이 벽으로 쪼개진 경우 **분모·분자 보정**과 서브리전 리스트를 추가로 반환한다.
- **물걸레 전용 청소**: 성공/실패 방 개수는 진공이 아닌 `successMopArea` / `failMopArea` 기준(`MapApi.extract_raw_features`).

### 4.2 시간대

- `start_time` / `end_time`은 UTC 기준 `datetime`으로 만들고, `startTimeOffset`을 더해 **로컬 표시 시간**을 만든다. DB 삽입 전 별도 보정이 있다는 주석이 코드에 있다.

### 4.3 풀링(pooling)

- 분석용으로 셀 좌표를 `pool_size`(예: 4)로 나눈 격자를 쓰면 커버리지·벽 집합 연산 비용과 노이즈를 줄인다.
- 궤적은 보간(`resample_trajectory`) 후 셀화하여 빠른 이동 구간 누락을 완화한다.

### 4.4 알려진 기술 부채

- `MapApi.extract_di`: 디버그용 출력 및 하드코딩된 URL·반환값이 남아 있어 **운영 사용 부적합**. `extract_map_info_simple`으로 `di`를 추출하는 경로가 권장된다.
- `MapApi.determine_status_by_map`: 미구현(`pass`).
- `OnlineMap.fromfile`: 예외 시 `None`을 반환할 수 있어 호출부에서 null 체크가 필요하다.

---

## 5. 노트북과 코드의 관계

### 5.1 `collect_errortarget_map_feature.ipynb`

- `OnlineMap.fromfile`로 맵을 읽고, 노트북 내 `extract_session_info` 등으로 세션·메타 특징을 구성한다.
- `map_utils`의 `find_circular_trajectory`, `measure_cossimilarity_linear_trajectory_ratios`, `measure_psd_traj_overlap_ratio`, `get_duplicated_trajectories`, `measure_coverage`, `measure_compensated_coverage`, `detect_stop_near_dangerous`, `detect_flinch`, `cal_end_region_id`, `get_split_room_ids` 등을 **배치로 호출**해 CSV 컬럼(`oneday2_feature_v12.csv` 등)과 맞춘다.
- `MapApi.extract_features`와 **개념적으로 동일한 진단 세트**이나, 노트북 쪽이 컬럼명·보조 지표(보정 커버리지, `end_region_id`, `split_room_ids`)를 더 넓게 쓸 수 있다.

### 5.2 `robotcleaner_oneday2_error53_analyze.ipynb`

- `oneday2` 디렉터리에서 `.map` 목록을 수집하고, 추출된 특징 CSV(`oneday2_feature_v12.csv`)와 조인해 **에러 53** 등 케이스를 탐색한다.
- `utils.display_images`, `OnlineMap.display_online_map`으로 PNG·인터랙티브 맵을 연다.
- `map_api`를 import하므로 필요 시 `MapApi`와 동일한 진단 딕셔너리 경로로 확장 가능하다.

---

## 6. 확장 시 권장 사항

- 새 진단 지표는 `map_utils`에 순수 함수로 추가한 뒤 `MapApi.extract_analysis_summary`에 키를 추가하고 `MAP_DIAGNOSIS_API_VERSION`을 올린다.
- 스키마 변경 시 구 소비자를 위해 **기존 키를 유지**하고 v2 키를 추가하는 패턴을 따른다.
- S3 URL 파싱은 `extract_map_info_simple`의 `key=value` 세그먼트 규칙에 맞춘다.

---

## 7. 관련 파일

| 파일 | 설명 |
|------|------|
| `map/onlinemap.py` | 맵/메타 로더, 셀 마스크, 시각화 |
| `map/map_utils.py` | 궤적·커버리지·품질 지표 |
| `map/map_api.py` | 특징 JSON용 파사드, 버전 상수 |
| `map/map_analyze.py` | 궤적 종료점 차단 분석 |
| `collect_errortarget_map_feature.ipynb` | 특징 수집 파이프라인 |
| `robotcleaner_oneday2_error53_analyze.ipynb` | oneday2 + 에러53 분석 |
