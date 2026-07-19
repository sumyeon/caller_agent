"""
map_analyze.py - 청소기 궤적 종료 지점의 차단 상황 분석 모듈

청소기의 궤적이 끝나는 지점을 기준으로, 벽(wall)이나 장애물에 의해
이동이 제한된 상황을 분석하고 카테고리별로 분류한다.

반환값은 'blk_' prefix가 붙은 flat dict이며, 모든 key가 항상 포함된다.
테이블/JSON 변환에 적합하다.

사용법:
    from map.map_analyze import (
        analyze_trajectory_endpoint_blockage,
        print_blockage_analysis,
        show_region_reachable_cell,
    )

    result = analyze_trajectory_endpoint_blockage(map_object)
    print_blockage_analysis(result)
    show_region_reachable_cell(result, pooled_coords=True)   # 또는 pooled_coords=False (native cell)
"""

import numpy as np
import math
from collections import deque
import map.map_utils as utils

try:
    from map.map_utils import (
        ALL_WALL_TYPE_KEYS,
        WALL_TYPE_DESCRIPTIONS,
        coordinate_pooling,
        trajectories_to_cells,
        resample_trajectory,
        fill_enclosed_regions_vectorized,
        find_connected_components,
    )
except ImportError:
    from map_utils import (
        ALL_WALL_TYPE_KEYS,
        WALL_TYPE_DESCRIPTIONS,
        coordinate_pooling,
        trajectories_to_cells,
        resample_trajectory,
        fill_enclosed_regions_vectorized,
        find_connected_components,
    )

NEIGHBORS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# This list is only for the final blockage-component analysis.
# It is intentionally separate from utils.build_wall_data(), which remains
# responsible for blockage detection and wall-coordinate search.
BLOCKAGE_COMPONENT_CANDIDATES = [
    {"key": "REAL_WALL", "kind": "cell_type"},
    {"key": "LIDAR_WALL", "kind": "cell_type"},
    {"key": "LIDAR_WALL_ADJUST", "kind": "cell_type"},
    {"key": "BUMP", "kind": "cell_type"},
    {"key": "CLIFF", "kind": "cell_type"},
    {"key": "STATION_CLOSE", "kind": "cell_type"},
    {"key": "3D", "kind": "cell_type"},
    {"key": "VIRTUAL_BOUNDARY", "kind": "cell_type"},
    {"key": "OBSTACLE", "kind": "obstacle"},
    {"key": "CLIMB", "kind": "cell_type"},
    {"key": "SOFT_FLOOR", "kind": "cell_type"},
    {"key": "LOING_PILE_CARPET", "kind": "cell_type"},
    {"key": "OBJECT", "kind": "cell_type"},
    {"key": "OBJECT_CLOSE", "kind": "cell_type"},
    {"key": "WHEEL", "kind": "cell_type"},
    {"key": "LIFT", "kind": "cell_type"},
    {"key": "DRUMB", "kind": "cell_type"},
    {
        "key": "CARPET_ZONE",
        "kind": "meta_bbox",
        "label": "carpet zone",
        "list_attr": "carpet_list",
        "detail_fields": ["id", "type"],
    },
    {
        "key": "CLIMBZONE_ZONE",
        "kind": "meta_bbox",
        "label": "climbzone",
        "list_attr": "climbzone_list",
        "detail_fields": ["id", "type", "isSuccess"],
    },
]

CATEGORY_DESCRIPTIONS = {
    "LOCAL_360": "주변 물체에 의해 갇힘",
    "REGION_ENCLOSED": "현재 위치한 공간(방)에 갇힘",
    "NOT_BLOCKED": "유의미한 차단 없음",
    "NO_TRAJECTORY": "궤적 데이터 없음",
}


# ============================================================================
#  주 분석 함수
# ============================================================================


def analyze_trajectory_endpoint_blockage(
    map_object,
    pool_size=4,
    local_search_radius=2,
    flood_fill_max_cells=5000,
    direction_resolution=16,
    component_candidates=None,
):
    """
    청소기 궤적의 종료 지점을 기준으로, 벽 등에 의해 이동이 제한된 상황을
    분석하고 카테고리별로 분류한다.

    분류 카테고리:
      - LOCAL_360:       주변 벽에 의해 360° 완전히 차단됨
      - REGION_ENCLOSED: 현재 공간이 벽으로 둘러싸여 다른 region으로 나갈 수 없음
      - NOT_BLOCKED:     유의미한 차단 없음

    Args:
        map_object: OnlineMap 인스턴스
        pool_size: 좌표 풀링 크기 (기본 4, coverage 분석과 동일)
        local_search_radius: 주변 차단 분석 탐색 반경 (풀링된 셀 단위)
        flood_fill_max_cells: flood fill 최대 탐색 셀 수
        direction_resolution: 방향별 차단 검사 수 (기본 16 = 22.5° 간격)
        return_coord : 리턴값에 좌표 값들 포함 여부 (상세 자표 포함 여부)

    Returns:
        dict: blk_ prefix가 붙은 flat dict. 모든 key가 항상 포함됨.
    """
    result = _make_empty_result(direction_resolution, local_search_radius)

    # ── Step 1: 궤적 종료 지점 추출 ──
    endpoint_info = _extract_endpoint(map_object, pool_size)
    if endpoint_info is None:
        return result

    result["blk_ep_mm_x"] = endpoint_info["mm"][0]
    result["blk_ep_mm_y"] = endpoint_info["mm"][1]
    result["blk_ep_cell_x"] = endpoint_info["cell"][0]
    result["blk_ep_cell_y"] = endpoint_info["cell"][1]
    result["blk_ep_pooled_x"] = endpoint_info["pooled_cell"][0]
    result["blk_ep_pooled_y"] = endpoint_info["pooled_cell"][1]

    # ── Step 2: 벽 셀 데이터 구축 (종류별 + 전체) ──
    wall_data = utils.build_wall_data(map_object, pool_size)
    
    # 최종, 방해물 cell 결정되었을 때, 방해물 정보 제공하기 위한 준비.
    component_context = _build_blockage_component_context(
        map_object, component_candidates
    )

    # obstacle 목록 추출 (OBSTACLE 벽 종류 매핑용)
    obstacle_list = []
    if map_object.metaObj is not None:
        obstacle_list = map_object.metaObj.obstacle_list

    # ── Step 3: 전체 region 셀 구축 (flood fill 경계 제한용) ──
    all_region_cells = _build_all_region_cells(map_object, pool_size)

    # ── Step 4: 주변(로컬) 차단 분석 ──
    _fill_local_blockage(
        result, map_object, endpoint_info["pooled_cell"], endpoint_info["cell"], wall_data,
        local_search_radius, direction_resolution, pool_size, obstacle_list,
        component_context,
    )

    # ── Step 5: 도달 가능 영역 탐색 (BFS flood fill, region 영역으로 제한) ──
    #   region 셀이 있으면 region 영역 내에서만 flood fill (비-region 영역으로의 확장 방지)
    #   region 셀이 없으면 벽만으로 제한
    reachable_cells = _flood_fill_reachable(
        endpoint_info["pooled_cell"],
        wall_data["all_walls"],
        allowed_cells=all_region_cells if all_region_cells else None,
        max_cells=flood_fill_max_cells,
    )

    # ── Step 6: 영역(Region) 차단 분석 ──
    _fill_regional_blockage(
        result, map_object, endpoint_info, wall_data,
        reachable_cells, all_region_cells, pool_size, component_context,
    )

    # ── Step 6a: 디버그용 region / sub-region / reachable 셀 좌표 (시각화용)
    _fill_debug_region_viz_coords(
        result,
        map_object,
        endpoint_info,
        wall_data,
        reachable_cells,
        all_region_cells,
        pool_size,
    )

    # ── Step 6b: 인접 Region 접경 벽 분석 ──
    _fill_border_analysis(
        result, map_object, wall_data, reachable_cells, pool_size, component_context,
    )

    # ── Step 7: 과거 궤적 차단점 분석 ──
    _fill_past_trajectory_blockage(
        result, map_object, wall_data, reachable_cells, all_region_cells, pool_size,
        component_context,
    )


    # ── Step 8: 종합 분류 ──
    result["blk_category"] = _classify_blockage(result)

    return result


# ============================================================================
#  Step별 헬퍼 함수
# ============================================================================


def _extract_endpoint(map_object, pool_size):
    """
    [Step 1] 궤적의 마지막 지점을 mm / cell / pooled cell 좌표로 변환한다.
    """
    if not map_object.trajectory:
        return None

    last_pos = map_object.trajectory[-1]
    mm_coord = (int(last_pos.i), int(last_pos.j))

    cell_list = trajectories_to_cells([last_pos])
    cell_coord = (int(cell_list[0][0]), int(cell_list[0][1]))

    pooled_list = coordinate_pooling([cell_coord], pool_size)
    pooled_coord = (int(pooled_list[0][0]), int(pooled_list[0][1]))

    return {
        "mm": mm_coord,
        "cell": cell_coord,
        "pooled_cell": pooled_coord,
    }





def _build_all_region_cells(map_object, pool_size):
    """
    [Step 3] 모든 region에 속한 셀들의 풀링된 좌표 집합을 구축한다.

    flood fill 시 이 집합 안에서만 확장하도록 제한하여,
    region이 아니면서 wall도 아닌 비정상 영역으로의 확장을 방지한다.
    """
    region_cell_fulldata = map_object.get_cell_fulldata("REGION_ID", enlarge_scale=1)
    if not len(region_cell_fulldata):
        return set()

    x, y, _ = zip(*region_cell_fulldata)
    return set(coordinate_pooling(list(zip(x, y)), pool_size))


def _fill_local_blockage(result, map_object, endpoint_pooled, endpoint_native, wall_data,
                         search_radius, num_directions, pool_size, obstacle_list=(),
                         component_context=None):
    """
    [Step 4] 궤적 종료 지점 주변의 벽에 의한 차단 상황을 분석하여 result에 기록한다.

    방법: 종료 지점에서 num_directions개 방향으로 ray를 쏘아
    search_radius 범위 내 벽 도달 여부를 확인한다. (ray casting은 풀링 좌표)
    360° 전 방향이 막혀야 LOCAL_360으로 분류된다.

    벽 종류 분포는 native cell 해상도에서 집계하여 정확한 벽 종류를 식별한다.
    OBSTACLE이 있으면 obstacle_list와 좌표 매핑하여 장애물 상세를 기록한다.
    """
    all_walls = wall_data["all_walls"]
    walls_by_type_native = wall_data["by_type_native"]
    ex, ey = endpoint_pooled

    # ── 방향별 ray casting (풀링 좌표에서 수행) ──
    blocked_count = 0
    for i in range(num_directions):
        angle = 2 * math.pi * i / num_directions
        dx = math.cos(angle)
        dy = math.sin(angle)
        for r in range(1, search_radius + 1):
            check_x = int(round(ex + dx * r))
            check_y = int(round(ey + dy * r))
            if (check_x, check_y) in all_walls:
                blocked_count += 1
                break

    result["blk_local_blocked_angle"] = 360.0 * blocked_count / num_directions
    result["blk_local_blocked_directions"] = blocked_count
    result["blk_local_total_directions"] = num_directions
    result["blk_local_search_radius"] = search_radius
    result["blk_local_endpoint_on_wall"] = endpoint_pooled in all_walls

    # ── 탐색 반경 내 벽 종류별 셀 수 (native 해상도, 반경 8 native cell. <= 위에서 ray casting시에 풀링 셀 2개. native 셀은 8개) ──
    ep_cx, ep_cy = endpoint_native
    native_wall_radius = 8
    search_area = set()
    for cx in range(ep_cx - native_wall_radius, ep_cx + native_wall_radius + 1):
        for cy in range(ep_cy - native_wall_radius, ep_cy + native_wall_radius + 1):
            search_area.add((cx, cy))

    native_counts = _count_wall_types_in_native_area(search_area, walls_by_type_native)
    for wall_type in ALL_WALL_TYPE_KEYS:
        result[f"blk_local_wall_{wall_type}"] = native_counts[wall_type]

    # OBSTACLE이 있으면 obstacle_list와 좌표 매핑
    if native_counts.get("OBSTACLE", 0) > 0:
        result["blk_local_obs_detail"] = _match_obstacles_in_area(
            search_area, obstacle_list
        )

    _fill_component_candidates(
        result, "blk_local", search_area, component_context,
    )

    
    # 종료 직전 40 step 정도 얼마나 멀리 돌아다녔는지. 
    # VR90F는 step이 좀 더 촘촘해 진 것으로 들음. 갇힘 판단을 좀 더 강하게 하기 위해 40에서 80으로 변경
    result["last40_traj_distance"] = utils.cal_last_trajectory_deviation(map_object, start=-60)


def _flood_fill_reachable(start_cell, wall_cells_set, allowed_cells=None, max_cells=5000):
    """
    [Step 5] 시작점에서 벽에 막히지 않고 8방향으로 도달 가능한 셀을 BFS로 탐색한다.

    allowed_cells가 주어지면, 해당 집합 내의 셀로만 확장한다.
    (region 셀로 제한하여 비-region 영역으로의 확장을 방지)
    """
    visited = set()
    queue = deque([start_cell])
    visited.add(start_cell)

    while queue and len(visited) < max_cells:
        x, y = queue.popleft()
        for dx, dy in NEIGHBORS_8:
            nx, ny = x + dx, y + dy
            if (nx, ny) in visited:
                continue
            if (nx, ny) in wall_cells_set:
                continue
            if allowed_cells is not None and (nx, ny) not in allowed_cells:
                continue
            visited.add((nx, ny))
            queue.append((nx, ny))

    return visited


def _fill_regional_blockage(
    result, map_object, endpoint_info, wall_data,
    reachable_cells, all_region_cells, pool_size, component_context=None,
):
    """
    [Step 6] 궤적 종료 지점이 속한 영역(region)의 차단 상황을 분석하여 result에 기록한다.

    핵심 로직:
      1. endpoint가 속한 region을 찾고, 그 region을 벽 기준 sub-region으로 분할한다.
      2. endpoint가 속한 sub-region과 flood fill 결과를 비교한다.
         (전체 region이 아닌 sub-region과 비교하여, 방 안이 벽으로 나뉜 경우의 오판을 방지)
      3. flood fill이 다른 region까지 도달하는지 확인한다.
         도달하면 방 밖으로 나갈 수 있으므로 갇히지 않은 것으로 판단한다.

    NOTE: 영역 선정의 애매함으로 pooling 사용하였음에도, 영역 겹치기 문제 있음
          대표 케이스:  '/data/robotcleaner/map/oneday2/0/008632eb-6ed4-1162-14d0-72613b9c71bb_ba6d812a.map' 
          적어도 REGION_BLOCK되는 판단 정확도를 높이기 위해, 본인 region외 다른 region으로 10개 이상 뻗어나가야만 REGION_BLOCK 판단!!!!!!
    """
    cell_area = _cell_area_sqm(pool_size)
    all_walls = wall_data["all_walls"]

    # flood fill 결과 중 region 영역에 해당하는 셀만 유효 (이미 제한되었지만 명시적 교집합)
    if all_region_cells:
        reachable_in_regions = reachable_cells.intersection(all_region_cells)
    else:
        reachable_in_regions = reachable_cells

    reachable_area_cells = len(reachable_in_regions)
    reachable_area_sqm = reachable_area_cells * cell_area
    result["blk_region_reachable_cells"] = reachable_area_cells
    result["blk_region_reachable_sqm"] = round(reachable_area_sqm, 3)

    # 종료 방에서 도달 가능한 영역 찾는거는 필요한데, 그 영역의 boundary 찾기와 cell 분석은 필요 없음
    # # ── 도달 가능 영역 경계의 벽 셀 찾기 (풀링 좌표로 경계 식별) ──
    # # 종료 방에서 도달 가능한 많은 영역 ( <= 5000)을 찾고, 이 영역의 boundary를 가져옴
    # boundary_walls_pooled = set()
    # for x, y in reachable_in_regions:
    #     for dx, dy in NEIGHBORS_8:
    #         nx, ny = x + dx, y + dy
    #         if (nx, ny) in all_walls:
    #             boundary_walls_pooled.add((nx, ny))

    # # 경계 벽 종류 분포는 native 해상도에서 집계
    # boundary_native = _expand_pooled_to_native(boundary_walls_pooled, pool_size)
    # native_counts = _count_wall_types_in_native_area(
    #     boundary_native, wall_data["by_type_native"]
    # )
    # for wall_type in ALL_WALL_TYPE_KEYS:
    #     result[f"blk_region_bwall_{wall_type}"] = native_counts[wall_type]

    # # OBSTACLE이 있으면 obstacle_list와 좌표 매핑
    # obstacle_list = []
    # if map_object.metaObj is not None:
    #     obstacle_list = map_object.metaObj.obstacle_list
    # if native_counts.get("OBSTACLE", 0) > 0:
    #     result["blk_region_obs_detail"] = _match_obstacles_in_area(
    #         boundary_native, obstacle_list
    #     )

    # _fill_component_candidates(
    #     result, "blk_region", boundary_native, component_context,
    # )

    # ── region 정보 기반 비교 ──
    region_info = _get_endpoint_region_info(
        map_object, endpoint_info, wall_data, pool_size
    )

    if region_info is None:
        # region 정보 없음: 절대 면적으로 판단
        result["blk_region_reaches_other_cells"] = 0
        result["blk_region_reaches_other"] = False
        result["blk_region_is_enclosed"] = reachable_area_sqm < 5.0
        return

    result["blk_region_id"] = region_info["region_id"]
    endpoint_region_cells = region_info["region_cells"]
    subregion_cells = region_info["endpoint_subregion"]

    subregion_count = len(subregion_cells)
    result["blk_region_subregion_cells"] = subregion_count
    result["blk_region_subregion_sqm"] = round(subregion_count * cell_area, 3)

    # enclosure_ratio: flood fill이 sub-region을 얼마나 커버하는지
    reachable_in_subregion = reachable_in_regions.intersection(subregion_cells)
    result["blk_region_enclosure_ratio"] = round(
        len(reachable_in_subregion) / subregion_count if subregion_count > 0 else 0.0, 4
    )

    # flood fill이 endpoint의 region 밖(다른 region)까지 도달하는지 확인
    reachable_outside_own_region = reachable_in_regions.difference(endpoint_region_cells)
    result["blk_region_reaches_other_cells"] = len(reachable_outside_own_region)
    reaches_other = len(reachable_outside_own_region) > 10  # 기존 4   # 외부로 연결된 경우 rechable한 숫자는 커보임. 
    result["blk_region_reaches_other"] = reaches_other

    # 판단: 다른 region에 도달할 수 없으면 갇힌 것으로 판단
    result["blk_region_is_enclosed"] = not reaches_other


def _get_endpoint_region_info(map_object, endpoint_info, wall_data, pool_size):
    """
    [Step 6 보조] 종료 지점이 속한 region의 정보를 추출하고,
    해당 region을 벽 기준으로 sub-region(connected component)으로 분할하여
    endpoint가 속한 sub-region을 식별한다.

    Returns:
        dict 또는 None:
          - region_id: 해당 region ID
          - region_cells: region 전체 풀링된 셀 집합
          - non_wall_cells: region 중 벽이 아닌 셀 집합
          - endpoint_subregion: endpoint가 속한 connected component (비벽 셀)
    """
    region_cell_fulldata = map_object.get_cell_fulldata("REGION_ID", enlarge_scale=1)
    if not len(region_cell_fulldata):
        return None

    x, y, region_idx = zip(*region_cell_fulldata)
    rshift_counter = 20 if map_object.get_map_bitsize() == 32 else 52
    x, y, region_idx = (
        np.array(x),
        np.array(y),
        np.array(region_idx) >> rshift_counter,
    )

    ec = endpoint_info["cell"]
    distances = np.sqrt((x - ec[0]) ** 2 + (y - ec[1]) ** 2)
    closest_idx = np.argmin(distances)

    if distances[closest_idx] > 2:  # region 내에 속하면 distance는 0 이어야하나, 애매한 경우 대비 2로 (cursor는 5 추천)
        return None

    target_region_id = int(region_idx[closest_idx])

    region_mask = region_idx == target_region_id
    region_cells = set(
        coordinate_pooling(
            list(zip(x[region_mask].tolist(), y[region_mask].tolist())),
            pool_size,
        )
    )

    non_wall_cells = region_cells.difference(wall_data["all_walls"])

    # region 내 비벽 셀을 connected component로 분할하여 endpoint가 속한 sub-region 식별
    endpoint_subregion = _find_endpoint_subregion(
        non_wall_cells, endpoint_info["pooled_cell"]
    )

    return {
        "region_id": target_region_id,
        "region_cells": region_cells,
        "non_wall_cells": non_wall_cells,
        "endpoint_subregion": endpoint_subregion,
    }


def _find_endpoint_subregion(non_wall_cells, endpoint_pooled):
    """
    [Step 6 보조] region 내 비벽 셀을 8-연결 connected component로 분할하고,
    endpoint가 속한 component를 반환한다.

    endpoint가 비벽 셀이 아닌 경우 (벽 위에 있는 경우),
    가장 가까운 component를 반환한다.
    """
    if not non_wall_cells:
        return set()

    components = find_connected_components(list(non_wall_cells))
    if not components:
        return set()

    # endpoint가 정확히 속한 component 찾기
    for comp in components:
        if endpoint_pooled in set(comp):
            return set(comp)

    # endpoint가 어떤 component에도 없으면 (벽 위 등) 가장 가까운 component 선택
    ep_x, ep_y = endpoint_pooled
    best_comp = None
    best_dist = float("inf")
    for comp in components:
        for cx, cy in comp:
            d = abs(cx - ep_x) + abs(cy - ep_y)
            if d < best_dist:
                best_dist = d
                best_comp = comp
                if d <= 1:
                    return set(best_comp)

    return set(best_comp) if best_comp else set()


def _sorted_xy_pairs(cell_set):
    """풀링/native 셀 집합을 [[x, y], ...] 로 정렬하여 반환 (JSON·시각화용)."""
    return [[int(a), int(b)] for a, b in sorted(cell_set)]


def _fill_debug_region_viz_coords(
    result,
    map_object,
    endpoint_info,
    wall_data,
    reachable_cells,
    all_region_cells,
    pool_size,
):
    """
    [Step 6a] region / sub-region / sub-region 내 reachable 셀 좌표를 result에 채운다.
    show_region_reachable_cell() 디버그용.
    """
    empty = {
        "blk_viz_region_pooled": [],
        "blk_viz_subregion_pooled": [],
        "blk_viz_reachable_sub_pooled": [],
        "blk_viz_region_native": [],
        "blk_viz_subregion_native": [],
        "blk_viz_reachable_sub_native": [],
    }
    if result.get("blk_region_id", -1) == -1:
        result.update(empty)
        return

    region_info = _get_endpoint_region_info(
        map_object, endpoint_info, wall_data, pool_size
    )
    if region_info is None:
        result.update(empty)
        return

    region_cells = region_info["region_cells"]
    subregion_cells = region_info["endpoint_subregion"]
    if all_region_cells:
        reachable_in_regions = reachable_cells.intersection(all_region_cells)
    else:
        reachable_in_regions = reachable_cells
    reachable_in_subregion = reachable_in_regions.intersection(subregion_cells)

    result["blk_viz_region_pooled"] = _sorted_xy_pairs(region_cells)
    result["blk_viz_subregion_pooled"] = _sorted_xy_pairs(subregion_cells)
    result["blk_viz_reachable_sub_pooled"] = _sorted_xy_pairs(reachable_in_subregion)

    region_cell_fulldata = map_object.get_cell_fulldata("REGION_ID", enlarge_scale=1)
    if not len(region_cell_fulldata):
        result["blk_viz_region_native"] = []
        result["blk_viz_subregion_native"] = []
        result["blk_viz_reachable_sub_native"] = []
        return

    rid = result["blk_region_id"]
    x, y, region_idx = zip(*region_cell_fulldata)
    rshift_counter = 20 if map_object.get_map_bitsize() == 32 else 52
    x = np.array(x)
    y = np.array(y)
    region_idx = (np.array(region_idx) >> rshift_counter).astype(np.int64)
    mask = region_idx == rid
    native_region = [(int(a), int(b)) for a, b in zip(x[mask].tolist(), y[mask].tolist())]
    result["blk_viz_region_native"] = [[cx, cy] for cx, cy in native_region]

    sub_native = []
    reach_native = []
    for cx, cy in native_region:
        px, py = coordinate_pooling([(cx, cy)], pool_size)[0]
        p = (int(px), int(py))
        if p in subregion_cells:
            sub_native.append([cx, cy])
        if p in reachable_in_subregion:
            reach_native.append([cx, cy])

    result["blk_viz_subregion_native"] = sub_native
    result["blk_viz_reachable_sub_native"] = reach_native


# 접경 분석: 풀링 벽 셀 기준 BFS 깊이 상한(벽 두께), 맞닿은 벽 띠 최소 길이(풀링 셀 개수)
BORDER_MAX_WALL_HOPS_POOLED = 2
BORDER_MIN_BORDER_CELLS_POOLED = 5


def _bfs_walls_only_bounded(seed_walls, all_walls, max_hops):
    """시드 벽에서 벽만 8방 BFS. 시드 hop=0, 벽에서 이웃 벽으로 한 칸마다 hop+1.
    hop이 max_hops 이하인 풀링 벽 셀만 반환.
    """
    visited = {}
    queue = deque()
    for w in seed_walls:
        visited[w] = 0
        queue.append((w, 0))
    while queue:
        (wx, wy), h = queue.popleft()
        if h >= max_hops:
            continue
        nh = h + 1
        for dx, dy in NEIGHBORS_8:
            nx, ny = wx + dx, wy + dy
            if (nx, ny) not in all_walls:
                continue
            if (nx, ny) not in visited or visited[(nx, ny)] > nh:
                visited[(nx, ny)] = nh
                if nh <= max_hops:
                    queue.append(((nx, ny), nh))
    return set(visited.keys())


def _push_if_closer(visited, queue, cell, nd):
    "BFS relax step: record/enqueue cell at distance nd if unseen or a shorter path is found."
    if cell not in visited or visited[cell] > nd:
        visited[cell] = nd
        queue.append((cell, nd))


def _bfs_from_foreign_region_bounded(
    adj_rid, reachable_cells, cell_to_regions, all_walls, max_hops,
):
    """adj_rid region에서 reachable 없이 R·벽만 따라 BFS. 벽 셀은 R에서의 최단 경로
    길이(칸 수)가 max_hops 이하인 것만 수집."""
    visited = {}
    queue = deque()
    for (px, py), rids in cell_to_regions.items():
        if adj_rid in rids:
            visited[(px, py)] = 0
            queue.append(((px, py), 0))
    wall_cells = set()
    while queue:
        (cx, cy), d = queue.popleft()
        if d >= max_hops:
            continue
        nd = d + 1
        for dx, dy in NEIGHBORS_8:
            nx, ny = cx + dx, cy + dy
            if (nx, ny) in reachable_cells:
                continue
            if (nx, ny) in all_walls:
                if nd <= max_hops:
                    wall_cells.add((nx, ny))
                    _push_if_closer(visited, queue, (nx, ny), nd)
            elif (nx, ny) in cell_to_regions:
                if adj_rid in cell_to_regions[(nx, ny)]:
                    _push_if_closer(visited, queue, (nx, ny), nd)
    return wall_cells


def _filter_border_pooled_min_component(border_walls, min_cells):
    """8연결 성분 중 풀링 셀 개수가 min_cells 이상인 벽만 합쳐 반환."""
    if not border_walls or min_cells <= 1:
        return border_walls
    components = find_connected_components(list(border_walls))
    kept = set()
    for comp in components:
        if len(comp) >= min_cells:
            kept.update(comp)
    return kept


def _format_border_wall_summary(native_counts, obs_detail):
    "Build the per-border wall-type summary string (behavior-preserving extraction)."
    parts = []
    for wt in ALL_WALL_TYPE_KEYS:
        cnt = native_counts.get(wt, 0)
        if cnt > 0:
            if wt == "OBSTACLE" and obs_detail:
                parts.append(f"{wt}({obs_detail})")
            else:
                parts.append(f"{wt}({cnt})")
    return " ".join(parts) if parts else "none"


def _build_border_region_entry(
    adj_rid, border_walls_pooled, pool_size, walls_by_type_native,
    obstacle_list, component_context, endpoint_region_id,
):
    "Build one adjacent-region border entry + its summary line (behavior-preserving extraction)."
    border_native = _expand_pooled_to_native(border_walls_pooled, pool_size)
    native_counts = _count_wall_types_in_native_area(
        border_native, walls_by_type_native
    )

    obs_detail = ""
    if native_counts.get("OBSTACLE", 0) > 0:
        obs_detail = _match_obstacles_in_area(border_native, obstacle_list)

    component_candidates = _analyze_component_candidates(
        border_native, component_context
    )
    component_detail = _format_component_candidates(component_candidates)

    entry = {
        "adj_region": adj_rid,
        "wall_counts": native_counts,
        "obs_detail": obs_detail,
        "component_candidates": component_candidates,
        "component_detail": component_detail,
    }
    wall_str = _format_border_wall_summary(native_counts, obs_detail)
    summary = f"{endpoint_region_id}-{adj_rid}: {wall_str}"
    return entry, summary


def _fill_border_analysis(
    result, map_object, wall_data, reachable_cells, pool_size, component_context=None,
):
    """
    [Step 6b] 종료 지점 region과 인접 region 간 접경 벽 분석 (reachable∩본 region만 사용).

    풀링 좌표 기준:
      - 교집합 영역 경계 벽, R 쪽 hop 상한 BORDER_MAX_WALL_HOPS_POOLED(3)
      - 벽 교집합 8연결 성분 중 BORDER_MIN_BORDER_CELLS_POOLED(5) 미만 제외
    """
    endpoint_region_id = result["blk_region_id"]
    if endpoint_region_id == -1:
        return

    # 모든 region cell의 풀링 좌표 → region_id 매핑
    region_cell_fulldata = map_object.get_cell_fulldata("REGION_ID", enlarge_scale=1)
    if not len(region_cell_fulldata):
        return

    x, y, region_idx = zip(*region_cell_fulldata)
    rshift_counter = 20 if map_object.get_map_bitsize() == 32 else 52
    x, y, region_idx = (
        np.array(x),
        np.array(y),
        np.array(region_idx) >> rshift_counter,
    )

    region_mask = region_idx == endpoint_region_id
    endpoint_region_cells = set(
        coordinate_pooling(
            list(zip(x[region_mask].tolist(), y[region_mask].tolist())),
            pool_size,
        )
    )
    reachable_in_own_region = reachable_cells.intersection(endpoint_region_cells)
    if not reachable_in_own_region:
        return

    pooled_coords = coordinate_pooling(
        list(zip(x.tolist(), y.tolist())), pool_size
    )
    # 풀링 셀 → region_id 집합 매핑 (경계 셀은 여러 region에 걸칠 수 있음)
    cell_to_regions = {}
    for (px, py), rid in zip(pooled_coords, region_idx.tolist()):
        rid_int = int(rid)
        key = (px, py)
        if key not in cell_to_regions:
            cell_to_regions[key] = set()
        cell_to_regions[key].add(rid_int)

    # 이 방 안의 reachable만 기준으로 경계 벽 수집
    all_walls = wall_data["all_walls"]
    boundary_walls = set()
    for cx, cy in reachable_in_own_region:
        for dx, dy in NEIGHBORS_8:
            nx, ny = cx + dx, cy + dy
            if (nx, ny) in all_walls:
                boundary_walls.add((nx, ny))

    # reachable 쪽: 경계 벽에서 풀링 벽만 따라 최대 BORDER_MAX_WALL_HOPS_POOLED hop
    walls_from_reachable = _bfs_walls_only_bounded(
        boundary_walls, all_walls, BORDER_MAX_WALL_HOPS_POOLED,
    )

    # 후보 외부 region ID 수집
    foreign_region_ids = set()
    for rids in cell_to_regions.values():
        foreign_region_ids.update(r for r in rids if r != endpoint_region_id)

    # 각 외부 region R: R에서 동일 hop 상한으로 확장한 벽 ∩ 위 집합
    # 외부 BFS는 이 방의 reachable∩region 영역으로는 진입하지 않음
    border_by_region = {}
    for adj_rid in foreign_region_ids:
        walls_from_foreign = _bfs_from_foreign_region_bounded(
            adj_rid, reachable_in_own_region, cell_to_regions, all_walls,
            BORDER_MAX_WALL_HOPS_POOLED,
        )
        border_walls = walls_from_reachable.intersection(walls_from_foreign)
        border_walls = _filter_border_pooled_min_component(
            border_walls, BORDER_MIN_BORDER_CELLS_POOLED,
        )
        if border_walls:
            border_by_region[adj_rid] = border_walls

    # 인접 region별 벽 종류 분석 (native 해상도)
    walls_by_type_native = wall_data["by_type_native"]
    obstacle_list = []
    if map_object.metaObj is not None:
        obstacle_list = map_object.metaObj.obstacle_list

    result["blk_border_count"] = len(border_by_region)

    border_data = []
    border_summaries = []

    for adj_rid in sorted(border_by_region.keys()):
        entry, summary = _build_border_region_entry(
            adj_rid, border_by_region[adj_rid], pool_size,
            walls_by_type_native, obstacle_list, component_context,
            endpoint_region_id,
        )
        border_data.append(entry)
        border_summaries.append(summary)

    result["blk_border_detail"] = "; ".join(border_summaries)
    result["blk_border_data"] = border_data


def _set_nearest_native_coords(result, kind, native_cell, pooled_x, pooled_y, pool_size):
    "Set blk_traj_nearest_{kind}_{cell,mm}_{x,y}; use native cell if present else pooled-center fallback."
    if native_cell is not None:
        cell_x, cell_y = native_cell[0], native_cell[1]
    else:
        cell_x, cell_y = pooled_x * pool_size, pooled_y * pool_size
    result[f"blk_traj_nearest_{kind}_cell_x"] = cell_x
    result[f"blk_traj_nearest_{kind}_cell_y"] = cell_y
    result[f"blk_traj_nearest_{kind}_mm_x"] = cell_x * 40
    result[f"blk_traj_nearest_{kind}_mm_y"] = cell_y * 40


def _fill_past_trajectory_blockage(
    result, map_object, wall_data, reachable_cells, all_region_cells, pool_size,
    component_context=None,
):
    """
    [Step 7] 과거 궤적을 분석하여, endpoint에서 가장 가까운 단일 차단 지점을 찾는다.

    "차단 지점"이란: 도달 가능 영역 경계의 벽 셀 중, 과거에 로봇이 지나갔으나
    현재는 도달 불가능한 궤적 셀에 인접한 벽. 즉, 이 벽이 로봇의 복귀를 막는 지점.

    공간 탐색(flood fill, 경계 식별)은 풀링 좌표로 수행하고,
    벽 종류 식별과 좌표 보고는 native cell 해상도로 수행한다.
    """
    walls_by_type_native = wall_data["by_type_native"]
    all_walls = wall_data["all_walls"]

    if not map_object.trajectory:
        return

    # 차단 지점은 청소던 이동이던 type을 신경쓰지 않음. resample_cleaning_trajectory 함수는 무시!!!!!
    fine_trajectory = resample_trajectory(map_object.trajectory)
    traj_cells_raw = trajectories_to_cells(fine_trajectory)

    # native 궤적 셀 (벽 종류 식별 및 정확한 좌표 보고용)
    traj_cells_native = set((int(x), int(y)) for x, y in traj_cells_raw)

    traj_cells_pooled = set(
        (int(x), int(y)) for x, y in coordinate_pooling(traj_cells_raw, pool_size)
    )

    if all_region_cells:
        traj_cells_pooled = traj_cells_pooled.intersection(all_region_cells)

    reachable_traj = traj_cells_pooled.intersection(reachable_cells)
    unreachable_traj = traj_cells_pooled.difference(reachable_cells).difference(all_walls)

    result["blk_traj_total_cells"] = len(traj_cells_pooled)
    result["blk_traj_reachable_cells"] = len(reachable_traj)
    result["blk_traj_unreachable_cells"] = len(unreachable_traj)

    # endpoint에서 가장 가까운 단일 차단 지점 탐색 (풀링 좌표)
    # 궤적이 실제로 지나가는 벽 셀만 후보로 삼는다
    nearest = _find_nearest_blocking_point(
        (result["blk_ep_pooled_x"], result["blk_ep_pooled_y"]),
        reachable_cells, unreachable_traj, all_walls, traj_cells_pooled,
    )

    if nearest is None:
        return

    result["blk_traj_nearest_found"] = True

    wx, wy = nearest["wall"]
    tx, ty = nearest["traj"]
    result["blk_traj_nearest_wall_pooled_x"] = wx
    result["blk_traj_nearest_wall_pooled_y"] = wy
    result["blk_traj_nearest_wall_dist"] = round(nearest["dist"], 2)
    result["blk_traj_nearest_traj_pooled_x"] = tx
    result["blk_traj_nearest_traj_pooled_y"] = ty

    # native 해상도에서 정확한 벽-궤적 셀 쌍 찾기
    native_wall, native_traj, closest_distance = _find_nearest_native_pair(
        (wx, wy), (tx, ty), walls_by_type_native, traj_cells_native, pool_size,
    )

    # native 셀이 없는 경우 (VB 내부 등) 풀링 셀 중심으로 근사 (round 기반: p*ps가 중심)
    _set_nearest_native_coords(result, "wall", native_wall, wx, wy, pool_size)
    _set_nearest_native_coords(result, "traj", native_traj, tx, ty, pool_size)

    # 벽 종류 식별: native 좌표 기준 반경 2 native cell 범위에서 판단
    wc = native_wall if native_wall is not None else (wx * pool_size, wy * pool_size)
    wall_search_area = _build_filled_rect_cells(wc[0] - 2, wc[1] - 2, wc[0] + 2, wc[1] + 2)

    native_counts = _count_wall_types_in_native_area(wall_search_area, walls_by_type_native)
    for wall_type in ALL_WALL_TYPE_KEYS:
        result[f"blk_traj_bwall_{wall_type}"] = native_counts[wall_type]

    # OBSTACLE이 있으면 obstacle_list와 좌표 매핑
    obstacle_list = []
    if map_object.metaObj is not None:
        obstacle_list = map_object.metaObj.obstacle_list
    if native_counts.get("OBSTACLE", 0) > 0:
        result["blk_traj_obs_detail"] = _match_obstacles_in_area(
            wall_search_area, obstacle_list
        )

    _fill_component_candidates(
        result, "blk_traj", wall_search_area, component_context,
    )


def _find_nearest_blocking_point(endpoint_pooled, reachable_cells, unreachable_traj,
                                 wall_cells_set, traj_cells_pooled):
    """
    [Step 7 보조] 궤적이 실제로 지나가는 차단 지점 중 endpoint에서 가장 가까운 것을 찾는다.

    탐색 방법:
      1. 도달 가능 영역 경계에 인접한 벽 셀을 수집한다.
      2. 그 중 궤적이 실제로 지나가는 벽 셀만 후보로 삼는다.
         (과거에 로봇이 통과했으나 현재 벽으로 막힌 지점)
      3. 후보 벽 중 도달 불가능 궤적 셀에도 인접한 것을 찾는다.
      4. endpoint에서 유클리드 거리가 가장 가까운 하나를 선택한다.

    Returns:
        dict 또는 None: {"wall": (wx, wy), "traj": (tx, ty), "dist": float}
    """
    if not unreachable_traj:
        return None

    ep_x, ep_y = endpoint_pooled

    # 도달 가능 영역 외곽에 인접한 벽 셀 수집
    candidate_walls = set()
    for x, y in reachable_cells:
        for dx, dy in NEIGHBORS_8:
            nx, ny = x + dx, y + dy
            if (nx, ny) in wall_cells_set:
                candidate_walls.add((nx, ny))

    # 궤적이 실제로 지나가는 벽 셀만 필터링
    traj_passing_walls = candidate_walls.intersection(traj_cells_pooled)

    # 후보 벽 중 도달 불가능 궤적 셀에도 인접한 벽을 찾되, 가장 가까운 것만 선택
    best_wall = None
    best_traj = None
    best_dist = float("inf")

    for wx, wy in traj_passing_walls:
        for dx, dy in NEIGHBORS_8:
            nx, ny = wx + dx, wy + dy
            if (nx, ny) in unreachable_traj:
                dist = math.sqrt((wx - ep_x) ** 2 + (wy - ep_y) ** 2)
                if dist < best_dist:
                    best_dist = dist
                    best_wall = (wx, wy)
                    best_traj = (nx, ny)
                break

    if best_wall is None:
        return None

    return {"wall": best_wall, "traj": best_traj, "dist": best_dist}


def _classify_blockage(result):
    """
    [Step 8] 분석 결과를 종합하여 카테고리를 결정한다.

    분류 기준:
      1. 모든 방향(360°)이 차단되면 LOCAL_360 (완전히 둘러싸임)
      2. 360° 미만이지만 다른 region으로 나갈 수 없으면 REGION_ENCLOSED
      3. 그 외 NOT_BLOCKED
    """
    blocked_angle = result["blk_local_blocked_angle"]
    is_enclosed = result["blk_region_is_enclosed"]
    last40_deviation = result["last40_traj_distance"]


    # 현재 위치에서 16방향 (주변 8곳, 다음 다시 8곳 주변인 16곳)을 살피면서 뚫렸는지 확인 또는 최근 40step 궤적이 450mm 내에 stuck 되었는지 확인
    LOCAL_SURROUNED_ALLOW_LIMIT = 2   # 두 칸 까지만 surrond라고 판단
    if blocked_angle >= (360.0 - (360/16) * LOCAL_SURROUNED_ALLOW_LIMIT) or (last40_deviation <= 450):  
        return "LOCAL_360"
    elif is_enclosed:
        return "REGION_ENCLOSED"
    else:
        return "NOT_BLOCKED"


# ============================================================================
#  유틸리티
# ============================================================================


def _cell_area_sqm(pool_size=4):
    """풀링된 셀 1개의 실제 면적(m²). 1 native cell = 40mm."""
    side_m = pool_size * 40 / 1000.0
    return side_m * side_m


def _expand_pooled_to_native(pooled_cells, pool_size):
    """풀링된 좌표 집합을 native cell 좌표 집합으로 확장한다.
    coordinate_pooling이 반올림(round) 기반이므로 풀링 셀 중심은 px*ps.
    풀링 셀 (px, py) → native 셀 (px*ps - ps//2 .. px*ps + ps//2 - 1)
    """
    half = pool_size // 2
    native = set()
    for px, py in pooled_cells:
        cx0, cy0 = px * pool_size - half, py * pool_size - half
        for cx in range(cx0, cx0 + pool_size):
            for cy in range(cy0, cy0 + pool_size):
                native.add((cx, cy))
    return native


def _build_filled_rect_cells(min_x, min_y, max_x, max_y):
    """Build rectangle-filled native cells using the same fill approach as VB."""
    min_x = int(min_x)
    min_y = int(min_y)
    max_x = int(max_x)
    max_y = int(max_y)

    if min_x > max_x or min_y > max_y:
        return set()

    boundary_points = set()
    for x in range(min_x, max_x + 1):
        boundary_points.add((x, min_y))
        boundary_points.add((x, max_y))
    for y in range(min_y, max_y + 1):
        boundary_points.add((min_x, y))
        boundary_points.add((max_x, y))

    return set(fill_enclosed_regions_vectorized(list(boundary_points)))


def _enrich_component_spec(raw_spec, map_object, online_cell_bits, meta_obj):
    "Enrich one component spec with its cells/items/filled_items (behavior-preserving extraction)."
    spec = dict(raw_spec)
    kind = spec["kind"]
    key = spec["key"]
    spec["label"] = spec.get("label", WALL_TYPE_DESCRIPTIONS.get(key, key))

    if kind == "cell_type":
        if key in online_cell_bits:
            spec["cells"] = set(map_object.get_cell_position(key, scale=1))
        else:
            spec["cells"] = set()
    elif kind == "obstacle":
        spec["items"] = list(getattr(meta_obj, "obstacle_list", []) or [])
    elif kind == "meta_bbox":
        list_attr = spec["list_attr"]
        spec["items"] = (
            list(getattr(meta_obj, list_attr, []) or []) if meta_obj else []
        )
        spec["filled_items"] = [
            {
                "item": item,
                "cells": _build_filled_rect_cells(
                    item.min_x, item.min_y, item.max_x, item.max_y
                ),
            }
            for item in spec["items"]
        ]
    else:
        raise ValueError(f"Unsupported blockage component kind: {kind}")

    return spec


def _build_blockage_component_context(map_object, component_candidates=None):
    """Build cached data used only for the final blockage-component analysis."""
    specs = (
        BLOCKAGE_COMPONENT_CANDIDATES
        if component_candidates is None
        else component_candidates
    )
    online_cell_bits = getattr(map_object, "online_cell_bits", {}) or {}
    meta_obj = getattr(map_object, "metaObj", None)

    return [
        _enrich_component_spec(raw_spec, map_object, online_cell_bits, meta_obj)
        for raw_spec in specs
    ]


def _fill_component_candidates(result, prefix, native_area, component_context):
    candidates = _analyze_component_candidates(native_area, component_context)
    result[f"{prefix}_component_candidates"] = candidates
    result[f"{prefix}_component_detail"] = _format_component_candidates(candidates)


def _match_cell_type_candidate(native_area, spec):
    "cell_type matcher (behavior-preserving extraction); returns candidate dict or None."
    count = len(native_area.intersection(spec["cells"]))
    if count <= 0:
        return None
    return {
        "key": spec["key"], "label": spec["label"], "kind": "cell_type",
        "count": count, "details": [],
    }


def _match_obstacle_candidate(native_area, spec):
    "obstacle matcher (behavior-preserving extraction); returns candidate dict or None."
    matched = []
    for obs in spec["items"]:
        if (obs.x, obs.y) in native_area:
            matched.append(f"{obs.category} ({obs.score:.2f})")
    if not matched:
        return None
    return {
        "key": spec["key"], "label": spec["label"], "kind": "obstacle",
        "count": len(matched), "details": matched,
    }


def _match_meta_bbox_candidate(native_area, spec):
    "meta_bbox matcher (behavior-preserving extraction); returns candidate dict or None."
    matched = []
    total_overlap = 0
    for filled_item in spec.get("filled_items", []):
        item = filled_item["item"]
        item_cells = filled_item["cells"]
        if not item_cells:
            continue

        overlap = len(native_area.intersection(item_cells))
        if overlap <= 0:
            continue

        total_overlap += overlap
        parts = [
            f"{field}={getattr(item, field)}"
            for field in spec.get("detail_fields", [])
        ]
        parts.append(f"cells={overlap}")
        matched.append(", ".join(parts))

    if total_overlap <= 0:
        return None

    return {
        "key": spec["key"], "label": spec["label"], "kind": "meta_bbox",
        "count": total_overlap, "details": matched,
    }


_COMPONENT_MATCHERS = {
    "cell_type": _match_cell_type_candidate,
    "obstacle": _match_obstacle_candidate,
    "meta_bbox": _match_meta_bbox_candidate,
}


def _analyze_component_candidates(native_area, component_context):
    """Analyze which configured cell candidates overlap the given native-cell area."""
    if not native_area or not component_context:
        return []

    native_area = set((int(x), int(y)) for x, y in native_area)

    candidates = []
    for spec in component_context:
        matcher = _COMPONENT_MATCHERS.get(spec["kind"])
        if matcher is None:
            continue
        candidate = matcher(native_area, spec)
        if candidate is not None:
            candidates.append(candidate)

    candidates.sort(key=lambda item: (-item["count"], item["key"]))
    return candidates


def _format_component_candidates(candidates):
    if not candidates:
        return ""

    parts = []
    for candidate in candidates:
        if candidate["details"]:
            detail = ", ".join(candidate["details"])
            parts.append(f"{candidate['label']}({candidate['count']}): {detail}")
        else:
            parts.append(f"{candidate['label']}({candidate['count']})")
    return "; ".join(parts)


def _count_wall_types_in_native_area(native_area, walls_by_type_native):
    """native cell 영역 내의 벽 종류별 셀 수를 센다. (set intersection 사용)"""
    counts = {}
    for wall_type in ALL_WALL_TYPE_KEYS:
        native_walls = walls_by_type_native.get(wall_type, set())
        counts[wall_type] = len(native_area.intersection(native_walls))
    return counts


def _find_nearest_native_pair(wall_pooled, traj_pooled, walls_by_type_native,
                              traj_cells_native, pool_size):
    """풀링된 차단 벽 좌표와 궤적 좌표 내에서 실제 native cell 쌍을 찾는다.

    각 풀링 셀을 pool_size×pool_size native 셀로 확장한 뒤,
    벽-궤적 간 거리가 가장 가까운 native cell 쌍을 선택한다.

    Returns:
        (native_wall, native_traj) 또는 (None, None)
    """
    wall_natives = _collect_wall_natives_in_pooled(
        wall_pooled, pool_size, walls_by_type_native
    )
    traj_natives = _collect_traj_natives_in_pooled(
        traj_pooled, pool_size, traj_cells_native
    )

    if not wall_natives or not traj_natives:
        return None, None, None

    return _nearest_cell_pair(wall_natives, traj_natives)


def _collect_wall_natives_in_pooled(wall_pooled, pool_size, walls_by_type_native):
    "Native wall cells inside a pooled cell. Insertion order matches the original loop exactly."
    wpx, wpy = wall_pooled
    half = pool_size // 2
    wx0, wy0 = wpx * pool_size - half, wpy * pool_size - half
    wall_natives = set()
    for wall_type in ALL_WALL_TYPE_KEYS:
        wt_cells = walls_by_type_native.get(wall_type, set())
        for cx in range(wx0, wx0 + pool_size):
            for cy in range(wy0, wy0 + pool_size):
                if (cx, cy) in wt_cells:
                    wall_natives.add((cx, cy))
    return wall_natives


def _collect_traj_natives_in_pooled(traj_pooled, pool_size, traj_cells_native):
    "Native trajectory cells inside a pooled cell (list; original append order preserved)."
    tpx, tpy = traj_pooled
    half = pool_size // 2
    tx0, ty0 = tpx * pool_size - half, tpy * pool_size - half
    traj_natives = []
    for cx in range(tx0, tx0 + pool_size):
        for cy in range(ty0, ty0 + pool_size):
            if (cx, cy) in traj_cells_native:
                traj_natives.append((cx, cy))
    return traj_natives


def _nearest_cell_pair(wall_natives, traj_natives):
    "Closest (wall, traj) native pair by squared distance; ties resolved by original iteration order."
    best_wall = None
    best_traj = None
    best_dist = float("inf")
    for wc in wall_natives:
        for tc in traj_natives:
            d = (wc[0] - tc[0]) ** 2 + (wc[1] - tc[1]) ** 2
            if d < best_dist:
                best_dist = d
                best_wall = wc
                best_traj = tc

    return best_wall, best_traj, math.ceil(best_dist)


def _match_obstacles_in_area(native_area, obstacle_list):
    """native cell 영역 내에 위치한 obstacle을 x,y 좌표로 매핑하여 찾는다.
    obstacle의 (x, y)는 cell 좌표이므로 native cell 좌표와 직접 비교 가능.
    Returns:
        str: 매칭된 장애물 정보 문자열 ("category (score), ...")
    """
    if not obstacle_list:
        return ""
    matched = []
    for obs in obstacle_list:
        if (obs.x, obs.y) in native_area:
            matched.append(f"{obs.category} ({obs.score:.2f})")
    return ", ".join(matched)


def _make_empty_result(direction_resolution=16, search_radius=2):
    """
    모든 key가 포함된 기본값 result dict를 생성한다.
    궤적이 없거나 에러 시에도 모든 key가 존재하도록 보장한다.
    """
    result = {
        # 종합 분류
        "blk_category": "NO_TRAJECTORY",
        # 종료 지점
        "blk_ep_mm_x": 0,
        "blk_ep_mm_y": 0,
        "blk_ep_cell_x": 0,
        "blk_ep_cell_y": 0,
        "blk_ep_pooled_x": 0,
        "blk_ep_pooled_y": 0,
        # 로컬 차단
        "blk_local_blocked_angle": 0.0,
        "blk_local_blocked_directions": 0,
        "blk_local_total_directions": direction_resolution,
        "blk_local_search_radius": search_radius,
        "blk_local_endpoint_on_wall": False,
        # 영역(Region) 차단
        "blk_region_reachable_cells": 0,
        "blk_region_reachable_sqm": 0.0,
        "blk_region_id": -1,
        "blk_region_subregion_cells": -1,
        "blk_region_subregion_sqm": -1.0,
        "blk_region_enclosure_ratio": -1.0,
        "blk_region_reaches_other_cells": 0,
        "blk_region_reaches_other": False,
        "blk_region_is_enclosed": False,
        # 인접 Region 접경 벽 분석
        "blk_border_count": 0,
        "blk_border_detail": "",
        "blk_border_data": [],
        # 과거 궤적 차단 - 기본 통계
        "blk_traj_total_cells": 0,
        "blk_traj_reachable_cells": 0,
        "blk_traj_unreachable_cells": 0,
        # 과거 궤적 차단 - 가장 가까운 차단 지점 (단일)
        "blk_traj_nearest_found": False,
        "blk_traj_nearest_wall_pooled_x": 0,
        "blk_traj_nearest_wall_pooled_y": 0,
        "blk_traj_nearest_wall_cell_x": 0,
        "blk_traj_nearest_wall_cell_y": 0,
        "blk_traj_nearest_wall_mm_x": 0,
        "blk_traj_nearest_wall_mm_y": 0,
        "blk_traj_nearest_wall_dist": 0.0,
        "blk_traj_nearest_traj_pooled_x": 0,
        "blk_traj_nearest_traj_pooled_y": 0,
        "blk_traj_nearest_traj_cell_x": 0,
        "blk_traj_nearest_traj_cell_y": 0,
        "blk_traj_nearest_traj_mm_x": 0,
        "blk_traj_nearest_traj_mm_y": 0,
    }

    # 벽 종류별 분포 key 생성 (로컬 / region 경계 / 궤적 차단 각각)
    for wall_type in ALL_WALL_TYPE_KEYS:
        result[f"blk_local_wall_{wall_type}"] = 0
        result[f"blk_region_bwall_{wall_type}"] = 0
        result[f"blk_traj_bwall_{wall_type}"] = 0  # 차단 지점의 벽 종류 (0 또는 1)

    # OBSTACLE 장애물 상세 (obstacle_list 좌표 매핑 결과)
    result["blk_local_obs_detail"] = ""
    result["blk_region_obs_detail"] = ""
    result["blk_traj_obs_detail"] = ""
    result["blk_local_component_candidates"] = []
    result["blk_local_component_detail"] = ""
    result["blk_region_component_candidates"] = []
    result["blk_region_component_detail"] = ""
    result["blk_traj_component_candidates"] = []
    result["blk_traj_component_detail"] = ""

    # 디버그 시각화: [[x,y], ...] (pooled 또는 native cell 좌표)
    result["blk_viz_region_pooled"] = []
    result["blk_viz_subregion_pooled"] = []
    result["blk_viz_reachable_sub_pooled"] = []
    result["blk_viz_region_native"] = []
    result["blk_viz_subregion_native"] = []
    result["blk_viz_reachable_sub_native"] = []

    return result


# ============================================================================
#  결과 출력 함수
# ============================================================================


def _format_wall_section(result, prefix):
    """지정된 prefix의 벽 종류 분포를 읽기 쉬운 문자열로 변환한다.
    OBSTACLE의 경우, obstacle_list 매핑 결과가 있으면 셀 수 대신
    category (score)를 출력한다.
    """
    obs_detail_map = {
        "blk_local_wall_": "blk_local_obs_detail",
        "blk_region_bwall_": "blk_region_obs_detail",
        "blk_traj_bwall_": "blk_traj_obs_detail",
    }
    obs_detail = result.get(obs_detail_map.get(prefix, ""), "")

    total = sum(result.get(f"{prefix}{wt}", 0) for wt in ALL_WALL_TYPE_KEYS)
    if total == 0:
        return "    (벽 셀 없음)"

    lines = []
    items = [(wt, result.get(f"{prefix}{wt}", 0)) for wt in ALL_WALL_TYPE_KEYS]
    for wall_type, count in sorted(items, key=lambda x: -x[1]):
        if count > 0:
            desc = WALL_TYPE_DESCRIPTIONS.get(wall_type, wall_type)
            pct = count / total * 100
            if wall_type == "OBSTACLE" and obs_detail:
                lines.append(
                    f"    {desc:16s} ({wall_type:20s}): {obs_detail}"
                )
            else:
                lines.append(
                    f"    {desc:16s} ({wall_type:20s}): {count:5d}셀 ({pct:5.1f}%)"
                )
    return "\n".join(lines) if lines else "    (벽 셀 없음)"


def print_blockage_analysis(result):
    """
    분석 결과(flat dict)를 사람이 읽기 좋은 형태로 출력한다.
    """
    cat = result["blk_category"]
    if cat == "NO_TRAJECTORY":
        print("[정보] 궤적 데이터가 없습니다.")
        return

    print("=" * 72)
    print("  청소기 궤적 종료 지점 차단 분석 결과")
    print("=" * 72)

    # ── 종합 분류 ──
    print(f"\n■ 종합 분류: {cat} ({CATEGORY_DESCRIPTIONS.get(cat, cat)}) ")

    # ── 종료 지점 ──
    print(f"\n■ 궤적 종료 지점: (방 ID :  {result['blk_region_id']})")
    print(f"  좌표 (mm):     ({result['blk_ep_mm_x']:+d}, {result['blk_ep_mm_y']:+d})")
    print(f"  좌표 (cell):   ({result['blk_ep_cell_x']:+d}, {result['blk_ep_cell_y']:+d})")
    #print(f"  좌표 (pooled): ({result['blk_ep_pooled_x']:+d}, {result['blk_ep_pooled_y']:+d})")

    # ── 로컬 차단 ──
    print(f"\n■ 주변(로컬) 차단 분석 (탐색 반경: pooling 후 {result['blk_local_search_radius']} 셀)")
    print(
        f"  차단 각도: {result['blk_local_blocked_angle']:.1f}°"
        f" ({result['blk_local_blocked_directions']}/{result['blk_local_total_directions']} 방향)"
    )
    print(f"  같은 자리에서 계속 맴돔 : {result['last40_traj_distance'] <= 450}({np.round(result['last40_traj_distance'])}mm)")
    on_wall_str = "예" if result["blk_local_endpoint_on_wall"] else "아니오"
    print(f"  종료 지점이 벽 셀 위: {on_wall_str}")

    if cat == "LOCAL_360":
        print(f"  주변 벽 종류 분포:")
        print(_format_wall_section(result, "blk_local_wall_"))
        if result.get("blk_local_component_detail"):
            print("  Local component candidates:")
            print(f"    {result['blk_local_component_detail']}")

    # ── 영역 차단 ──
    print(f"\n■ 영역(Region) 차단 분석")
    print(
        f"  도달 가능 영역 (region 내): {result['blk_region_reachable_cells']}셀"
        f" ({result['blk_region_reachable_sqm']:.3f} m²)"
    )
    if result["blk_region_id"] != -1:
        print(f"  소속 Region ID: {result['blk_region_id']}")
        if result["blk_region_subregion_cells"] >= 0:
            print(
                f"  소속 Sub-region: {result['blk_region_subregion_cells']}셀"
                f" ({result['blk_region_subregion_sqm']:.3f} m²)"
            )
        if result["blk_region_enclosure_ratio"] >= 0:
            print(f"  도달 비율 (flood fill / sub-region): {result['blk_region_enclosure_ratio']:.2%}")
        reaches_str = "예" if result["blk_region_reaches_other"] else "아니오"
        print(f"  다른 Region 도달 가능: {reaches_str}")
    else:
        print(f"  (Region 정보 없음)")

    enclosed_str = "예" if result["blk_region_is_enclosed"] else "아니오"
    print(f"  영역 갇힘 판정: {enclosed_str}")

    # print(f"  도달 영역 경계 벽 종류 분포:")
    # if result.get("blk_region_component_detail"):
    #     print("  Boundary component candidates:")
    #     print(f"    {result['blk_region_component_detail']}")

    # print(_format_wall_section(result, "blk_region_bwall_"))

    # ── 인접 Region 접경 벽 분석 ──
    
    if cat == 'REGION_ENCLOSED':
        print(f"\n■ 인접 Region 접경 벽 분석")
        if result["blk_border_count"] > 0:
            print(f"  인접 Region 수: {result['blk_border_count']}")
            for border in result.get("blk_border_data", []):
                adj_rid = border["adj_region"]
                print(f"  ── Region {result['blk_region_id']}-{adj_rid} 접경 ──")
                wall_counts = border["wall_counts"]
                total = sum(wall_counts.get(wt, 0) for wt in ALL_WALL_TYPE_KEYS)
                if total == 0:
                    print(f"    (벽 셀 없음)")
                else:
                    for wt in ALL_WALL_TYPE_KEYS:
                        cnt = wall_counts.get(wt, 0)
                        if cnt > 0:
                            desc = WALL_TYPE_DESCRIPTIONS.get(wt, wt)
                            pct = cnt / total * 100
                            if wt == "OBSTACLE" and border["obs_detail"]:
                                print(
                                    f"    {desc:16s} ({wt:20s}): {border['obs_detail']}"
                                )
                            else:
                                print(
                                    f"    {desc:16s} ({wt:20s}): {cnt:5d}셀 ({pct:5.1f}%)"
                                )
                if border.get("component_detail"):
                    print(f"    Component candidates: {border['component_detail']}")
    else:
        print(f"\n■ 인접 Region 접경 벽 분석 SKIP (종합분류 결과 {cat})")

    # ── 과거 궤적 차단 ──
    # print(f"\n■ 과거 궤적 차단 분석 (가장 가까운 차단 지점)")
    # print(f"  전체 궤적 셀 수:     {result['blk_traj_total_cells']}")
    # print(f"  도달 가능 궤적 셀:   {result['blk_traj_reachable_cells']}")
    # print(f"  도달 불가능 궤적 셀: {result['blk_traj_unreachable_cells']}")
    # if result["blk_traj_nearest_found"]:
    #     print(f"  ── 가장 가까운 차단 지점 ──")
    #     # print(f"  차단 벽 좌표 (pooled): ({result['blk_traj_nearest_wall_pooled_x']}, {result['blk_traj_nearest_wall_pooled_y']})")
    #     print(f"  차단 벽 좌표 (cell):   ({result['blk_traj_nearest_wall_cell_x']}, {result['blk_traj_nearest_wall_cell_y']})")
    #     print(f"  차단 벽 좌표 (mm):     ({result['blk_traj_nearest_wall_mm_x']}, {result['blk_traj_nearest_wall_mm_y']})")
    #     print(f"  endpoint 로부터 거리:  {result['blk_traj_nearest_wall_dist']:.2f} (pooled 셀)")
    #     # print(f"  차단된 궤적 좌표 (pooled): ({result['blk_traj_nearest_traj_pooled_x']}, {result['blk_traj_nearest_traj_pooled_y']})")
    #     print(f"  차단된 궤적 좌표 (cell):   ({result['blk_traj_nearest_traj_cell_x']}, {result['blk_traj_nearest_traj_cell_y']})")
    #     print(f"  차단된 궤적 좌표 (mm):     ({result['blk_traj_nearest_traj_mm_x']}, {result['blk_traj_nearest_traj_mm_y']})")
    #     print(f"  차단 벽 종류:")
    #     print(_format_wall_section(result, "blk_traj_bwall_"))
    # else:
    #     print(f"  (차단 지점 없음: 과거 궤적이 벽으로 막힌 부분 없음)")

    print("\n" + "=" * 72)


def show_region_reachable_cell(
    result,
    pooled_coords=True,
    ax=None,
    figsize=(6, 6),
    show=True,
    title=None,
):
    """
    analyze_trajectory_endpoint_blockage 결과로 region / sub-region / sub-region 내 reachable
    셀을 scatter로 표시한다 (디버깅용).

    Args:
        result: analyze_trajectory_endpoint_blockage 반환 dict
        pooled_coords: True면 풀링 셀 좌표, False면 원본(native) cell 좌표
        ax: 기존 matplotlib Axes (None이면 새 Figure 생성)
        figsize: 새 Figure 사용 시 크기
        show: True면 plt.show() 호출
        title: 그림 제목 (None이면 자동)

    Returns:
        (fig, ax) 또는 (None, ax) — ax만 넘긴 경우 fig는 None
    """
    import matplotlib.pyplot as plt

    try:
        import seaborn as sns
    except ImportError:
        sns = None

    if result.get("blk_category") == "NO_TRAJECTORY":
        print("[show_region_reachable_cell] 궤적 없음 — 표시 생략")
        return None, None

    suffix = "pooled" if pooled_coords else "native"
    k_reg = f"blk_viz_region_{suffix}"
    k_sub = f"blk_viz_subregion_{suffix}"
    k_rch = f"blk_viz_reachable_sub_{suffix}"

    reg = result.get(k_reg) or []
    sub = result.get(k_sub) or []
    rch = result.get(k_rch) or []

    if not reg and result.get("blk_region_id", -1) == -1:
        print("[show_region_reachable_cell] Region 정보 없음 — 표시할 좌표 없음")
        return None, None

    def _xy(pairs):
        if not pairs:
            return np.array([]), np.array([])
        a = np.asarray(pairs, dtype=float)
        return a[:, 0], a[:, 1]

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        created_fig = True
    else:
        fig = ax.figure

    x_r, y_r = _xy(reg)
    x_s, y_s = _xy(sub)
    x_c, y_c = _xy(rch)

    coord_label = "pooled cell" if pooled_coords else "native cell"

    if sns is not None:
        if len(x_r):
            sns.scatterplot(
                x=x_r, y=y_r, ax=ax, s=12, alpha=0.35, color="steelblue",
                label=f"Region 전체 ({coord_label})",
            )
        if len(x_s):
            sns.scatterplot(
                x=x_s, y=y_s, ax=ax, s=18, alpha=0.55, color="royalblue",
                label=f"Sub-region ({coord_label})",
            )
        if len(x_c):
            sns.scatterplot(
                x=x_c, y=y_c, ax=ax, s=22, alpha=0.85, color="darkorange",
                label=f"Sub-region ∩ reachable ({coord_label})",
            )
    else:
        if len(x_r):
            ax.scatter(x_r, y_r, s=10, alpha=0.35, c="steelblue", label="Region 전체")
        if len(x_s):
            ax.scatter(x_s, y_s, s=16, alpha=0.55, c="royalblue", label="Sub-region")
        if len(x_c):
            ax.scatter(x_c, y_c, s=20, alpha=0.85, c="darkorange", label="Sub-region ∩ reachable")

    # 종료 지점
    if pooled_coords:
        ex, ey = result["blk_ep_pooled_x"], result["blk_ep_pooled_y"]
    else:
        ex, ey = result["blk_ep_cell_x"], result["blk_ep_cell_y"]
    ax.scatter([ex], [ey], s=120, c="black", marker="*", zorder=5, label="종료 지점")

    ax.set_aspect("equal", adjustable="box")
    #ax.invert_yaxis()
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("x (cell)")
    ax.set_ylabel("y (cell)")

    rid = result.get("blk_region_id", -1)
    if title is None:
        title = (
            f"Region / Sub-region / Reachable (rid={rid}, {coord_label})\n"
            f"n_reg={len(reg)}, n_sub={len(sub)}, n_reach={len(rch)}"
        )
    ax.set_title(title)

    if show and created_fig:
        plt.tight_layout()
        plt.show()

    return (fig, ax) if created_fig else (None, ax)
