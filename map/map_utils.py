import numpy as np
from scipy import ndimage
from functools import partial
from collections import Counter
from itertools import groupby
import itertools
from scipy.interpolate import splprep, splev, interp1d

# 벽으로 간주하는 cell type 목록 (measure_compensated_coverage 참고, REAL_WALL_CLOSE→REAL_WALL 변경)
# get_cell_position()으로 좌표를 가져올 수 있는 타입만 포함
WALL_TYPE_NAMES = [
    "REAL_WALL",
    "LIDAR_WALL_ADJUST",
    "BUMP",
    "CLIFF",
    "STATION_CLOSE",
    "3D",
    # "AUTO_OBS_CNT",  # metaObj.obstacle_list 기반의 OBSTACLE로 대체
]

# VIRTUAL_BOUNDARY, OBSTACLE 포함한 전체 벽 타입 키 목록 (flat dict key 생성용)
# OBSTACLE: metaObj.obstacle_list에서 좌표를 추출 (get_cell_position 불가)
ALL_WALL_TYPE_KEYS = WALL_TYPE_NAMES + ["VIRTUAL_BOUNDARY", "OBSTACLE"]

WALL_TYPE_DESCRIPTIONS = {
    "REAL_WALL": "벽",
    "LIDAR_WALL": "LiDAR 감지 벽",
    "BUMP": "범퍼 센서 감지",
    "CLIFF": "추락 센서 감지",
    "STATION": "충전기",
    "3D": "3D 센서 감지",
    "VIRTUAL_BOUNDARY": "가상 벽",
    "OBSTACLE": "카메라감지 물체",
}


# 이미지들을 한 줄에 images_per_row 개수만큼 표시
def display_images(images, images_per_row=4, target_size=(1024, 1024), figscale=5):
    import matplotlib.pyplot as plt
    from PIL import Image

    if isinstance(images, str):
        images = [images]

    num_images = len(images)
    rows = (num_images + images_per_row - 1) // images_per_row
    cols = min(images_per_row, num_images)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * figscale, rows * figscale))

    if rows == 1 and cols == 1:
        axes = np.array(axes)

    if rows == 1:
        axes = axes.reshape(1, -1)

    for i, ax in enumerate(axes.flat):
        if i < num_images:
            img = Image.open(images[i]).resize(target_size)
            ax.imshow(img)
            ax.set_title(str(i))
            ax.axis("off")
        else:
            ax.axis("off")

    plt.tight_layout()
    plt.show()


def check_circular_trajectory(
    trajectory,
    start_step,
    end_step=None,
    circle_length=62,
    delta_threshold=1,
    position_threshold=2,
    scale=4,
    ellipse_radius=(43, 44),
):
    """
    Circular Walk 조건
    1. 움직임이 없어야 한다. x,y의 움직임 delta값의 총합이 0에수렴
      - 최대 변이 abs(1) 이내
    2. x,y 궤적 전체의 평균값이, (max+min)/2 값에 근접
      - 오차 abs(2) 이내
    2.5 x,y 궤적이 circle center로부터 radius를 유지하는가? (대각선 line이 circle로 오인되는가?)
      - 오차 10을 magic number로 사용.
    3. x,y 궤적의 최대 변이 즉, (max-min)/2가 x,y 각각 43, 44에 수렴
      - 오차 abs(2) 이내
    """
    if len(trajectory) < circle_length:
        raise ValueError(
            f"trajectory is too short ( {len(trajectory)} >= {circle_length})"
        )

    if end_step is None:
        end_step = start_step + circle_length

    if end_step > len(trajectory) + 1:
        raise ValueError(f"{end_step} is out of trajectory ( 0 -  {len(trajectory)})")

    # prepare trajectory data
    raw_traj_x, raw_traj_y = list(zip(*trajectory[start_step:end_step]))
    traj_x, traj_y = np.array(raw_traj_x) // scale, np.array(raw_traj_y) // scale
    delta_x, delta_y = np.diff(traj_x), np.diff(traj_y)

    # condition 1 : check delta
    if abs(delta_x.mean()) > 1 or abs(delta_y.mean()) > 1:
        return None

    # condition 2 : check centroid point
    min_x, max_x = np.min(traj_x), np.max(traj_x)
    min_y, max_y = np.min(traj_y), np.max(traj_y)
    center_x, center_y = np.mean([max_x, min_x]), np.mean([max_y, min_y])
    if abs(center_x - np.mean(traj_x)) > position_threshold:
        return None
    if abs(center_y - np.mean(traj_y)) > position_threshold:
        return None

    # condition 2.5: check whether it is just a diagonal line
    radius_x, radius_y = traj_x - center_x, traj_y - center_y
    if np.mean(np.sqrt(np.abs(radius_x) ** 2 + np.abs(radius_y) ** 2)) < (
        ellipse_radius[0] - 5
    ):
        return None

    # condition 3 : check radius R
    if abs((max_x - min_x) / 2 - ellipse_radius[0]) > position_threshold:
        return None
    if abs((max_y - min_y) / 2 - ellipse_radius[1]) > position_threshold:
        return None

    return end_step, (
        (np.max(raw_traj_x) + np.min(raw_traj_x)) // 2,
        (np.max(raw_traj_y) + np.min(raw_traj_y)) // 2,
    )


def find_circular_trajectory(map_object, min_freq=2, celltype_filter=True):
    """
    주어진 map object의 trajectory에서 한 step씩 움직이면서 (default 62 step)이 circle로
    판단되는 trajectory의 시작 step 정보를 리스트로 만드로 그 결과를 return

    추가:
    circular point들을 cell position으로 변환하여, 동일  position은 merge 하고 count를 기록
    이후, count가 특정 횟수 (default 2) 이상인 point  +  해당 position의 cell_data가 0인 것만 filtering.

    -- 이전 버젼과의 호환성 및 디버깅 목적으로 start_step_list는 기존 그래도 return --
    min_freq가 2인 경우 detect되는 케이스가 너무 적어서, min_freq가 1인 경우, 2인 경우 모두 리턴
    기존 start_step_list는 제외키로 함.

    """

    trajectory = map_object.trajectory

    circular_center_point_list = []
    circular_start_step_list = []
    start_step = 0

    while start_step < len(trajectory) - 62:
        result = check_circular_trajectory(trajectory, start_step)
        if result is not None:
            circular_start_step_list.append(start_step)  #  result[1]: center_point
            circular_center_point_list.append(result[1])
            start_step = result[0]  # result[0]  : end_step
        else:
            start_step += 1

    # transform the point to cell point
    circular_cellpoint_list = trajectories_to_cells(circular_center_point_list)

    # merge the same point with frequency counter
    cellpoint_counter = Counter(circular_cellpoint_list)

    # filter points which has no less than min_freq
    frequent_circular_cellpoint_minfreq_1_list = [
        cellpoint
        for cellpoint, count in cellpoint_counter.items()
        if count >= 1  # min_freq
    ]
    frequent_circular_cellpoint_minfreq_2_list = [
        cellpoint
        for cellpoint, count in cellpoint_counter.items()
        if count >= 2  # min_freq
    ]

    # if celltype_filter is True, fiter out the points with any cell type
    valid_frequent_circular_cellpoint_minfreq_1_list = [
        (int(x), int(y))
        for x, y in frequent_circular_cellpoint_minfreq_1_list
        if map_object.cell_data[x, y] == 0
    ]

    valid_frequent_circular_cellpoint_minfreq_2_list = [
        (int(x), int(y))
        for x, y in frequent_circular_cellpoint_minfreq_2_list
        if map_object.cell_data[x, y] == 0
    ]

    return (
        valid_frequent_circular_cellpoint_minfreq_1_list,
        valid_frequent_circular_cellpoint_minfreq_2_list,
    )


import math


def measure_cossimilarity_linear_trajectory_ratios(
    map_object, cos_threshold=0.999, linear_traj_min_distance=1000  # min_num_traj=300
):
    """
    return the distance & count portion of trajectories which seems straight (cosine similarity with the next line)
        or longer than linear_traj_min_length

    NOTE: trajectories are measure as milimeters
    """

    if len(map_object.trajectory) < 3:
        return 1.0, 1.0  # 점이 적으면 전부 직선으로 간주

    straight_dist = 0.0
    total_dist = 0.0

    # cell_traj = np.array(trajectories_to_cells(map_object.trajectory))
    cell_traj = np.array(coordinate_pooling(map_object.trajectory, pool_size=100))
    mask = np.concatenate(([True], np.diff(cell_traj, axis=0).sum(axis=1) != 0))
    simple_trajectory = np.array(map_object.trajectory)[mask]
    # dedup_cell_traj = cell_traj[mask]

    if len(simple_trajectory) < 3:
        return 1.0, 1.0  # 점이 적으면 전부 직선으로 간주

    traj_x, traj_y = zip(*simple_trajectory)

    norm_traj_x, norm_traj_y = traj_x / np.array([1]), traj_y / np.array([1])
    diff_x = np.diff(norm_traj_x)
    diff_y = np.diff(norm_traj_y)
    traj_distance = np.sqrt(np.square(diff_x) + np.square(diff_y))

    dot = diff_x[:-1] * diff_x[1:] + diff_y[:-1] * diff_y[1:]

    cos_sim = dot / (traj_distance[:-1] * traj_distance[1:])

    total_dist = np.sum(traj_distance)
    straight_dist = np.sum(
        traj_distance[:-1][
            (cos_sim >= cos_threshold)
            | (traj_distance[:-1] >= linear_traj_min_distance)
        ]
    )

    dist_ratio = float(straight_dist) / float(total_dist) if total_dist > 0 else 0.0
    step_count_ratio = len(
        traj_distance[:-1][
            (cos_sim >= cos_threshold)
            | (traj_distance[:-1] >= linear_traj_min_distance)
        ]
    ) / len(traj_distance)
    return dist_ratio, step_count_ratio


def measure_linear_trajectory_ratios(
    map_object, linear_traj_min_length=100, min_num_traj=100
):  # 100mm => 10cm
    """
    return the distance & count portion of trajectories which are longer than linear_traj_min_length

    NOTE: trajectories are measure as milimeters
    """

    if len(map_object.trajectory) <= min_num_traj:
        return 0.0, 0.0

    wall_pos = map_object.get_cell_position("REAL_WALL_CLOSE")
    cell_traj = trajectories_to_cells(map_object.trajectory)
    wall_pos_set = set(wall_pos)
    overlap_flag_list = [traj in wall_pos_set for traj in cell_traj]

    # put (np.nan, np.nan) into wall-close slots of trajectories
    # later, we segment trajectory by this (np.nan, np.nan) into multiple trajectoris
    # then, calculate linear distances of one more trajectories and then will sum it
    cleaned_traj = [
        elem if not overlap_flag_list[idx] else (np.nan, np.nan)
        for (idx, elem) in enumerate(map_object.trajectory)
    ]

    traj_x, traj_y = zip(*cleaned_traj)
    norm_traj_x, norm_traj_y = traj_x / np.array([1]), traj_y / np.array([1])
    square_diff_x = np.square(np.diff(norm_traj_x))
    square_diff_y = np.square(np.diff(norm_traj_y))
    traj_distance = np.sqrt(square_diff_x + square_diff_y)

    l_dist_sum = int(
        np.nansum(traj_distance[traj_distance > linear_traj_min_length])
    )  # NOTE: nan will be discarded
    l_traj_count = len(
        traj_distance[traj_distance > linear_traj_min_length]
    )  # NOTE: nan will be discarded
    # r_dist_sum = int(
    #     np.nansum(traj_distance[traj_distance <= linear_traj_min_length])
    # )  # NOTE: nan will be discarded
    # r_traj_count = len(
    #     traj_distance[traj_distance <= linear_traj_min_length]
    # )  # NOTE: nan will be discarded
    # print(f" {level} ==>  {l_dist_sum} ({l_dist_sum / np.sum(traj_distance):.1%}) vs. {r_dist_sum}({r_dist_sum / np.sum(traj_distance):.1%}), {l_traj_count} ({l_traj_count / len(traj_distance):.1%}) vs. {r_traj_count} ({r_traj_count / len(traj_distance):.1%})")

    linear_distance_ratio = (
        l_dist_sum / np.nansum(traj_distance) if np.nansum(traj_distance) != 0 else 0
    )
    # discarding nan values, and
    valid_traj_count = len(traj_distance[~np.isnan(traj_distance)])
    linear_steps_ratio = l_traj_count / valid_traj_count if valid_traj_count != 0 else 0
    return linear_distance_ratio, linear_steps_ratio


def coordinate_pooling(positions, pool_size=8):
    """
    transform the coordinates into new one by pooling technique
    """
    if not positions:
        return []
    temp_x, temp_y = zip(*positions)
    temp_x, temp_y = np.round((np.array(temp_x) / pool_size)).astype(np.int32), np.round((
        np.array(temp_y) / pool_size
    )).astype(np.int32)
    # temp_x, temp_y = (np.array(temp_x) / pool_size).astype(np.int32), (
    #     np.array(temp_y) / pool_size
    # ).astype(np.int32)
    return list(zip(temp_x, temp_y))


def get_obstacle_positions(map_object):
    """metaObj.obstacle_list에서 장애물 좌표를 cell 좌표 리스트로 추출한다.
    get_cell_position()으로는 가져올 수 없는 OBSTACLE 타입 전용.
    Returns:
        list[tuple]: [(x, y), ...] cell 좌표 리스트


   obstacle(oid, x, y, score, category)
    """
    if map_object.metaObj is None:
        return []
    return [(obs.x, obs.y) for obs in map_object.metaObj.obstacle_list]


def get_house_cell_count(map_object, pool_size=4):
    """
    calculate the total region size when region info does not exist

    NOTE: the cell is counted after being pooled by 4.
          커버리지 계산에 사용할 목적으로 궤적과의 중복을 판단할 수 있도록 pooing (factor = 4)하여 사용
    """

    cell_position = map_object.get_cell_position("REAL_WALL", scale=1)
    cell_position = cell_position + map_object.get_cell_position("LIDAR_WALL_ADJUST", scale=1)
    if not cell_position:
        return 0, set()

    pooled_cell_position = list(set(coordinate_pooling(cell_position, pool_size)))

    # sort the cell positions by x, then y (if x1 == x2, then sort by y1,y2)
    pooled_cell_position.sort(key=lambda pos: (pos[0], pos[1]))

    region_cell_count = 0
    region_cell_set = set()
    last_x = pooled_cell_position[0][0]
    cur_x, cur_y = pooled_cell_position[0]  # the x-val of first position 
    min_y = max_y = cur_y

    for idx, (x, y) in enumerate(pooled_cell_position):
        if (cur_x != x) or (idx == len(pooled_cell_position)-1):  # 새로운 x 좌표
            region_cell_count += max_y - min_y
            region_cell_set.update([(cur_x, y) for y in range(min_y, max_y)])
            cur_x = x
            min_y = max_y = y
        else:
            cur_x = x
            max_y = y

    return int(region_cell_count), region_cell_set


def old_measure_coverage(map_object):
    """
    return the ratio of trajectoris over all cells,
    and the ratios of trajectoris over each regions.

    NOTE: if there isn't region information, return -1, []
    """
    region_id_list = []
    region_cell_list = []
    region_cover_ratio_list = []

    # get fine-graind trajectoy using interpolation,
    # otherwise some cells over which robot cleaner was moving fast will be lost
    fine_trajectory = resample_trajectory(map_object.trajectory)

    # NOTE: the cell coordinates are pooled by 4 !!!
    visited_cells_set = set(
        coordinate_pooling(trajectories_to_cells(fine_trajectory), 4)
    )

    region_cell_fulldata = map_object.get_cell_fulldata("REGION_ID", enlarge_scale=1)
    if not len(region_cell_fulldata):  # <= if region info exists
        house_cell_count, house_cell_set = get_house_cell_count(map_object, pool_size=4)
        return (
            (len(visited_cells_set.intersection(house_cell_set)) / house_cell_count, [])
            if house_cell_count != 0
            else (-1, [])
        )

    x, y, region_idx = zip(*region_cell_fulldata)
    rshift_counter = 20 if map_object.get_map_bitsize() == 32 else 52
    x, y, region_idx = (
        np.array(x),
        np.array(y),
        np.array([idx >> rshift_counter for idx in region_idx]),
    )

    for idx, region_id in enumerate(sorted(list(set(region_idx)))):
        region_id_list.append(int(region_id))
        region_cell_list.append(
            coordinate_pooling(
                list(
                    zip(
                        x[np.where(region_idx == region_id)],
                        y[np.where(region_idx == region_id)],
                    )
                ),
                4,
            )
        )
        # count overlapped cells both by visited & region
        visited_cells_in_region = visited_cells_set.intersection(
            set(region_cell_list[-1])
        )
        region_cover_ratio_list.append(
            float(len(visited_cells_in_region) / len(set(region_cell_list[-1])))
        )

    return (
        float(
            len(visited_cells_set)
            / len(set(itertools.chain.from_iterable(region_cell_list)))
        ),
        list(zip(region_id_list, region_cover_ratio_list)),
    )


def fill_enclosed_regions_vectorized(boundary_points):
    """
    NumPy와 SciPy를 활용하여 벡터 연산으로 닫힌 공간 내부를 초고속으로 채웁니다.
    """
    if not boundary_points:
        return []

    # 1. 파이썬 리스트를 고속 연산을 위한 NumPy 배열(Vector)로 변환
    pts = np.array(boundary_points)
   
    # 2. 전체 공간의 최소/최대 좌표를 벡터 연산으로 한 번에 계산
    min_x, min_y = np.min(pts, axis=0)
    max_x, max_y = np.max(pts, axis=0)
   
    # 행렬(Grid)의 너비와 높이 계산
    width = max_x - min_x + 1
    height = max_y - min_y + 1
   
    # 3. 전체 공간 크기만큼의 2D 행렬(Boolean 배열)을 생성 (초기값: False)
    # 메모리 효율을 위해 bool 타입 사용, 행렬은 (y, x) 형태임에 주의
    grid = np.zeros((height, width), dtype=bool)
   
    # 4. 좌표를 0부터 시작하도록 평행 이동 (0-based indexing)
    shifted_x = pts[:, 0] - min_x
    shifted_y = pts[:, 1] - min_y
   
    # 5. [핵심] 벡터화된 인덱싱으로 한 번에 외곽선을 행렬에 그리기 (for문 없음!)
    grid[shifted_y, shifted_x] = True
   
    # 6. [핵심] SciPy의 C 최적화 알고리즘으로 구멍(내부) 채우기
    # 외곽선(True)으로 둘러싸인 내부의 False를 모두 True로 바꿈
    filled_grid = ndimage.binary_fill_holes(grid)
   
    # 7. 내부가 채워진 행렬에서 값이 True인 곳의 y, x 인덱스 추출
    y_idx, x_idx = np.where(filled_grid)
   
    # 8. 평행 이동했던 좌표를 원래 좌표계로 복구
    final_x = x_idx + min_x
    final_y = y_idx + min_y
   
    # 최종 결과를 (x, y) 튜플 리스트로 변환하여 반환
    # (만약 이후 작업도 NumPy로 하신다면 zip 과정 없이 final_x, final_y 배열을 그대로 쓰시는 게 더 빠릅니다)
    return list(zip(final_x.tolist(), final_y.tolist()))


def cal_end_region_id(map_object):
    """
    return the region ID where the cleaning ends (final position of trajectory)
    """
    
    # find the last cell x,y cooridinates
    last_cell_x, last_cell_y = None, None
    if len(map_object.trajectory):
        last_cell_x, last_cell_y = int(map_object.trajectory[-1].i / 40),int(map_object.trajectory[-1].j / 40)
    elif map_object.metaObj is not None and map_object.metaObj.stationCoordinate is not None and map_object.metaObj.stationCoordinate[0].lstrip('-').isdigit() and map_object.metaObj.stationCoordinate[1].lstrip('-').isdigit():
        last_cell_x = int(map_object.metaObj.stationCoordinate[0])
        last_cell_y = int(map_object.metaObj.stationCoordinate[1])
    else:
        return -1

    
    region_cell_fulldata = map_object.get_cell_fulldata("REGION_ID", enlarge_scale=1)
    if not len(region_cell_fulldata): # region 데이터가 없으면
        return -1
    x, y, region_idx = zip(*region_cell_fulldata)
    rshift_counter = 20 if map_object.get_map_bitsize() == 32 else 52
    x, y, region_idx = (
        np.array(x),
        np.array(y),
        np.array(region_idx)
        >> rshift_counter,  # np.array([idx >> rshift_counter for idx in region_idx]),
    )
    
    # Find the x,y coordinates in the region data that are closest to last_cell_x, last_cell_y
    distances = np.sqrt((x - last_cell_x)**2 + (y - last_cell_y)**2)
    closest_idx = np.argmin(distances)
    
    # Return the corresponding region_idx value
    return int(region_idx[closest_idx]) if distances[closest_idx]  <= 2 else -1



def build_wall_data(map_object, pool_size):
    """
    [Step 2] 벽 셀 데이터를 종류별로 수집하고, 전체 통합 벽 셀 집합을 생성한다.

    공간 분석(flood fill, 경계 탐색 등)에는 풀링된 좌표(by_type)를 사용하고,
    벽 종류 식별에는 native cell 좌표(by_type_native)를 사용한다.
    """
    walls_by_type = {}
    walls_by_type_native = {}
    all_raw_positions = []

    for wall_type in WALL_TYPE_NAMES:
        raw_positions = map_object.get_cell_position(wall_type)
        pooled = set(coordinate_pooling(raw_positions, pool_size))
        walls_by_type[wall_type] = pooled
        walls_by_type_native[wall_type] = set(raw_positions)
        all_raw_positions.extend(raw_positions)

    vb_raw = map_object.get_cell_position("VIRTUAL_BOUNDARY")
    vb_pooled = coordinate_pooling(vb_raw, pool_size)
    vb_filled = set(fill_enclosed_regions_vectorized(vb_pooled))
    walls_by_type["VIRTUAL_BOUNDARY"] = vb_filled
    walls_by_type_native["VIRTUAL_BOUNDARY"] = set(vb_raw)

    # OBSTACLE: metaObj.obstacle_list에서 좌표 추출 (get_cell_position 불가)
    obs_raw = get_obstacle_positions(map_object)
    obs_pooled = set(coordinate_pooling(obs_raw, pool_size))
    walls_by_type["OBSTACLE"] = obs_pooled
    walls_by_type_native["OBSTACLE"] = set(obs_raw)
    all_raw_positions.extend(obs_raw)

    all_walls = set(coordinate_pooling(all_raw_positions, pool_size)).union(vb_filled)

    return {
        "by_type": walls_by_type,
        "by_type_native": walls_by_type_native,
        "all_walls": all_walls,
    }


# Function to find connected components using 8-connectivity (scipy)
def find_connected_components(cells):
    if not cells:
        return []
    
    # Create a binary grid
    cells_set = set(cells)
    if not cells_set:
        return []
    
    # Get bounding box
    xs, ys = zip(*cells)
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    
    # Create binary array
    grid = np.zeros((max_y - min_y + 1, max_x - min_x + 1), dtype=bool)
    for x, y in cells:
        grid[y - min_y, x - min_x] = True
    
    # Define 8-connectivity structure
    structure = np.ones((3, 3), dtype=bool)
    
    # Label connected components
    labeled_grid, num_components = ndimage.label(grid, structure=structure)
    
    # Extract components
    components = []
    for i in range(1, num_components + 1):
        component_coords = np.where(labeled_grid == i)
        component = [(x + min_x, y + min_y) for y, x in zip(component_coords[0], component_coords[1])]
        components.append(component)
    
    return components


def get_split_room_ids(map_object, pool_size=4):
    region_id_list = []
    region_cell_list = []


    region_cell_fulldata = map_object.get_cell_fulldata("REGION_ID", enlarge_scale=1)

    if not len(region_cell_fulldata):
        return []
    
    x, y, region_idx = zip(*region_cell_fulldata)
    rshift_counter = 20 if map_object.get_map_bitsize() == 32 else 52
    x, y, region_idx = (
        np.array(x),
        np.array(y),
        np.array(region_idx)
        >> rshift_counter,  # np.array([idx >> rshift_counter for idx in region_idx]),
    )

    for idx, region_id in enumerate(sorted(list(set(region_idx)))):
        region_id_list.append(int(region_id))
        
        region_cell_list.append(
            set(
                coordinate_pooling(
                    list(
                        zip(
                            x[np.where(region_idx == region_id)],
                            y[np.where(region_idx == region_id)],
                        )
                    ),
                    pool_size,
                )
            )
        )

    # virtual_boundary_cells = coordinate_pooling(
    #     map_object.get_cell_position("VIRTUAL_BOUNDARY"), pool_size
    # )
    # filled_virtual_boundary_cells_set = fill_enclosed_regions_vectorized(virtual_boundary_cells)

    # wall_cells_set = set(
    #     coordinate_pooling(
    #         map_object.get_cell_position("REAL_WALL")
    #         + map_object.get_cell_position("LIDAR_WALL_ADJUST")
    #         + map_object.get_cell_position("BUMP")
    #         + map_object.get_cell_position("CLIFF")
    #         + map_object.get_cell_position("STATION_CLOSE")
    #         + map_object.get_cell_position("3D")
    #         + map_object.get_cell_position("AUTO_OBS_CNT")
    #         + get_obstacle_positions(map_object),
    #         pool_size,
    #     )
    # ).union(filled_virtual_boundary_cells_set)

    wall_cells_set = build_wall_data(map_object, pool_size=4)['all_walls']

    if not len(wall_cells_set):
        return []



    
    # Check which regions are split by walls
    split_region_ids = []
    
    for i, region_cells in enumerate(region_cell_list):
        # Get cells that are not walls
        non_wall_cells = [cell for cell in region_cells if cell not in wall_cells_set]
        
        # Find connected components in the non-wall cells
        components = find_connected_components(non_wall_cells)

        # filter out components which are too small (< 4)
        components = [component for component in components if len(component) >= 4]
        
        # If there are 2 or more components, the region is split
        if len(components) >= 2:
            # print(region_id_list[i],"   ", len(components))
            # print([len(item) for item in components])
            split_region_ids.append(region_id_list[i])
    
    return split_region_ids


def _non_wall_subregions_for_region(region_cells, wall_cells_set, min_component_size=4):
    """
    벽이 아닌 셀을 8-연결로 묶어 구획 리스트를 만든다.
    get_split_room_ids와 동일하게 len >= min_component_size 인 구획은 따로 두고,
    그보다 작은 조각들은 하나의 remainder 구획으로 합친다.
    각 구획은 (x, y) 셀의 set이다.
    """
    non_wall = [c for c in region_cells if c not in wall_cells_set]
    if not non_wall:
        return []
    if len(non_wall) < min_component_size:
        return [set(non_wall)]

    components = find_connected_components(non_wall)
    large = []
    remainder = []
    for comp in components:
        if len(comp) >= min_component_size:
            large.append(set(comp))
        else:
            remainder.extend(comp)
    if remainder:
        large.append(set(remainder))

    def comp_sort_key(comp):
        xs, ys = zip(*comp)
        return (min(xs), min(ys))

    large.sort(key=comp_sort_key)
    return large


def _region_compensated_counts(visited_in_region, visited_subregions, region_cells, len_region_non_wall):
    "Compensated (visited, denom, ratio) for one region (behavior-preserving extraction)."
    if visited_subregions:  # sub region에 visit한 내용 있으면 <== 대부분 여기로 옴
        num_v = sum(len(visited_in_region.intersection(s)) for s in visited_subregions)
        num_d = sum(len(s) for s in visited_subregions)
        comp_ratio = float(num_v / num_d) if num_d else 0.0
        return comp_ratio, num_v, num_d
    # visite한 곳이 subregion 나누느라 사라졌다는 가정.
    if len_region_non_wall >= 2:  # 궤적은 없는데, 벽이 아닌 면적이 2 이상인 경우
        comp_ratio = 0.0
    elif len(region_cells) > 0 and len(visited_in_region) > 0:  # 애매한 짜투리인데 근처까지 궤적 있으면 청소한걸로
        comp_ratio = 1.0
    elif len(region_cells) == 0:  # region이 pooling후 사라질정도로 작으면 그냥 청소한 걸로
        comp_ratio = 1.0
    else:
        comp_ratio = 0.0
    # let's reverse-calculate the below two values using 'coverage'
    return comp_ratio, int(len_region_non_wall * comp_ratio), len_region_non_wall


def _select_target_region_ids(map_object, num_regions):
    "Target region ids from meta selectedAreaCount/success/fail areas (behavior-preserving extraction)."
    meta = map_object.metaObj
    if (meta.selectedAreaCount is not None) and ("/" in meta.selectedAreaCount):
        num_target_region, num_total_region = list(
            map(int, meta.selectedAreaCount.split("/"))
        )
    else:
        num_target_region = num_total_region = num_regions

    if num_target_region == num_total_region:
        return [region_id for (region_id, region_name, manual) in meta.area_list]

    if meta.cleanMethod != "CleaningMethod_Mop":
        target_region_name_list = (
            meta.successArea.copy() if meta.successArea is not None else []
        )
        target_region_name_list += (
            meta.failArea.copy() if meta.failArea is not None else []
        )
    else:
        target_region_name_list = (
            meta.successMopArea.copy() if meta.successMopArea is not None else []
        )
        target_region_name_list += (
            meta.failMopArea.copy() if meta.failMopArea is not None else []
        )

    return [
        region_id
        for (region_id, region_name, manual) in meta.area_list
        if region_name in target_region_name_list
    ]


def measure_compensated_coverage(map_object, pool_size=4, ignore_moving=False):
    """
    measure_coverage와 동일한 입력을 받는다.

    방(region)이 벽·장애물로 여러 구획으로 나뉜 경우, 괘적이 한 번도 지나가지 않은
    구획은 coverage 분모에서 제외하고, 괘적이 지나간 구획들 안에서만
    방문 셀 / 해당 구획 셀 비율로 방 단위 coverage를 계산한다.

    반환:
      - total_coverage: 목표 방들에 대해, 위 보정 분모·분자로 계산한 전체 비율 (0~1)
      - region_coverage_list: (region_id, 보정된 방 coverage 비율) 리스트
      - subregion_coverage_list: 각 구획별
          ( "regionId_subIndex", 방 전체 비벽 셀 대비 해당 구획 면적 비율, 그 구획 안 coverage 비율 )
        면적 비율·coverage 비율은 모두 0~1 (measure_coverage와 동일한 스케일).

    REGION_ID가 없으면 measure_coverage와 같이 (-1, []) 또는 (비율, []) 형태에 가깝게,
    세 번째 값은 빈 리스트를 반환한다.
    """
    region_id_list = []
    region_cell_list = []
    region_compensated_ratio_list = []
    compensated_visited_counts = []
    compensated_denoms = []
    subregion_coverage_list = []

    if ignore_moving:
        fine_trajectory = resample_clean_trajectory(map_object.trajectory, map_object.trajectory_type_list)
    else:
        fine_trajectory = resample_trajectory(map_object.trajectory)

    visited_cells_set = set(
        coordinate_pooling(trajectories_to_cells(fine_trajectory), pool_size)
    )

    region_cell_fulldata = map_object.get_cell_fulldata("REGION_ID", enlarge_scale=1)
    if not len(region_cell_fulldata):
        house_cell_count, house_cell_set = get_house_cell_count(
            map_object, pool_size=pool_size
        )
        if house_cell_count == 0:
            return (-1, [], [])
        return (
            len(visited_cells_set.intersection(house_cell_set)) / house_cell_count,
            [],
            [],
        )

    x, y, region_idx = zip(*region_cell_fulldata)
    rshift_counter = 20 if map_object.get_map_bitsize() == 32 else 52
    x, y, region_idx = (
        np.array(x),
        np.array(y),
        np.array(region_idx) >> rshift_counter,
    )

    # virtual_boundary_cells = coordinate_pooling(
    #     map_object.get_cell_position("VIRTUAL_BOUNDARY"), pool_size
    # )
    # filled_virtual_boundary_cells_set = fill_enclosed_regions_vectorized(
    #     virtual_boundary_cells
    # )

    # wall_cells_set = set(
    #     coordinate_pooling(
    #         map_object.get_cell_position("REAL_WALL")
    #         + map_object.get_cell_position("LIDAR_WALL_ADJUST")
    #         + map_object.get_cell_position("BUMP")
    #         + map_object.get_cell_position("CLIFF")
    #         + map_object.get_cell_position("STATION_CLOSE")
    #         + map_object.get_cell_position("3D")
    #         + map_object.get_cell_position("AUTO_OBS_CNT")
    #         + get_obstacle_positions(map_object),
    #         pool_size,
    #     )
    # ).union(filled_virtual_boundary_cells_set)
    wall_cells_set = build_wall_data(map_object, pool_size=4)['all_walls']

    for region_id in sorted(set(region_idx)):
        region_id = int(region_id)
        region_id_list.append(region_id)

        region_cells = set(
            coordinate_pooling(
                list(
                    zip(
                        x[np.where(region_idx == region_id)],
                        y[np.where(region_idx == region_id)],
                    )
                ),
                pool_size,
            )
        )
        region_cell_list.append(region_cells)

        region_non_wall = region_cells.difference(wall_cells_set)
        len_region_non_wall = len(region_non_wall)

        subregions = _non_wall_subregions_for_region(
            region_cells, wall_cells_set, min_component_size=2
        )

        visited_in_region = visited_cells_set.intersection(region_cells)

        visited_subregions = [s for s in subregions if visited_in_region.intersection(s)]

        comp_ratio, num_v, num_d = _region_compensated_counts(
            visited_in_region, visited_subregions, region_cells, len_region_non_wall
        )
        compensated_visited_counts.append(num_v)
        compensated_denoms.append(num_d)

        region_compensated_ratio_list.append(np.round(comp_ratio,2).item())

        for sub_i, sub in enumerate(subregions, start=1):
            area_frac = (
                float(len(sub) / len_region_non_wall) if len_region_non_wall else 0.0
            )
            if len(sub):
                sub_cov = float(len(visited_in_region.intersection(sub)) / len(sub))
            else:
                sub_cov = 0.0
            subregion_coverage_list.append(
                (f"{region_id}_{sub_i}", np.round(area_frac,2).item(), np.round(sub_cov,2).item())
            )

    target_region_id_list = _select_target_region_ids(map_object, len(region_cell_list))

    num_visited_target_region_cells = 0
    num_target_region_cells = 0
    for idx, region_id in enumerate(region_id_list):
        if region_id in target_region_id_list:
            num_visited_target_region_cells += compensated_visited_counts[idx]
            num_target_region_cells += compensated_denoms[idx]

    total_coverage = (
        float(num_visited_target_region_cells / num_target_region_cells)
        if num_target_region_cells != 0
        else 0.0
    )

    return (
        min(np.round(total_coverage,2).item(), 1.0),
        list(zip(region_id_list, region_compensated_ratio_list)),
        subregion_coverage_list,
    )


def _region_cover_ratio(region_cells, visited_in_region, wall_cells_set):
    "Per-region cover ratio (behavior-preserving extraction)."
    region_non_wall = region_cells.difference(wall_cells_set)
    if len(region_non_wall) >= 4:  # there are some region except wall regions
        return float(len(visited_in_region.difference(wall_cells_set)) / len(region_non_wall))
    if len(region_cells) > 0 and len(visited_in_region) > 0:  # fully wall-overlapped but visited
        return 1.0
    if len(region_cells) == 0:  # region area is zero (too small)
        return 1.0
    return 0.0


def measure_coverage(map_object, pool_size=4, ignore_moving=False):
    """
    return the ratio of trajectoris over all cells,
    and the ratios of trajectoris over each regions.

    NOTE: if there isn't region information, return -1, []
    """
    region_id_list = []
    region_cell_list = []
    region_visited_cell_list = []
    region_cover_ratio_list = []

    # get fine-graind trajectoy using interpolation,
    # otherwise some cells over which robot cleaner moved very fast will be lost
    if ignore_moving:
        fine_trajectory = resample_clean_trajectory(map_object.trajectory, map_object.trajectory_type_list)
    else:
        fine_trajectory = resample_trajectory(map_object.trajectory)

    # NOTE: the cell coordinates are pooled by 4 !!!
    visited_cells_set = set(
        coordinate_pooling(trajectories_to_cells(fine_trajectory), pool_size)
    )

    region_cell_fulldata = map_object.get_cell_fulldata("REGION_ID", enlarge_scale=1)
    if not len(region_cell_fulldata):  # <= if region info does not exists
        house_cell_count, house_cell_set = get_house_cell_count(map_object, pool_size=pool_size)
        return (
            (len(visited_cells_set.intersection(house_cell_set)) / house_cell_count, [])
            if house_cell_count != 0
            else (-1, [])
        )

    x, y, region_idx = zip(*region_cell_fulldata)
    rshift_counter = 20 if map_object.get_map_bitsize() == 32 else 52
    x, y, region_idx = (
        np.array(x),
        np.array(y),
        np.array(region_idx)
        >> rshift_counter,  # np.array([idx >> rshift_counter for idx in region_idx]),
    )

    # virtual_boundary_cells = coordinate_pooling(
    #     map_object.get_cell_position("VIRTUAL_BOUNDARY"), pool_size
    # )
    # filled_virtual_boundary_cells_set = fill_enclosed_regions_vectorized(virtual_boundary_cells)

    # wall_cells_set = set(
    #     coordinate_pooling(
    #         map_object.get_cell_position("REAL_WALL")
    #         + map_object.get_cell_position("LIDAR_WALL_ADJUST")
    #         + map_object.get_cell_position("BUMP")
    #         + map_object.get_cell_position("CLIFF")
    #         + map_object.get_cell_position("STATION_CLOSE")
    #         + map_object.get_cell_position("3D")
    #         + map_object.get_cell_position("AUTO_OBS_CNT")
    #         + get_obstacle_positions(map_object),
    #         pool_size,
    #     )
    # ).union(filled_virtual_boundary_cells_set)
    wall_cells_set = build_wall_data(map_object, pool_size=4)['all_walls']

    for idx, region_id in enumerate(sorted(list(set(region_idx)))):
        region_id_list.append(int(region_id))
        
        region_cell_list.append(
            set(
                coordinate_pooling(
                    list(
                        zip(
                            x[np.where(region_idx == region_id)],
                            y[np.where(region_idx == region_id)],
                        )
                    ),
                    pool_size,
                )
            )
        )

        # count overlapped cells both by visited & region
        visited_cells_in_region = visited_cells_set.intersection(
            set(region_cell_list[-1])
        )

        region_visited_cell_list.append(visited_cells_in_region)

        region_cover_ratio_list.append(
            _region_cover_ratio(
                region_cell_list[-1], region_visited_cell_list[-1], wall_cells_set
            )
        )

    target_region_id_list = _select_target_region_ids(map_object, len(region_cell_list))

    num_visited_target_region_cells = num_target_region_cells = 0
    for idx, region_id in enumerate(region_id_list):
        if region_id in target_region_id_list:
            num_visited_target_region_cells += len(region_cell_list[idx])*region_cover_ratio_list[idx]
            #num_visited_target_region_cells += len(region_visited_cell_list[idx])
            num_target_region_cells += len(region_cell_list[idx])

    total_coverage = (
        float(num_visited_target_region_cells / num_target_region_cells)
        if num_target_region_cells != 0
        else 0
    )

    return (
        min(total_coverage, 1.0),
        list(zip(region_id_list, region_cover_ratio_list)),
    )

    # return (
    #     len(visited_cells_set)
    #     / len(set(itertools.chain.from_iterable(region_cell_list))),
    #     list(zip(region_id_list, region_cover_ratio_list)),
    #     list(visited_cells_in_region),
    #     region_cell_list
    # )


# transform the trajectory positions into cell positions.
trajectories_to_cells = partial(coordinate_pooling, pool_size=40)


def resample_trajectory(trajectory, distance_interval=40, method="linear"):
    """
    split the trajectories by the same distance intervals.
    Then make interpolated new trajectories for the new intervals.

    NOTE: since robot cleaner only go fast when moving rectilinearly (직선),
          so linear interpolation is figured to be fitted here.
          When robot cleaner moved curvelinearly, it can step only a little
          so that we do not need any interpolation.

    """

    # trajectory: [(x1, y1), (x2, y2), ...] 형태의 리스트
    # distance_interval: 일정한 거리 간격

    if not trajectory:  # if trajectory is empty (ex, [])
        return trajectory  # return empty list


    #deduped_trajectory = [key for key, group in groupby(trajectory)]

    # 궤적의 x, y 좌표를 분리
    x, y = zip(*trajectory)
    x, y = np.array(x), np.array(y)

    # 점들 간의 거리 계산
    dx = np.diff(x)
    dy = np.diff(y)
    distances = np.sqrt(dx**2 + dy**2)

    # 누적 거리 계산
    cumulative_distance = np.insert(np.cumsum(distances), 0, 0)

    # 총 거리
    total_distance = cumulative_distance[-1]

    # 새로운 점의 위치를 결정하기 위한 파라미터 생성
    new_t = np.linspace(0, total_distance, int(total_distance / distance_interval) + 1)

    if method == "spline":  # 스플라인 보간 수행
        tck, u = splprep([x, y], u=cumulative_distance, s=0)
        new_x, new_y = splev(new_t, tck)
    elif method == "linear":  # 선형 보간 수행

        x_interp = interp1d(
            cumulative_distance, x, kind="linear", fill_value="extrapolate"
        )
        y_interp = interp1d(
            cumulative_distance, y, kind="linear", fill_value="extrapolate"
        )

        # 새로운 점들 생성
        new_x = x_interp(new_t)
        new_y = y_interp(new_t)
    else:
        raise ValueError(f"{method} should be one of ['spline','linear']")

    # 새로운 궤적 반환
    return list(zip(new_x[:], new_y[:]))


def resample_clean_trajectory(
    trajectory, trajectory_type_list, distance_interval=40, method="linear"
):
    """
    ``resample_trajectory``와 동일하게 궤적을 일정 거리 간격으로 재샘플링하되,
    ``trajectory_type_list``에서 이동 목적 구간에 해당하는 타입은 제외한다.

    ``moving_type_list = [ 4, 5, 6, 7]``에 속하는 인덱스의 점은 재샘플링 입력에서
    빠지며, 그 앞 청소 구간과 뒤 청소 구간 사이의 직선(또는 임의 경로) 보간은 하지 않는다.
    즉 타입 예시 ``1 1 1 4 1 1 1``에서 ``4``는 빠지고, 앞 ``1``들과 뒤 ``1``들은
    각각 별도 구간으로만 ``resample_trajectory``가 적용된다.

    moving type 0번은 unknown이나 발생 이유 모름. 이기용님 협의하여 cleaning에 포함키로 함.
    """
    moving_type_list = [4, 5, 6, 7]

    if not trajectory:
        return trajectory

    if len(trajectory) != len(trajectory_type_list):
        raise ValueError(
            "trajectory and trajectory_type_list must have the same length "
            f"({len(trajectory)} != {len(trajectory_type_list)})"
        )

    n = len(trajectory)
    out = []
    i = 0
    while i < n:
        while i < n and trajectory_type_list[i] in moving_type_list:
            i += 1
        if i >= n:
            break
        j = i
        while j < n and trajectory_type_list[j] not in moving_type_list:
            j += 1
        out.extend(
            resample_trajectory(
                trajectory[i:j], distance_interval=distance_interval, method=method
            )
        )
        i = j

    return out


def measure_psd_traj_overlap_ratio(map_object, pool_size=4):
    """
    return the trajectory & PSD overlap ratio when MAP is pooled by the pool_size
    """

    psd_cells = map_object.get_cell_position("PSD")
    if not len(psd_cells):
        return 0, 0
    simple_psd_cells = coordinate_pooling(psd_cells, pool_size=pool_size)

    lidar_wall_cells = map_object.get_cell_position("LIDAR_WALL")
    simple_lidar_wall_cells = coordinate_pooling(lidar_wall_cells, pool_size=pool_size)

    traj_cell = trajectories_to_cells(resample_trajectory(map_object.trajectory))
    if not len(traj_cell):
        return 0, 0

    # get the all trajectory cells
    simple_traj_cell = coordinate_pooling(traj_cell, pool_size=pool_size)
    # get the psd cell data which are not close to lidar wall cells
    valid_simple_psd_cell_set = set(simple_psd_cells).difference(
        set(simple_lidar_wall_cells)
    )

    return len(set(simple_traj_cell).intersection(valid_simple_psd_cell_set)) / len(
        set(simple_traj_cell)
    ), len(set(simple_traj_cell).intersection(set(simple_psd_cells))) / len(
        set(simple_traj_cell)
    )


def select_mostcommon_traj(trajectories, n=50):
    """
    return most duplicated Top N (if n >= 1) or Top ratio (if n < 1) trajectory
    """
    if not trajectories:  # if trajectory is empty (ex, [])
        return []

    if n < 1:  # if n means ratio
        n = int(len(trajectories) * n)
    elif n > len(trajectories):
        raise ValueError(
            f" request n ({n}) is larger than input data ({len(trajectories)})"
        )

    mostcommon_n = list(zip(*Counter(trajectories).most_common(n)))[0]
    return [point for point in trajectories if point in mostcommon_n]


def select_duplicated_traj(trajectories, dup_count=10):
    """
    return more than dup_count duplicated trajectoy
    """

    # NOTE: if trajectories is empty(ex, []), it will return [] too.
    return [
        (key, val) for key, val in Counter(trajectories).items() if val >= dup_count
    ]


def get_duplicated_trajectories(map_object, dup_count=10):
    """
    return cells which are cleanded/visited more than dup_count times,
    also return total distinct # of cells under trajectory
    """
    if not map_object.trajectory:
        return [], 0.0
    traj_in_cells = trajectories_to_cells(
        resample_trajectory(
            map_object.trajectory, distance_interval=40, method="linear"
        )
    )
    traj_in_cells = [(int(x), int(y)) for (x, y) in traj_in_cells]
    if not traj_in_cells:
        return [], 0.0

    num_cells_on_traj = len(set(traj_in_cells))
    duped_traj = select_duplicated_traj(traj_in_cells, dup_count=dup_count)

    return duped_traj, num_cells_on_traj


def is_using_mastermap(map_object):
    return False if map_object.metaObj.mapId == 0 else True


def region_ratio_of_map(map_object):
    """
    count the area size of the smallest rectangle which can cover the "REGION cells".
    count the area size of the smallest rectangle which can cover all the meaningfull cells.

    return the ratio of first area compared to the second area

    NOTE: 청소 중에 맵 싱크가 틀어지면 Lidar Cell들이 한 copy shift되어 추가됨. Region은 그대로

          region ratio가 60% 미만이면 sync틀어짐 판단하려 하는데
          '1dd0b117-002d-d646-3e53-802499a9ed6d' 가 참 애매한 케이스임

          '377eadd5-6bc4-b9b8-e711-9b013159c956'를 보면 50% 미만 판단이 좋겠다.

    """
    region_cell_position = map_object.get_cell_position("REGION_ID", scale=40)
    if not len(region_cell_position):  # if region info does not exist
        return 0.0  # no region so return 0

    x, y = zip(*region_cell_position)

    boundary_cell_position = map_object.get_cell_position("VIRTUAL_BOUNDARY", scale=40)
    if boundary_cell_position:
        boundary_x, boundary_y = zip(*boundary_cell_position)
    else:
        boundary_x, boundary_y = [0], [
            0
        ]  # dummy value which must be overlapped by region_cell

    region_area_size = (max(max(x), max(boundary_x)) - min(min(x), min(boundary_x))) * (
        max(max(y), max(boundary_y)) - min(min(y), min(boundary_y))
    )

    used_cell_position = map_object.get_cell_position("ALL", scale=40)
    used_x, used_y = zip(*used_cell_position)
    used_area_size = (max(used_x) - min(used_x)) * (max(used_y) - min(used_y))

    return region_area_size / used_area_size


def region_ratio_outof_lidarmap(map_object):
    """
    지도의 sync가 틀어진 맵들이 존재함.
    ex) '6e0fdba4-74d4-2eb5-f4e4-73ff71f65f39'  '25년 2/14일 맵

    region area중에 lidar rectangle 밖의 비율을 계산하자.

    """
    region_cell_position = map_object.get_cell_position("REGION_ID", scale=40)
    if not len(region_cell_position):  # if region info does not exist
        return 0.0  # no region so return 0

    x, y = zip(*region_cell_position)
    x_arr, y_arr = np.array(x), np.array(y)

    lidar_cell_position = map_object.get_cell_position("LIDAR_WALL", scale=40)
    lidar_x, lidar_y = zip(*lidar_cell_position)
    lidar_x_min, lidar_x_max = min(lidar_x), max(lidar_x)
    lidar_y_min, lidar_y_max = min(lidar_y), max(lidar_y)

    # flag for region x-valude is inside lidar
    x_flag = np.where((x_arr > lidar_x_min) & (x_arr < lidar_x_max), 1, 0)
    # flag for region x-valude is inside lidar
    y_flag = np.where((y_arr > lidar_y_min) & (y_arr < lidar_y_max), 1, 0)

    return np.sum((x_flag + y_flag) != 2) / len(region_cell_position)


def cal_trajectory_deviation(map_object, start=None, end=None):
    """
    Calculate and Return the deviation of the movements( = trajectory)

    If the movement is too small, then we can guess that the robot is stuck as soon as it start

    Hueristic: "total_deviation < 1000"
    """

    if not map_object.trajectory:  # if trajectory is empty (ex, [])
        return 0.0

    x, y = zip(*map_object.trajectory)

    return float(
        np.sqrt(
            (max(x[start:end]) - min(x[start:end])) ** 2
            + (max(y[start:end]) - min(y[start:end])) ** 2
        )
    )


def cal_last_trajectory_deviation(map_object, start=-40, end=None):
    """
    Calculate the deviation of last (default 40) movements.

    If the trajectory is long and the last deviation is quite small and total deviation is not small,
      then we can guess that the robot is stuck while working well.

    Heuristic: "(num_traj > 1000) & (total_deviation > 5000) & (last40_deviation < 100)"
    """
    return cal_trajectory_deviation(map_object, start=start, end=None)


def detect_flinch(
    map_object: object, window_size: int = 40, max_deviation: int = 100
) -> list:
    """
    Detects "flinching" behavior in the robot's trajectory.
    A flinch is defined as a period where the robot's movement is confined to a very small area
    for a short duration, indicating hesitation, navigation difficulty, or minor obstacle encounters.

    Args:
        trajectories (list): A list of (x, y) coordinate tuples representing the robot's path.
        window_size (int): The number of consecutive steps (in the pooled trajectory) to analyze
                          for a flinch. This defines the duration of the detection window.
        max_deviation (int): The maximum allowed spatial deviation (in pooled coordinate units)
                             within the window. If both x and y deviations are within this limit,
                             a flinch is detected.

    Returns:
        list: A list of dictionaries, where each dictionary represents a detected flinch event.
              Each dictionary contains:
              - 'start_index' (int): Start index of the flinch window in the *pooled* trajectory.
              - 'end_index' (int): End index (exclusive) of the flinch window.
              - 'duration_steps' (int): The window_size.
              - 'x_deviation' (float): The calculated x-axis deviation for the window.
              - 'y_deviation' (float): The calculated y-axis deviation for the window.
              - 'center_x' (float): The mean x-coordinate of the flinch window (pooled).
              - 'center_y' (float): The mean y-coordinate of the flinch window (pooled).
              Returns an empty list if no flinches are found or if the input is too short.

    Original Heuristics (for reference):
    - With default window_size=40 and max_deviation=100:
      - If flinch steps are >= 0.5% of total steps, it's considered a significant issue.
      - If flinch steps are <= 0.1% of total steps, it's considered less of an issue.
    - Abnormal sample map: '565ea785-3877-6567-b4fd-73a32ebb3ef4'
    - Normal sample map: '5874bf14-17b0-f3e8-acda-f87360b8704f'
    """
    trajectories = map_object.trajectory
    if not trajectories or len(trajectories) < window_size:
        return [], []

    traj_x, traj_y = zip(*trajectories)
    traj_x, traj_y = np.array(traj_x), np.array(traj_y)

    detected_flinches = []

    # Iterate through the trajectory with a sliding window.
    # The loop continues as long as a full window can fit within the trajectory bounds.
    start = 0
    while start < len(traj_x) - window_size + 1:
        window_x = traj_x[start : start + window_size]
        window_y = traj_y[start : start + window_size]

        x_deviation = np.max(window_x) - np.min(window_x)
        y_deviation = np.max(window_y) - np.min(window_y)

        # A flinch is detected if the robot's movement in both X and Y axes
        # is confined within the max_deviation for the entire window.
        if np.sqrt(x_deviation**2 + y_deviation**2) <= max_deviation:
            flinch_info = {
                "start_index": start,
                "end_index": start + window_size,
                "duration_steps": window_size,
                "deviation": float(np.sqrt(x_deviation**2 + y_deviation**2)),
            }
            detected_flinches.append(flinch_info)
            start += window_size
        else:
            start += 1
    flinch_point = [
        (traj_x[idx], traj_y[idx])
        for idx in [flinch_info["start_index"] for flinch_info in detected_flinches]
    ]
    flinch_cell = [(int(x), int(y)) for (x, y) in trajectories_to_cells(flinch_point)]

    return detected_flinches, flinch_cell


def detect_stop_near_dangerous(map_object):
    """
    determine whether trajectory stop near dangerous point or not
    """

    dangerous_cells = map_object.get_cell_position("DANGEROUS_CLOSE")
    if not len(dangerous_cells):
        return False

    traj_cell = trajectories_to_cells(map_object.trajectory)
    if not len(traj_cell):
        return False

    for stop_cell in reversed(traj_cell):
        if not np.isnan(stop_cell).any():
            break

    return stop_cell in dangerous_cells


def measure_slip_cells_ratio(map_object):
    """
    measure how many the 'SLIP' happend.

    return the ratio of slip-cells vs all-trajectory (cell-type), and num of slip cells
    """

    slip_cells = map_object.get_cell_position("SLIP")
    if not len(slip_cells):
        return 0.0, 0.0

    traj_cells = trajectories_to_cells(map_object.trajectory)
    if not len(traj_cells):
        return -1, len(slip_cells)

    # sometimes, the ratio is larger than 1.0 when # of trajectory is very short (ex, 2).
    # To avoid non-sense, let's limit the max value to be 1.0
    return min(1.0, len(slip_cells) / len(set(traj_cells))), len(slip_cells)
