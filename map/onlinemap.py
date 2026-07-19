from collections import namedtuple
import numpy as np
import struct
import os
import re
import datetime
import json
import matplotlib.pyplot as plt
from datetime import timezone

# import ipywidgets as widgets

# moved into  display_online_map method for AWS Lambda support
# from ipywidgets import Layout
# from IPython.display import display
# import matplotlib.patches as patches

# moved into save_online_map method for AWS Lambda support
# from joblib import Parallel, delayed

ONLINE_CELL_BITS = {
    "LIDAR_WALL": 0x00000001,  # bit 0 : LiDAR 가 감지한 장애물
    "LIDAR_KNOWN": 0x00000002,  # bit 1 : LiDAR 가 알고 있는 영역
    "ROBOT_PASSED": 0x00000004,  # bit 2 : 로봇이 지나간 영역
    "REAL_WALL": 0x00000008,  # bit 3 : 장애물
    "BUMP_CLOSE": 0x00000010,  # bit 4 : 범핑 감지 근방
    "STATION_CLOSE": 0x00000020,  # bit 5 : 충전기 근방
    "REAL_WALL_CLOSE": 0x00000040,  # bit 6 : 장애물 근방
    "DANGEROUS_CLOSE": 0x00000080,  # bit 7 : 위험구역 근방
    "GATE_CLOSE": 0x00000100,  # bit 8 : Gate 근방
    "SECTOR_WALL": 0x00000200,  # bit 9 : Sector Wall
    "SECTOR_WALL_CLOSE": 0x00000400,  # bit 10 : Sector Wall 근방
    "3D": 0x00000800,  # bit 11 : 3D 센서 감지
    "CLIMB": 0x00001000,  # bit 12 : 기울임 감지
    "STATION": 0x00002000,  # bit 13 : 충전기 Halo
    "SOFT_FLOOR": 0x00004000,  # bit 14 : 초음파 센서 카펫 감지
    "SLIP": 0x00008000,  # bit 15 : 바퀴 미끄러짐 감지
    "AUTO_OBS_CNT": 0x000F0000,  # bit 16,17,18,19 : 장애물 감지 횟수(0~15)
    "REGION_ID": 0x00F00000,  # bit 20,21,22,23 : region id (1~15)
    "CLIFF": 0x01000000,  # bit 24 : 추락 센서 감지
    "BUMP": 0x02000000,  # bit 25 : 범퍼 센서 감지
    "DUST": 0x04000000,  # bit 26 : 먼지 센서 감지
    "SIDEB": 0x08000000,  # bit 27 : 사이드브러시 탱글
    "PSD": 0x10000000,  # bit 28 : PSD 센서 감지
    "VIRTUAL_BOUNDARY": 0x20000000,  # bit 29 : 가상 벽
    "LIDAR_WALL_ADJUST": 0x40000000,  # bit 30 : 조정한 LiDAR Wall
    "GATE": 0x80000000,  # bit 31 : Gate Slit
    "ALL": 0xFFFFFFFF,  #  bit ALL : BDC에서 사용위해 추가
}

ONLINE_CELL_64BITS = {
    "LIDAR_WALL": 0x0000000100000000,  # bit 32 : LiDAR 가 감지한 장애물
    "LIDAR_KNOWN": 0x0000000200000000,  # bit 33 : LiDAR 가 알고 있는 영역
    "ROBOT_PASSED": 0x0000000000000004,  # bit 2 : 로봇이 지나간 영역
    "REAL_WALL": 0x0000000000000008,  # bit 3 : 장애물
    "BUMP_CLOSE": 0x0000000000000010,  # bit 4 : 범핑 감지 근방
    "STATION_CLOSE": 0x0000000000000020,  # bit 5 : 충전기 근방
    "REAL_WALL_CLOSE": 0x0000000000000040,  # bit 6 : 장애물 근방
    "DANGEROUS_CLOSE": 0x0000000000000080,  # bit 7 : 위험구역 근방
    "GATE_CLOSE": 0x0000000000000100,  # bit 8 : Gate 근방
    "SECTOR_WALL": 0x0000000000000200,  # bit 9 : Sector Wall
    "SECTOR_WALL_CLOSE": 0x0000000000000400,  # bit 10 : Sector Wall 근방
    "3D": 0x0000001000000000,  # ONLINE_CELL_BIT_3D = (CELL_BIT_3D_GRAY && !CELL_BIT_3D_CLIMB) || CELL_BIT_3D_OBS
    #                      (0x0000000400000000 && !0x0000000000000002) || (0x0000001000000000)
    # 승월 대상으로 판단하지 않는 낮은 장애물 또는 일정높이이상장애물
    "CLIMB": 0x0000000000001000,  # bit 12 : 기울임 감지
    "STATION": 0x0000000000002000,  # bit 13 : 충전기 Halo
    "SOFT_FLOOR": 0x0000400000000000,  # bit 46 : 초음파 센서 카펫 감지
    "SLIP": 0x0000000000008000,  # bit 15 : 바퀴 미끄러짐 감지
    "AUTO_OBS_CNT": 0x00000000000F0000,  # bit 16,17,18,19 : 장애물 감지 횟수(0~15)
    "REGION_ID": 0x00F0000000000000,  # bit 52,53,54,55 : region id (1~15)
    "CLIFF": 0x0000000001000000,  # bit 24 : 추락 센서 감지
    "BUMP": 0x0000000002000000,  # bit 25 : 범퍼 센서 감지
    "DUST": 0x0400000000000000,  # bit 58 : 먼지 센서 감지
    "SIDEB": 0x0000000008000000,  # bit 27 : 사이드브러시 탱글
    "PSD": 0x0000000000004000,  # bit 14 : PSD 센서 감지
    "VIRTUAL_BOUNDARY": 0x0000000020000000,  # bit 29 : 가상 벽
    "LIDAR_WALL_ADJUST": 0x0004000000000000,  # bit 50 : 조정한 LiDAR Wall
    "GATE": 0x0000000080000000,  # bit 31 : Gate Slit
    "LOING_PILE_CARPET": 0x0000020000000000,  # bit 41: 장모카펫, 필요시 물걸레 해제 후 청소
    "OBJECT": 0x0000800000000000,  # bit 47          : 사물인식 장애물
    "OBJECT_CLOSE": 0x0001000000000000,  # bit 48          : 사물인식 장애물 근방
    "WHEEL": 0x0000000000400000,  # bit 22          : 바퀴 걸림
    "LIFT": 0x0000000000800000,  # bit 23          : 바퀴 빠짐
    "DRUMB": 0x0000000004000000,  # bit 26          : 드럼브러시 탱글 <= 감지되는 경우 회피모션 수행
    "ALL": 0xFFFFFFFFFFFFFFFF,  # bit ALL : BDC에서 사용위해 추가
}

TRAJECTORY_TYPE_BITS = {
    "VACUUM": 0x00000001,
    "MOP": 0x00000002,
    "MOVING": 0x00000004,
}


TRAJECTORY_PLOT_TYPE = {
    "0": {
        "color": "magenta",
        "marker": None,
        "ls": "-",
        "lw": 1,
        "markersize": None,
    },  # unknown
    "1": {
        "color": "mediumspringgreen",
        "marker": None,
        "ls": "-",
        "lw": 1,
        "markersize": None,
    },  # vaccum only
    "2": {
        "color": "aqua",
        "marker": None,
        "ls": "-",
        "lw": 0.5,
        "markersize": None,
    },  # mop only
    "3": {
        "color": "black",
        "marker": None,
        "ls": "-",
        "lw": 0.5,
        "markersize": None,
    },  # vaccum + mop
    "4": {
        "color": "darkorange",
        "marker": None,
        "ls": ":",
        "lw": 1,
        "markersize": None,
    },  # moving only
    "5": {
        "color": "mediumspringgreen",
        "marker": None,
        "ls": ":",
        "lw": 1,
        "markersize": None,
    },  # moving + vaccum
    "6": {
        "color": "aqua",
        "marker": "x",
        "ls": ":",
        "lw": 1,
        "markersize": 2,
    },  # "mop+moving"
    "7": {
        "color": "black",
        "marker": None,
        "ls": ":",
        "lw": 1,
        "markersize": None,
    },  # "vacuum+mop+moving"
    "11": {
        "color": "magenta",
        "marker": None,
        "ls": "-",
        "lw": 2,
        "markersize": None,
    },  # unknown2
    "12": {
        "color": "magenta",
        "marker": None,
        "ls": "-",
        "lw": 3,
        "markersize": None,
    },  # unknown2
}

TRAJECTORY_SIMPLE_PLOT_TYPE = {
    "color": "black",
    "marker": None,
    "ls": "-",
    "lw": 0.4,
    "markersize": None,
}

TRAJECTORY_PLOT_LABEL = {
    "0": "unknown",  # unknown but NOTE: same as vaccum only
    "1": "vaccum",  # vaccum only
    "2": "mop",  # mop only
    "3": "vaccum+mop",  # vaccum + mop
    "4": "moving",  # moving only
    "5": "vacuum+moving",
    "6": "mop+moving",
    "7": "vacuum+mop+moving",
    "11": "unknown2",
    "12": "unknown3",
}

MAP_SIZE_1D_MAX = 845

sPos = namedtuple("sPos", ["i", "j"])
pose = namedtuple("pose", ["x", "y", "q"])
traj_line = namedtuple("traj_line", ["start", "end", "type", "x", "y"])
obstacle = namedtuple("obstacle", ["id", "x", "y", "score", "category"])
area = namedtuple("area", ["id", "name", "manual"])

Carpet = namedtuple("Carpet", ["id","type","theta", "center_x","center_y", "min_x","min_y", "max_x","max_y"])
Climbzone = namedtuple("Climbzone", ["id","type","theta","isSuccess", "center_x","center_y", "min_x","min_y", "max_x","max_y"])


META_INFO_KEY_LIST = [
    "mapId",
    "error",
    "cleanStatus",
    "mopCleanStatus",
    "cleanBase",
    "successStains",
    "selectedAreaCount",
    "successArea",
    "failArea",
    "successMopArea",
    "failMopArea",
    "mopCleanedCell",
    "elapsedTime",
    "startTime",
    "endTime",
    "drivingPattern",
    "suction",
    "stationCoordinate",
    "cleanMethod",
    "waterLevel",
    "timezone",
    "startTimeOffset",
    "visionVersion",
    "tmpHistoryType",
    "mopCarpetCleanOption",

]

OBSTACLE_CATEGORY_EDGECOLOR = {
    "SOCKS": "black",
    "CABLE_TYPE": "dimgrey",
    "CUPTYPE": "blue",
    "POOP": "goldenrod",
}
OBSTACLE_CATEGORY_FACECOLOR = {
    "SOCKS": "snow",
    "CABLE_TYPE": "k",
    "CUPTYPE": "white",
    "POOP": "gold",
}


ERROR_MESSAGE = {
    "None": "에러 발생이 없습니다. (None)",
    "0": "로봇청소기가 방해물로 걸려 청소가 중지되었습니다.",
    "1": "브러시에 이물질이 걸려 청소가 중지되었습니다.",
    "2": "왼쪽 바퀴에 이물질이 걸려 청소가 중지되었습니다.",
    "3": "오른족 바퀴에 이물질이 걸려 청소가 중지되었습니다.",
    "5": "충돌방지 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "6": "장애물 센서창에 먼지나 얼룩 등의 이물질이 쌓여서 청소가 중지되었습니다.",
    "7": "추락방지 센서에 먼지나 얼룩이 쌓여 중지되었습니다.",
    "8": "먼지통이 제대로 삽입되지 않아 청소가 중지되었습니다.",
    "9": "측면 회전솔에 이물질이 걸려 청소가 중지되었습니다. ",
    "11": "3D 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "12": "라이다 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "25": "로봇청소기가 충전기 위치를 찾을 수 없어 청소가 중지되었습니다.",
    "27": "로봇청소기의 바퀴가 바닥에서 떨어져 청소가 중지되었습니다.",
    "31": "청소해야 할 방을 찾을 수 없습니다. 충전기로 복귀합니다.",
    "33": "셔터에 이물질이 걸려 청소가 중지되었습니다.",
    "43": "방해 금지 시간이 되어 중지되었습니다.",
    "46": "배터리가 부족하여 청소가 중지되었습니다.",
    "48": "로봇청소기가 위치를 파악할 수 없어 청소가 중지되었습니다.",
    "52": "가구를 찾을 수 없어서 청소가 중지되었습니다.",
    "53": "진입하지 못한 방이 있습니다.",
    "54": "충전기의 위치가 변경되었거나 이동 경로에 방해물이 있는지 확인해 주세요. ",
    "55": "라이다 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "56": "로봇청소기의 시스템에 문제가 발생하여 청소가 중지되었습니다.",
    "57": "사물인식 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "58": "카메라 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "59": "3D 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "60": "라이다 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "61": "사물인식 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "62": "카메라 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "63": "로봇청소기의 시스템에 문제가 청소가 발생하여 중지되었습니다.",
    "69": "로봇청소기가 너무 오랫동안 멈춰 있어 청소가 중지되었습니다.",
    "85": "로봇청소기가 청소 제외 구역에서 움직일 수 없어서 청소가 중지되었습니다. ",
    "100": "사용자가 취소하여 청소가 중지되었습니다.",
    "101": "청소하지 못한 영역은 추락 위험이 있거나 방해물로 막힌 공간일 수 있습니다.",
    "102": "로봇청소기가 충전기 위치를 찾을 수 없어 청소가 중지되었습니다.",
    "121": "왼쪽 물걸레에 이물질이 걸렸습니다.",
    "122": "오른쪽 물걸레에 이물질이 걸렸습니다.",
    "156": "브러시에 이물질이 걸려 청소가 중지되었습니다.",
    "157": "왼쪽 바퀴에 이물질이 걸려 청소가 중지되었습니다.",
    "158": "오른족 바퀴에 이물질이 걸려 청소가 중지되었습니다.",
    "159": "장애물 센서창에 먼지나 얼룩 등의 이물질이 쌓여서 청소가 중지되었습니다.",
    "160": "추락방지 센서에 먼지나 얼룩이 쌓여 중지되었습니다.",
    "161": "측면 회전솔에 이물질이 걸려 청소가 중지되었습니다. ",
    "162": "셔터에 이물질이 걸려 청소가 중지되었습니다.",
    "165": "3D 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "166": "라이다 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "167": "로봇청소기의 시스템에 문제가 발생하여 청소가 중지되었습니다.",
    "168": "사물인식 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "169": "카메라 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "170": "3D 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "171": "라이다 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "172": "사물인식 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "173": "로봇청소기의 시스템에 문제가 청소가 발생하여 중지되었습니다.",
    "175": "카메라 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "179": "로봇청소기가 충전기 위치를 찾을 수 없어 청소가 중지되었습니다.",
    "185": "로봇청소기가 스테이션에 제대로 도킹되지 않아서 물걸레를 세척하지 못하고 청소가 중지되었습니다.",
    "194": "충돌방지 센서에 문제가 발생하여 청소가 중지되었습니다.",
    "207": "왼쪽 보조 바퀴에 이물질이 걸려 청소가 중지되었습니다.",
    "208": "오른쪽 보조 바퀴에 이물질이 걸려 청소가 중지되었습니다.",
    "209": "전방 롤러 가장자리에 이물질이 걸려 청소가 중지되었습니다.",
    "210": "브러시 리프팅 기능에 문제가 발생하여 청소가 중지되었습니다.",
    "211": "회전솔의 팝 아웃 기능에 문제가 발생하여 청소가 중지되었습니다.",
    "212": "오른쪽 물걸레의 팝 아웃 기능에 문제가 발생하여 청소가 중지되었습니다.",
    "250": "충전기로 복귀하는 중에 액체를 밟아서 청소가 중지되었습니다.",
}

UNUSED_ERROR_MESSAGE = {
    "10": "남은 청소를 마치기 위해 충전하고 있습니다. 로봇청소기를 임의로 이동하거나 정지 버튼을 누르면 남은 청소가 취소됩니다.",
    "21": "로봇청소기의 전원이 꺼졌습니다.",
    "23": "배터리가 부족하여 전원이 꺼졌습니다. 청소기를 충전기로 이동해 주세요.",
    "24": "충전 중에 전원 공급이 중단되어 전원이 꺼졌습니다.",
    "26": "%d분 동안 사용자의 조작이 없어 충전기로 복귀합니다.",
    "28": "청소를 완료했습니다. 충전기로 복귀합니다.",
    "30": "선택한 공간을 청소했습니다. 충전기로 돌아갑니다. ",
    "32": "에너지 절약 모드를 켜면 충전이 완료되었을 때 자동으로 전원을 끕니다.",
    "41": "예약 청소를 시작합니다.",
    "42": "로봇청소기가 충전기에 있지 않아 예약 청소를 시작할 수 없습니다.",
    "44": "먼지통을 비우기 위해 충전기로 복귀합니다.",
    "45": "청소를 완료했습니다. 청소 리포트를 확인해 보세요.",
    "47": "현재 위치를 찾을 수 없어 대기 모드로 전환합니다.",
    "49": "현재 위치를 찾을 수 없어 임시로 맵을 그리면서 청소합니다.",
    "50": "충전기 안에 있는 먼지봉투를 교체하세요. 교체할 때 비닐 등 이물질로 인해 봉투 입구가 막히지 않도록 해 주세요.",
    "51": "자율 주행하며 공간을 학습하여 맵을 완성했습니다. ",
    "65": "로봇청소기가 움직임을 감지하여 영상을 촬영했습니다. 확인해 보세요.",
    "66": "작동 금지 시간이 되어 청소를 중단했습니다.",
    "67": "로봇청소기가 충전기에 있지 않아 예약한 모니터링을 실행할 수 없습니다.",
    "68": "예약한 모니터링을 실행합니다.",
    "70": "선택한 곳에 도착했어요. 모니터링해 보세요.",
    "71": "절전 모드로 전환합니다.",
    "72": "절전 모드로 전환합니다.",
    "73": "자율주행하며 공간을 학습하여 맵을 빠르게 그릴 수 있습니다.",
    "74": "현재 위치를 찾을 수 없습니다. 이사를 했거나 충전기의 위치가 바뀌었다면 맵을 다시 그려보세요",
    "76": "청소를 완료하고 맵을 업데이트했습니다. ",
    "78": "맵을 완성하지 못했습니다. 다시 맵을 그려주세요.",
    "79": "로봇청소기가 모니터링할 구역을 찾을 수 없습니다. 충전기의 위치가 변경되지 않았는지, 이동 경로에 장애물이 없는지 확인하세요. ",
    "80": "예약 모니터링을 완료하고 충전기로 돌아갑니다.",
    "83": "남은 공간 학습을 마치기 위해 충전하고 있습니다. 로봇청소기를 임의로 이동하거나 정지 버튼을 누르면 남은 공간 학습이 취소됩니다.",
    "84": "로봇청소기가 원활히 움직일 수 없습니다. 로봇청소기가 장애물에 걸렸거나 바닥이 미끄러운지 확인해주세요.",
    "87": "데모 모드가 종료되었습니다.원치 않게 데모 모드가 종료되었다면 충전기나 로봇청소기의 상태를 확인해주세요.",
    "88": "반려동물을 찾지 못했습니다. 다시 시도할까요?",
    "89": "반려동물을 찾은 후 10분이 지나 충전기로 복귀합니다. ",
    "90": "배터리가 부족하여 펫 찾기를 취소하고 충전 복귀합니다.",
    "92": "{재충전시, 예약모니터링 불가능 노티}",
    "94": "추가 맵을 완성했습니다. 청소기를 충전기로 이동해 주세요.",
    "95": "NOTI_ID_POWER_OFF_FREEMAP // ST docs에 문구 없음",
    "96": "로봇청소기가 충전기에 있지 않아 우리 아이 마중하기를 실행할 수 없습니다.",
    "97": "로봇청소기가 위치를 인식하지 못해 아이 마중하기를 취소하고 충전기로 돌아갑니다.",
    "98": "로봇청소기가 마중 위치를 찾을 수 없어 아이 마중하기를 취소하고 충전기로 돌아갑니다.",
    "99": "마중하는 동안에 인식된 사람이 없습니다. 아이가 잘 귀가했는지 확인해 주세요.",
    "112": "로봇청소기에 문제가 발생하여 예약 청소를 시작할 수 없습니다.",
    "113": "물걸레가 없습니다. 충전기에 물걸레를 놓고 청소를 다시 시작해 주세요.",
    "114": "물걸레가 없어서 먼지흡입 청소만 진행합니다. ",
    "115": "청정 스테이션에 정수통이 없어서 물걸레를 세척할 수 없습니다. 물걸레는 청정스테이션에 두고 먼지흡입 청소만 진행합니다.",
    "116": "정수통에 물이 없어서 물걸레를 세척할 수 없습니다. 물걸레는 청정스테이션에 두고 먼지흡입 청소만 진행합니다.",
    "117": "-",
    "118": "로봇청소기에 물이 부족합니다. 충전기로 복귀하여 물을 채우고 물걸레를 세척합니다.",
    "119": "청정 스테이션의 정수통이 비었습니다. 물을 채워주세요. ",
    "120": "청정 스테이션의 오수통이 가득 찼습니다. 비워주세요.",
    "125": "정수통에 물이 없어서 청소가 일시정지되었습니다. 물을 채워주세요.",
    "127": "청정 스테이션에 정수통이 없어서 물걸레 청소가 일시정지되었습니다. 정수통을 장착해 주세요.",
    "128": "로봇청소기가 다른 동작을 실행중이여서 예약 청소를 시작할 수 없습니다.",
    "129": "정수통에 물이 없어서 물걸레 세척이 일시정지되었습니다. 물을 채워주세요.",
    "130": "청정 스테이션에 오수통이 없어서 물걸레를 세척할 수 없습니다. 물걸레는 청정스테이션에 두고 먼지흡입 청소만 진행합니다.",
    "131": "청정 스테이션에 오수통이 없어서 물걸레 청소가 일시정지되었습니다. 오수통을 장착해 주세요.",
    "132": "청정 스테이션에 오수통이 없어서 물걸레 세척이 일시정지 되었습니다. 오수통을 장착해 주세요.",
    "133": "오수통이 가득 차서 물걸레를 세척할 수 없습니다. 물걸레는 청정스테이션에 두고 먼지흡입 청소만 진행합니다.",
    "134": "오수통이 가득 차서 물걸레 청소가 일시정지 되었습니다. 물을 비워주세요.",
    "135": "오수통이 가득 차서 물걸레 세척이 일시정지 되었습니다. 물을 비워주세요.",
    "136": "청정 스테이션에 세척판이 없어서 물걸레를 세척할 수 없습니다. 물걸레는 청정스테이션에 두고 먼지흡입 청소만 진행합니다.",
    "137": "청정 스테이션에 세척판이 없어서 물걸레 청소가 일시정지 되었습니다. 세척판을 제대로 장착해 주세요. ",
    "138": "청정 스테이션에 세척판이 없어서 물걸레 세척이 일시정지 되었습니다. 세척판을 제대로 장착해 주세요.",
    "139": "청정 스테이션의 세척조가 가득 차서 물걸레를 세척할 수 없습니다. 물걸레는 청정스테이션에 두고 먼지흡입 청소만 진행합니다.",
    "140": "청정 스테이션의 세척조가 가득 차서 물걸레 청소를 시작할 수 없습니다. 고인 물을 비우고 세척조를 청소한 후 다시 시작해 주세요.",
    "141": "청정 스테이션의 세척조가 가득 차서 물걸레를 세척할 수 없습니다. 고인 물을 비우고 세척조를 청소해 주세요.",
    "142": "청정 스테이션에 누수가 감지되어 물걸레를 세척할 수 없습니다. 물걸레는 청정스테이션에 두고 먼지흡입 청소만 진행합니다.",
    "143": "청정 스테이션에 누수가 감지되어 물걸레를 세척 할 수 없습니다. 문제가 지속되면 서비스 센터에 문의하세요.",
    "144": "청정 스테이션에 정수통이 없어서 물걸레 세척이 일시정지되었습니다. 정수통을 장착해주세요.",
    "145": "물걸레를 세척한 물이 오수통으로 흡입되지 않아 물걸레 청소를 시작할 수 없습니다. 오수통이 제대로 장착되어 있는지 확인해 보세요. 문제가 지속되면 서비스 센터에 문의하세요.",
    "146": "물걸레를 세척한 물이 오수통으로 흡입되지 않아 세척을 진행할 수 없습니다. 오수통이 제대로 장착되어 있는지 확인해 보세요. 문제가 지속되면 서비스 센터에 문의하세요.",
    "147": "물걸레가 부착되지 않아 물걸레 청소를 시작할 수 없습니다. 먼지흡입 청소만 진행합니다.",
    "148": "물걸레가 부착되지 않아 물걸레 청소를 시작할 수 없습니다. 청정 스테이션에 물걸레가 있는지 확인하고 다시 시작해 주세요.",
    "149": "물걸레가 부착되지 않아 물걸레를 세척할 수 없습니다. 청정 스테이션에 물걸레가 있는지 확인하고 다시 시작해 주세요.",
    "150": "물걸레가 분리되지 않았습니다. 물걸레 부착 상태를 확인한 후 다시 시작해 주세요.",
    "151": "물걸레를 세척한 물이 오수통으로 흡입되지 않아 물걸레를 세척할 수 없습니다. 물걸레는 청정스테이션에 두고 먼지흡입 청소만 진행합니다.",
    "152": "로봇청소기가 다른 동작을 실행중이여서 우리 아이 마중하기를 시작할 수 없습니다.",
    "153": "로봇청소기가 다른 동작을 실행중이여서 예약한 모니터링을  시작할 수 없습니다.",
    "154": "청정 스테이션에 세척판이 없습니다. 제대로 장착되어 있는지 확인해 주세요.",
    "155": "청정 스테이션의 세척조가 가득 찼습니다. 고인 물을 비우고 세척조를 청소해 주세요.",
    "174": "배터리에 문제가 있습니다. 로봇청소기를 다시 시작하세요. 문제가 지속되면 서비스 센터에 문의하세요.",
    "176": "로봇청소기의 절전 모드로 전환됐습니다. 절전 모드 중에는 SmartThings 앱을 사용할 수 없습니다.",
    "177": "배터리가 부족하여 절전 모드로 전환됐습니다. 청소기를 충전기로 이동해 주세요.",
    "178": "충전 중에 전원 공급이 중단되어 절전 모드로 전환됐습니다.",
    "180": "물걸레 세척이 일시정지 된 후 1시간이 지나서 물걸레 청소가 취소되었습니다.",
    "181": "물걸레 세척이 일시정지 된 후 1시간이 지나서 세척이 취소되었습니다.",
    "182": "청정 스테이션에 오수통이 없어서 물걸레 건조가 일시정지 되었습니다. 오수통을 장착해 주세요.",
    "183": "오수통이 가득 차서 물걸레 건조가 일시정지 되었습니다. 물을 비워주세요.",
    "184": "물걸레 청소 중에 물이 잘 분사되지 않았습니다. 문제가 지속되면 서비스 센터에 문의하세요.",
    "186": "물걸레가 자동으로 부착되지 않습니다. 청정스테이션에서 로봇청소기를 꺼내서 물걸레를 부착해 주세요.",
    "188": "-",
    "189": "최적의 스팀 성능을 유지하기 위해 청정스테이션 내부의 석회질을 제거해주세요.",
    "190": "석회질 제거 1단계를 완료했습니다. 2단계를 진행해주세요.",
    "191": "석회질 제거를 완료했습니다.",
    "192": "다음 청소를 위해 정수통에 남은 물을 확인해 보세요. 물이 부족하다면 미리 채워주세요.",
}


def get_key(json_str, key, silent):
    """
    Return the value of key from json_str.
    If key not found, return None

    NOTE: silent is not True, then print the error.
    """
    key = "x.com.samsung.da." + key
    if key not in json_str:
        if not silent:
            print(f"{key} not in meta file")
        return None
        # raise KeyError(f"{key} not in meta file")
    return json_str[key]



def get_min_max_coord(item_list, key = "vertex", init_val=1000):
    """
    Return the min/max coordinate from item_list.
    item is fetched via argument key value "vertex".

    """
    if not item_list: # item_list is empty
        return (None, None), (None, None)

    min_x, min_y = init_val, init_val
    max_x, max_y = -init_val, -init_val

    for item in item_list:
        vertex_x, vertex_y = get_key(item, key, silent=True)
        min_x = min_x if min_x <= vertex_x else vertex_x
        min_y = min_y if min_y <= vertex_y else vertex_y
        max_x = max_x if max_x >= vertex_x else vertex_x
        max_y = max_y if max_y >= vertex_y else vertex_y
    return (min_x, min_y), (max_x, max_y)


class MetaJson:
    def __init__(self):
        self.mapId = None
        self.error = None
        self.cleanStatus = None
        self.mopCleanStatus = None
        self.cleanBase = None
        self.successStains = None
        self.selectedAreaCount = None
        self.successArea = None
        self.failArea = None
        self.successMopArea = None
        self.failMopArea = None
        self.mopCleanedCell = None
        self.elapsedTime = None
        self.startTime = None
        self.endTime = None
        self.drivingPattern = None
        self.suction = None
        self.stationCoordinate = None
        self.cleanMethod = None
        self.waterLevel = None
        self.timezone = None
        self.tmpHistoryType = None
        self.mopCarpetCleanOption = None
        self.obstacle_list = []
        self.area_list = []
        self.carpet_list = []
        self.climbzone_list = []


    def __del__(self):
        pass

    @classmethod
    def fromfile(cls, filename):
        "Initialize meta class from a file"
        meta = cls()
        meta.readmeta(filename)
        return meta

    def readmeta(self, filename, silent=True):
        with open(filename, "r", encoding="utf-8") as metaf:
            meta_json = json.load(metaf)

        for key in META_INFO_KEY_LIST:
            setattr(self, key, get_key(meta_json, key, silent=silent))

        self.obstacle_list.clear()
        obstacle_json_list = get_key(meta_json, "obstacle", silent=silent)
        if obstacle_json_list is not None:
            for item in obstacle_json_list:
                oid = get_key(item, "id", silent=silent)
                score = get_key(item, "score", silent=silent)
                category = get_key(item, "obstacleName", silent=silent)
                x, y = get_key(item, "coordinate", silent=silent)
                
                if category == "POOP" : # 17x17 cell block
                    for  x_dist in range(-9,10):
                        for y_dist in range(-9, 10):
                            self.obstacle_list.append(obstacle(oid, x+x_dist, y+y_dist, score, category))
                # elif category == 'CUPTYPE': 
                else:
                    self.obstacle_list.append(obstacle(oid, x, y, score, category))    

        self.area_list.clear()
        area_json_list = get_key(meta_json, "areaName", silent=silent)
        if area_json_list is not None:
            for item in area_json_list:
                id = get_key(item, "id", silent=silent)
                name = get_key(item, "name", silent=silent)
                manual = get_key(item, "manual", silent=silent)
                self.area_list.append(area(id, name, manual))


        self.carpet_list.clear()
        carpet_outer_json = get_key(meta_json, "carpet", silent=silent)
        carpet_json_list = get_key(carpet_outer_json, "items", silent=silent) if carpet_outer_json is not None else None
        if carpet_json_list is not None:
            for item in carpet_json_list:
                cid = get_key(item, "id", silent=silent)
                ctype = get_key(item, "type", silent=silent)
                theta = get_key(item, "theta", silent=silent)
                center_x, center_y = get_key(item, "center", silent=silent)
                (min_x, min_y), (max_x, max_y) = get_min_max_coord(get_key(item, "polygon", silent=silent), "vertex")
                self.carpet_list.append(Carpet(cid, ctype, theta, center_x, center_y, min_x, min_y, max_x, max_y))

        self.climbzone_list.clear()
        climbzone_list = get_key(meta_json, "climbzones", silent=silent)
        if climbzone_list is not None:
            for item in climbzone_list:
                cid = get_key(item, "id", silent=silent)
                theta = get_key(item, "theta", silent=silent)
                ctype = get_key(item, "type", silent=silent)
                issuccess = get_key(item, "isSuccess", silent=silent)
                center_x, center_y = get_key(item, "center", silent=silent)
                (min_x, min_y), (max_x, max_y) = get_min_max_coord(get_key(item, "polygon", silent=silent), "vertex")
                self.climbzone_list.append(Climbzone(cid, ctype, theta, issuccess, center_x, center_y, min_x, min_y, max_x, max_y))

        return self

    def print_metadata(self):

        print(f"mapId                        = {self.mapId}")
        print(
            f"error                        = {self.error} ({ERROR_MESSAGE.get(self.error.split('_')[1],'등록되지 않은 에러')})"
        )
        print(f"cleanStatus                  = {self.cleanStatus}")
        print(f"mopCleanStatus               = {self.mopCleanStatus}")
        print(f"cleanBase                    = {self.cleanBase}")
        print(f"successStains                = {self.successStains}")
        print(f"selectedAreaCount            = {self.selectedAreaCount}")
        print(f"successArea                  = {self.successArea}")
        print(f"failArea                     = {self.failArea} ")
        print(f"successMopArea               = {self.successMopArea}")
        print(f"failMopArea                  = {self.failMopArea}")
        print(f"elapsedTime                  = {self.elapsedTime}")
        print(
            f"startTime                    = {self.startTime}  (= {datetime.datetime.fromtimestamp(self.startTime, tz=timezone.utc )})"
        )
        print(
            f"endTime                      = {self.endTime}  (= {datetime.datetime.fromtimestamp(self.endTime, tz=timezone.utc)})"
        )
        print(
            f"timezone(offset)             = {self.timezone}(+{int(self.startTimeOffset) // (60*60):02}H)"
        )
        print(f"drivingPattern               = {self.drivingPattern}")
        print(f"suction                      = {self.suction}")
        print(f"stationCoordinate            = {self.stationCoordinate}")
        print(f"cleanMethod                  = {self.cleanMethod}")
        print(f"waterLevel                   = {self.waterLevel}")
        print(f"area name: ", end="")
        for item in self.area_list:
            print(f"   {item.id}({item.name})", end="")

        print(f"\nobstacle list: id  score    category         [x , y ]")
        for item in self.obstacle_list:
            print(
                f"   {item.id:>13}  {item.score:4.2f} {item.category:^20} [{item.x},{item.y}]"
            )


class OnlineMap:
    def __init__(self):
        self.map_size = 0
        self.cell_data_size = 0
        self.num_of_trajectory = 0
        self.robot_direction = 0
        self.micom_mode = 0
        self.start_time = 0
        self.elapsed_clean_time = 0
        self.dry_cleaned_cell = 0
        self.dry_cleaned_square_meter = 0
        self.expected_clean_complete_time = 0
        self.clean_tool_type = 0
        self.door_list_size = 0
        self.valid_dock_pos = 0
        self.online_map_version = 0
        self.online_current_used_map_id = 0

        self.cell_data = None  # will be initialized when reading cell_data_size
        self.online_cell_bits = None

        self.trajectory = []  # std::vector<sPos>
        self.door_pos_list = []  # std::vector<std::pair<sPos, sPos>>
        self.trajectory_type_list = []  # std::vector<int>

        self.metaObj = None
        self.metafilename = None

    def __del__(self):
        pass

    def readmeta(self, metafilename=None):
        if metafilename is None:
            directory, filename = os.path.split(self.mapfilename)
            metafilename = os.path.join(
                directory, filename.split(".")[0] + "_meta.json"
            )
            metafilename_stale = os.path.join(
                directory, filename.split(".")[0] + ".meta"
            )

            if not os.path.exists(metafilename) and os.path.exists(metafilename_stale):
                metafilename = metafilename_stale

        self.metafilename = metafilename
        self.metaObj = MetaJson.fromfile(metafilename)

        # if not self.start_time:
        #     self.start_time = self.metaObj.startTime

    def print_metadata(self):
        if self.metaObj is None:
            print(f"Metafile is not loaded yet")
        else:
            self.metaObj.print_metadata()

    def get_map_bitsize(self):
        if self.cell_data_size == 0:  # if not initialized
            raise ValueError("map object not initialized!")
        return 32 if self.cell_data_size == 4 else 64

    @classmethod
    def fromfile(cls, filename):
        "Initialize map from a file"

        omap = cls()
        omap.mapfilename = filename
        try:
            ret = omap.readmap(filename)
        except Exception as e:
            return None

        if ret != 0:
            print(f"Partial map object returned due to error code : {ret}")
            return None

        return omap

    def readmap(self, filename):
        try:
            self._readmap(filename)
            self.mapfilename = filename
        except Exception as e:
            print(e)
            m = re.search(r"(?<=Errcode )-\d{1,2}\b", str(e))
            print(m)
            if m:
                return int(m.group())
            else:
                return -1000
        return 0

    def _read_i32(self, fp, errcode, field):
        "Read one int32; raise IOError with the field's errcode on failure (behavior-preserving helper)."
        try:
            return struct.unpack("i", fp.read(4))[0]
        except Exception as e:
            raise IOError(f"Errcode {errcode} : {field} does not exist! \n {e}")

    def _read_pos(self, fp, errcode, field):
        "Read one sPos (two int16); raise IOError with the field's errcode on failure."
        try:
            return sPos(*struct.unpack("hh", fp.read(4)))
        except Exception as e:
            raise IOError(f"Errcode {errcode} : {field} does not exist! \n {e}")

    def _read_cell_data(self, fp):
        "Read the map_size x map_size cell_data grid (errcode -9 on failure)."
        try:
            for i in range(self.map_size):
                for j in range(self.map_size):
                    self.cell_data[i][j] = struct.unpack(
                        "I" if self.cell_data_size == 4 else "Q",
                        fp.read(self.cell_data_size),
                    )[
                        0
                    ]  # 'I' unsigned int 4byte, 'Q' unsigned long long 8 byte
        except Exception as e:
            raise IOError(
                f"Errcode -9 : cell_data[{i}][{j}] does not exist! \n {e}"
            )

    def _readmap(self, filename):
        if not os.path.exists(filename):
            print(f"{filename} does not exists!!")
            return -1

        with open(filename, "rb") as fp:
            # Read map_size
            try:
                self.map_size = struct.unpack("i", fp.read(4))[0]
            except Exception as e:
                raise IOError(f"Errcode -2 : map size does not exist! \n {e}")

            if self.map_size != MAP_SIZE_1D_MAX:
                if self.map_size == 0x40490FDB:
                    raise ValueError(f"Errcode -3: format invalid (V2 format)")
                raise ValueError(
                    f"Errcode -3: map size {self.map_size} != {MAP_SIZE_1D_MAX}"
                )

            # Read cell_data_size
            try:
                self.cell_data_size = struct.unpack("i", fp.read(4))[0]
            except Exception as e:
                raise IOError(f"Errcode -4 : cell_data_size does not exist! \n{e}")

            if self.cell_data_size in (4, 8):  # sizeof(OnlineCellData)
                self.cell_data = np.zeros(
                    (MAP_SIZE_1D_MAX, MAP_SIZE_1D_MAX),
                    dtype=(np.uint32 if self.cell_data_size == 4 else np.uint64),
                )
                self.online_cell_bits = (
                    ONLINE_CELL_BITS if self.cell_data_size == 4 else ONLINE_CELL_64BITS
                )
            else:
                raise ValueError(
                    f"Errcode -5: cell data size should be 4 or 8 but {self.cell_data_size}!! \n"
                )

            # Read ij_min, ij_max, ij_remain_cell
            self.ij_min = self._read_pos(fp, -6, "ij_min")
            self.ij_max = self._read_pos(fp, -7, "ij_max")
            self.ij_remain_cell = self._read_pos(fp, -8, "ij_remain_cell")

            # Read cell_data
            self._read_cell_data(fp)

            # Read num_of_trajectory
            try:
                self.num_of_trajectory = struct.unpack("i", fp.read(4))[0]
            except IOError as e:
                raise IOError(
                    f"Errcode -10 : num_of_trajectory does not eixsit! \n {e}"
                )

            # self.trajectory.clear()
            try:
                self.trajectory = [
                    sPos(*struct.unpack("hh", fp.read(4)))
                    for i in range(self.num_of_trajectory)
                ]
            except IOError as e:
                raise IOError(f"Errcode -11 : trajectory data does not exist! \n {e}")

            # Read robot_direction, micom_mode, start_time, elapsed_clean_time, dry_cleaned_cell, dry_cleaned_square_meter, expected_clean_complete_time, clean_tool_type
            self.robot_direction = self._read_i32(fp, -12, "robot_direction")
            self.micom_mode = self._read_i32(fp, -13, "micom_mode")
            self.start_time = self._read_i32(fp, -14, "start_time")
            self.elapsed_clean_time = self._read_i32(fp, -15, "elapsed_clean_time")
            self.dry_cleaned_cell = self._read_i32(fp, -16, "dry_cleaned_cell")
            self.dry_cleaned_square_meter = self._read_i32(
                fp, -17, "dry_cleaned_square_meter"
            )
            self.expected_clean_complete_time = self._read_i32(
                fp, -18, "expected_clean_complete_time"
            )
            self.clean_tool_type = self._read_i32(fp, -19, "clean_tool_type")

            # Read door_list_size
            self.door_list_size = self._read_i32(fp, -20, "door_list_size")

            # self.door_pos_list.clear()
            try:
                self.door_pos_list = [
                    (
                        sPos(*struct.unpack("hh", fp.read(4))),
                        sPos(*struct.unpack("hh", fp.read(4))),
                    )
                    for i in range(self.door_list_size)
                ]
            except Exception as e:
                raise IOError(f"Errcode -21 : door_pos_list does not exist! \n {e}")

            # self.door_pos_list = [struct.unpack('hhhh', fp.read(8)) for i in range(self.door_list_size)]

            # Read valid_dock_pos, online_map_version, trajectory_type_list, online_current_used_map_id
            self.valid_dock_pos = self._read_i32(fp, -22, "valid_doc_pos")

            try:
                self.online_map_version = struct.unpack("i", fp.read(4))[0]
            except Exception as e:
                print(
                    "Errcode -23 : online map version does not exist. old model (VR9500, VR8500, VR8000). continue "
                )
                self.online_map_version = None  # nothing to assign

            # self.trajectory_type_list = [0 for i in range(self.num_of_trajectory)]
            if (
                self.online_map_version is not None
            ):  # if online_map_version was parsed successfully
                try:
                    # self.trajectory_type_list.clear()
                    self.trajectory_type_list = [
                        struct.unpack("i", fp.read(4))[0]
                        for i in range(self.num_of_trajectory)
                    ]
                except Exception as e:
                    self.trajectory_type_list = [
                        0 for i in range(self.num_of_trajectory)
                    ]
                    raise IOError(
                        f"Errcode -24 : trajectory_type_list does not exist! \n {e}"
                    )

            self.online_current_used_map_id = self._read_i32(
                fp, -25, "online_current_used_map_id"
            )

            # 마지막 데이터까지 읽은 것을 확인하기 위함
            CHECK_LENGTH = 1000
            dummy = 0
            ret = -9999

            for i in range(CHECK_LENGTH):
                if len(fp.read(1)) < 1:
                    return ret
                ret -= 1
            return ret

    def print_summary(self):
        print(f"ij_min                       = {self.ij_min.i} {self.ij_min.j}")
        print(f"ij_max                       = {self.ij_max.i} {self.ij_max.j}")
        print(f"num_of_trajectory            = {self.num_of_trajectory}")
        print(f"expected_clean_complete_time = {self.expected_clean_complete_time}")

        region_cell_fulldata = self.get_cell_fulldata("REGION_ID", enlarge_scale=40)
        if len(region_cell_fulldata):  # if region info does exist
            x, y, region_idx = zip(*region_cell_fulldata)

            # Note: region index is saved at 52-54 for 64bits map, but at 20-23 for 32bits map
            rshift_counter = 20 if self.get_map_bitsize() == 32 else 52
            region_idx = [idx >> rshift_counter for idx in region_idx]
            unique_region_idx = sorted(list(set(region_idx)))
            print(f"Total # of region cells : {len(x)}")
            print(
                f"# of different region {len(unique_region_idx)}, region indexes:  {[int(val) for val in unique_region_idx]}"
            )

        print(f"selectedAreaCount            = {self.metaObj.selectedAreaCount}")
        print(f"successArea                  = {self.metaObj.successArea}")
        print(f"failArea                     = {self.metaObj.failArea} ")
        print(f"successMopArea                  = {self.metaObj.successMopArea}")
        print(f"failMopArea                     = {self.metaObj.failMopArea} ")
        print(f"area name: ", end="")
        for item in self.metaObj.area_list:
            print(f"   {item.id}({item.name})", end="")
        print(f"\ndrivingPattern               = {self.metaObj.drivingPattern}")
        print(f"suction                      = {self.metaObj.suction}")
        print(f"cleanMethod                  = {self.metaObj.cleanMethod}")
        print(f"waterLevel                   = {self.metaObj.waterLevel}")

    def print_data(self):
        print(f"map_size (*)                 = {self.map_size}x{self.map_size}")
        print(f"cell_data_size (*)           = {self.cell_data_size}cm")
        print(f"ij_min                       = {self.ij_min.i} {self.ij_min.j}")
        print(f"ij_max                       = {self.ij_max.i} {self.ij_max.j}")
        print(
            f"ij_remain_cell               = {self.ij_remain_cell.i} {self.ij_remain_cell.j}"
        )
        print(f"num_of_trajectory            = {self.num_of_trajectory}")
        print(f"robot_direction              = {self.robot_direction}")
        print(f"micom_mode                   = {self.micom_mode}")
        print(
            f"start_time                   = {self.start_time}  (= {datetime.datetime.fromtimestamp(self.start_time, tz=timezone.utc)})"
        )
        print(f"elapsed_clean_time           = {self.elapsed_clean_time} min")
        print(f"dry_cleaned_cell             = {self.dry_cleaned_cell}")
        print(f"cleaned_square_meter         = {self.dry_cleaned_square_meter}")
        print(f"expected_clean_complete_time = {self.expected_clean_complete_time}")
        print(f"clean_tool_type              = {self.clean_tool_type}")
        print(f"door_list_size               = {self.door_list_size}")
        print(f"valid_dock_pos               = {self.valid_dock_pos}")
        print(f"online_map_version (*)       = {self.online_map_version}")
        print(f"online_current_used_map_id   = {self.online_current_used_map_id}")

    def print_region_info(self):
        region_cell_fulldata = self.get_cell_fulldata("REGION_ID", enlarge_scale=40)

        if not len(region_cell_fulldata):  # if region info does not exist
            print(" Total # of region cells : 0")
            return

        x, y, region_idx = zip(*region_cell_fulldata)

        # Note: region index is saved at 52-54 for 64bits map, but at 20-23 for 32bits map
        rshift_counter = 20 if self.get_map_bitsize() == 32 else 52
        region_idx = [idx >> rshift_counter for idx in region_idx]
        unique_region_idx = sorted(list(set(region_idx)))
        print(f" Total # of region cells : {len(x)}")
        print(
            f" # of different region {len(unique_region_idx)}, region indexes:  {[int(val) for val in unique_region_idx]}"
        )
        for idx in unique_region_idx:
            sub_region_x = [
                x_val for (x_val, region_val) in zip(x, region_idx) if region_val == idx
            ]
            sub_region_y = [
                y_val for (y_val, region_val) in zip(y, region_idx) if region_val == idx
            ]
            print(f"    region index : {idx:>2}, # of cells: {len(sub_region_x):6,}")

    def print_obstacle_info(self):
        obstacle_cell_fulldata = self.get_cell_fulldata(
            "AUTO_OBS_CNT", enlarge_scale=40
        )
        x, y, obstacle_cnt = zip(*obstacle_cell_fulldata)

        # Note: Obstacle count is located at the same positions for both 32bits and 64 bits
        obstacle_cnt = [cnt >> 4 * 4 for cnt in obstacle_cnt]
        unique_obstacle_cnt = sorted(list(set(obstacle_cnt)))

        print(f" Total # of obstacle cells : {len(x):3}")
        for cnt in unique_obstacle_cnt:
            print(
                f"    count : {cnt:2},  # of cells: {len([1 for val in obstacle_cnt if val == cnt]):3}"
            )

    def get_cell_fulldata(self, mask_name, enlarge_scale=1):
        cell_position = self.get_cell_position(
            mask_name, scale=1
        )  # NOTE: the scale shoudl be 1, since we just need the exact (non-scaled) positions

        flag_64bit_3d = (
            True if (self.get_map_bitsize() == 8) and (mask_name == "3D") else False
        )
        mask = self.online_cell_bits[mask_name]
        return [
            (
                i * enlarge_scale,
                j * enlarge_scale,
                (
                    0x0000001000000000
                    if flag_64bit_3d
                    else self.cell_data[i + (self.map_size - 1) // 2][
                        j + (self.map_size - 1) // 2
                    ]
                    & mask
                ),
            )
            for (i, j) in cell_position
        ]

    def _masked_cell_positions(self, scale, predicate):
        "(i*scale, j*scale) for in-bounds cells whose value satisfies predicate. Order: j outer, i inner."
        half = (self.map_size - 1) // 2
        positions = []
        for j in range(self.ij_min.j, self.ij_max.j):
            for i in range(self.ij_min.i, self.ij_max.i):
                ci, cj = i + half, j + half
                if (
                    (0 <= ci < self.map_size)
                    and (0 <= cj < self.map_size)
                    and predicate(self.cell_data[ci][cj])
                ):
                    positions.append((i * scale, j * scale))
        return positions

    def get_cell_position(self, mask_name, scale=1):
        if (self.get_map_bitsize() == 8) and (mask_name == "3D"):
            # 64bit map, "3D" mask should be composed like this (CELL_BIT_3D_GRAY && !CELL_BIT_3D_CLIMB) || CELL_BIT_3D_OBS
            # to simplify the code, let's hard-code the logic
            return self._masked_cell_positions(
                scale,
                lambda v: ((v & 0x0000000400000000) and not (v & 0x0000000000000002))
                or (v & 0x0000001000000000),
            )
        else:
            mask = self.online_cell_bits[mask_name]
            return self._masked_cell_positions(scale, lambda v: v & mask)

    def print_cell_data(self, mask_name, scale=1):
        for i, j in self.get_cell_position(mask_name):
            print(f"{i*scale:+5d}, {j*scale:+5d}")

    def get_trajectory(self):
        return [(p.i, p.j) for p in self.trajectory]

    def print_trajectory(self):
        for i, j in self.get_trajectory_data():
            print(f"{i:+5d}, {j:+5d}")
        # for k in range(self.num_of_trajectory):
        #     p = self.trajectory[k]
        #     type_ = -1
        #     if k < len(self.trajectory_type_list):
        #         type_ = self.trajectory_type_list[k]

        #     # printf("%s[%4d] (%+5d, %+5d) %d\n", indent.c_str(), k, p.i, p.j, type_);
        #     print(f"{p.i:+5d}, {p.j:+5d}")

    def print_robot_pose(self):
        if len(self.trajectory) == 0:
            return
        pos = self.trajectory[-1]
        direction = self.robot_direction
        print(f"{pos.i:+5d} mm, {pos.j:+5d} mm, {direction:+5d} deg")

    def _meta_title_fields(self):
        "Compute (cleaning_method, cleaning_base, selected_area_count, failed_area_count, error_msg) for the title."
        if self.metaObj is None:
            return "NA", "NA", "NA", "NA", "NA"

        cleaning_method = self.metaObj.cleanMethod.split("_")[1]
        cleaning_base = self.metaObj.cleanBase.split("_")[1]
        meta_selected_area_count = (
            self.metaObj.selectedAreaCount
            if self.metaObj.selectedAreaCount is not None
            else "NA"
        )

        if (
            self.metaObj.cleanMethod == "CleaningMethod_Mop"
        ):  # 진공 청소 없는 경우 (물걸레질만 있을 경우)
            meta_failed_area_count = (
                len(self.metaObj.failMopArea)
                if (
                    meta_selected_area_count != "NA"
                    and self.metaObj.failMopArea is not None
                )
                else "NA"
            )
        else:  # 진공 청소가 있는 경우
            meta_failed_area_count = (
                len(self.metaObj.failArea)
                if self.metaObj.failArea is not None
                else "NA"
            )
        meta_error_msg = (
            ERROR_MESSAGE.get(
                self.metaObj.error.split("_")[1], "등록되지 않은 에러"
            )
            if self.metaObj.error is not None
            else "NA"
        )
        return (
            cleaning_method,
            cleaning_base,
            meta_selected_area_count,
            meta_failed_area_count,
            meta_error_msg,
        )

    def get_map_info_title(self, without_di=False, only_di=True, utc=False):
        basename = os.path.basename(self.mapfilename).split(".")[0]

        # title에 남길 파일 정보를 결정. 초기에 without_di를 사용해서,
        # 호환성 유지를 위해 only_di argument를 추가로 배치함.
        if only_di:  # remove trailing signature
            name = basename.split("_")[0]  # keep only di
        elif without_di:  # optional : delete di
            name = re.sub(
                r"[\da-zA-Z]{8}-[\da-zA-Z]{4}-[\da-zA-Z]{4}-[\da-zA-Z]{4}-[\da-zA-Z]{12}",
                "",
                basename,
            )

        if len(basename.split("_")) == 3: #  0fc3a666-c993-5fc1-7bbc-d445cb0fee59_1760fbc9_90F  model added 
            model = basename.split("_")[-1]
        else:
            model = ""

        start_time = datetime.datetime.fromtimestamp(
            self.start_time if self.start_time else self.metaObj.startTime,
            tz=timezone.utc,
        ).strftime("%Y-%m-%d %H:%M:%S")

        start_time_utc = datetime.datetime.fromtimestamp(
            (
                self.start_time
                if (
                    self.start_time and self.start_time > 1600000000
                )  # datetime.datetime.fromtimestamp(1600000000)  # == datetime.datetime(2020, 9, 13)
                else self.metaObj.startTime
            ),
            tz=timezone.utc,
        )

        end_time_utc = datetime.datetime.fromtimestamp(
            (
                self.metaObj.endTime
                if (
                    self.metaObj is not None
                    and self.metaObj.endTime
                    and self.metaObj.endTime > 1600000000
                )
                else -1
            ),
            tz=timezone.utc,
        )

        start_time_str = (
            start_time_utc
            + datetime.timedelta(
                seconds=int(self.metaObj.startTimeOffset) if not utc else 0
            )
        ).strftime("%Y-%m-%d %H:%M:%S")

        end_time_str = (
            end_time_utc
            + datetime.timedelta(
                seconds=int(self.metaObj.startTimeOffset) if not utc else 0
            )
        ).strftime("%Y-%m-%d %H:%M:%S")

        elapsed_clean_time = self.elapsed_clean_time
        cleaned_square_meter = self.dry_cleaned_square_meter
        expected_clean_complete_time = self.expected_clean_complete_time
        trajectory_step_counter = len(self.trajectory)

        (
            cleaning_method,
            cleaning_base,
            meta_selected_area_count,
            meta_failed_area_count,
            meta_error_msg,
        ) = self._meta_title_fields()

        return f"{name} {model} ({cleaning_method}_{cleaning_base})\n({start_time_str}-{end_time_str} ({'UTC' if utc else self.metaObj.timezone}))\n{cleaned_square_meter}$m^2$({elapsed_clean_time}min,{trajectory_step_counter}step,+{expected_clean_complete_time}min)_목표({meta_selected_area_count})_실패({meta_failed_area_count}) \n [{meta_error_msg}]"

    def save_online_map(self, mapsize=None, filename=None, no_image_popup=True):
        """
        At the time, due to display issue, this method seems not working
        """
        from joblib import Parallel, delayed

        result = Parallel(n_jobs=1, backend="multiprocessing")(
            delayed(self.display_online_map)(mapsize, filename, no_image_popup)
            for _ in range(1)
        )

    def display_online_map(
        self,
        mapsize=None,
        filename=None,
        no_image_popup=False,
        mapsize_scale=6,
        utc=False,
    ):
        """
        Draw and display onlinemap interactive image.
        if filename is given, the map (w/o widgets) will be also saved as filename.
        if no_image_popup is True, the map and widgets will not be shown. (Use this option to save image to file)

        NOTE: To control the display properly in Jupyter notebook, the below option is suggested.
            %matplotlib widget
            plt.ioff()

            
        """
        import matplotlib as mpl
        #import matplotlib.pyplot as plt
        import ipywidgets as widgets
        from ipywidgets import Layout
        from IPython.display import display
        import matplotlib.patches as patches

        plt.rc('font', family='NanumGothic') 
        mpl.rcParams['axes.unicode_minus'] = False
     

        # 랜덤한 데이터 생성 (32개의 그룹, 각 그룹마다 (x,y) 좌표 10개)
        # 랜덤한 데이터 생성 (32개의 그룹, 각 그룹마다 (x,y) 좌표 10개)
        np.random.seed(42)

        # get the data by map cell_bit flag
        data = {
            f"{key}": self.get_cell_position(key, scale=40)
            for (key, flag) in list(self.online_cell_bits.items())
            if key != "ALL"
        }
        trajectories = self.get_trajectory()
        default_hidden = [
            "LIDAR_KNOWN",
            "ROBOT_PASSED",
            "AUTO_OBS_CNT",
            "BUMP_CLOSE",
            "STATION_CLOSE",  # "REGION_ID",
            "REAL_WALL_CLOSE",
            "DANGEROUS_CLOSE",
            "LIDAR_WALL_ADJUST",
            "SECTOR_WALL",
            "3D",
            "SOFT_FLOOR",
        ]

        # 색상, 마커, 크기, 투명도 설정
        colors = plt.get_cmap("tab20", 32)  # 32개의 컬러 지정
        region_colors = plt.get_cmap(
            "Pastel1", 18
        )  # 기존, 21개 컬러에서 변경. #1,#2 색이 동일한 것 피하기 위함
        markers = ["o"] * 32  # , 's', 'D', '^', 'v', 'p', '*', 'X', 'h', '8']
        # sizes = np.linspace(50, 200, 32)  # 점 크기 지정
        alphas = np.linspace(0.3, 1.0, 32)  # 투명도 지정
        robot_icon_patch = None
        last_rc_x_pos = None
        last_rc_y_pos = None

        # Figure 및 Axes 생성

        if mapsize is None:
            mapsize = (
                int(
                    mapsize_scale
                    * (self.ij_max.i - self.ij_min.i + 1)
                    / (self.ij_max.j - self.ij_min.j + 1)
                ),
                mapsize_scale,
            )  # fix the Y-size to 6, then calibrate the X-size to be the 1:1 ratio
            if (filename is not None) and (mapsize[0] == 0):
                mapsize = (mapsize_scale, mapsize_scale)
            # elif (filename is not None) and (
            #     mapsize[0] < 7
            # ):  # sometimes, X-axis is too short
            #     mapsize = (6, int(6 * (mapsize[1] / mapsize[0])))

        fig, ax = plt.subplots(figsize=mapsize)

        # draw "REGION_ID"
        region_scatter = []
        region_data = []
        region_text = []
        region_cell_fulldata = self.get_cell_fulldata("REGION_ID", enlarge_scale=40)
        if len(region_cell_fulldata):  # <= if region info exists
            x, y, region_idx = zip(*region_cell_fulldata)
            rshift_counter = 20 if self.get_map_bitsize() == 32 else 52
            x, y, region_idx = (
                np.array(x),
                np.array(y),
                np.array([idx >> rshift_counter for idx in region_idx]),
            )
            unique_region_idx = sorted(list(set(region_idx)))
            for i, rid in enumerate(unique_region_idx):
                rid_x = x[np.where(region_idx == rid)]
                rid_y = y[np.where(region_idx == rid)]
                scatter = ax.scatter(
                    rid_x,
                    rid_y,
                    # color=colors(i), s=2,
                    linewidths=1,
                    color=region_colors(i * 2),
                    edgecolors=None,
                    label=None,
                )
                region_scatter.append(scatter)
                region_data.append(
                    list(zip([int(x) for x in rid_x], [int(y) for y in rid_y]))
                )
                text = ax.text(
                    (min(rid_x) + max(rid_x)) // 2,
                    (min(rid_y) + max(rid_y)) // 2,
                    s=str(rid),
                    size="large",
                )
                region_text.append(text)
                if "REGION_ID" in default_hidden:
                    scatter.set_visible(False)
                    text.set_visible(False)

        # 각 데이터 그룹의 scatter plot 저장할 딕셔너리
        # 초기 scatter plot 생성
        scatter_plots = {}
        for i, (key, value) in enumerate(data.items()):
            if len(data[key]) and key != "REGION_ID":  # == len(value)
                x, y = zip(*value)  # value[:, 0], value[:, 1]
                scatter_plots[key] = ax.scatter(
                    x,
                    y,
                    # color=colors(i),
                    s=2,
                    linewidths=1,
                    marker=None,
                    edgecolors=colors(i),
                    #    marker=markers[i % len(markers)],
                    #    s=sizes[i],
                    alpha=alphas[i],
                    label=key,
                )
                if key in default_hidden:
                    scatter_plots[key].set_visible(False)

        traj_line_data = []
        traj_line_graph = []
        # prepare trajectory line for position + type
        start = 0
        prev_traj_type = self.trajectory_type_list[start]
        for idx, traj_type in enumerate(self.trajectory_type_list):
            if prev_traj_type != traj_type:
                traj_line_data.append(
                    traj_line(
                        start,
                        idx,
                        str(prev_traj_type),
                        [traj[0] for traj in trajectories[start:idx]],
                        [traj[1] for traj in trajectories[start:idx]],
                    )
                )
                prev_traj_type = traj_type
                start = idx
        traj_line_data.append(
            traj_line(
                start,
                idx + 1,
                str(prev_traj_type),
                [traj[0] for traj in trajectories[start : idx + 1]],
                [traj[1] for traj in trajectories[start : idx + 1]],
            )
        )

        # draw trajectories
        for idx, traj in enumerate(traj_line_data):
            (line,) = ax.plot(
                [], [], **TRAJECTORY_PLOT_TYPE[traj.type], label="Trajectory"
            )
            traj_line_graph.append(line)

        obstacle_width = 100
        obstacle_height = 100
        def add_overlay_patches(items, patch_factory):
            overlay_patch_list = []
            for item in items:
                overlay_patch = patch_factory(item)
                ax.add_patch(overlay_patch)
                overlay_patch_list.append(overlay_patch)
            return overlay_patch_list

        def set_overlay_visibility(overlay_patch_list, visible):
            for overlay_patch in overlay_patch_list:
                overlay_patch.set_visible(visible)

        def create_obstacle_patch(item):
            return patches.Rectangle(
                (
                    item.x * 40 - obstacle_width // 2,
                    item.y * 40 - obstacle_height // 2,
                ),
                obstacle_width,
                obstacle_height,
                edgecolor=OBSTACLE_CATEGORY_EDGECOLOR.get(item.category, "k"),
                facecolor=OBSTACLE_CATEGORY_FACECOLOR.get(item.category, "white"),
                label=f"{item.id:02}:" + item.category + f"({item.score}%)",
            )

        def create_carpet_patch(item):
            return patches.Rectangle(
                (
                    item.min_x * 40,
                    item.min_y * 40,
                ),
                (item.max_x - item.min_x) * 40,
                (item.max_y - item.min_y) * 40,
                edgecolor="blue",
                facecolor="black",
                label=f"{item.type}",
                alpha=0.5,
            )

        def create_climbzone_patch(item):
            return patches.Rectangle(
                (
                    item.min_x * 40,
                    item.min_y * 40,
                ),
                (item.max_x - item.min_x) * 40,
                (item.max_y - item.min_y) * 40,
                edgecolor="blue",
                facecolor="red",
                label=f"{item.type}",
                alpha=0.8,
            )

        overlay_patches = {
            "obstacles": [],
            "carpet": [],
            "climbzone": [],
        }
        if self.metaObj is not None:
            overlay_patches["obstacles"] = add_overlay_patches(
                self.metaObj.obstacle_list,
                create_obstacle_patch,
            )
            overlay_patches["carpet"] = add_overlay_patches(
                self.metaObj.carpet_list,
                create_carpet_patch,
            )
            overlay_patches["climbzone"] = add_overlay_patches(
                self.metaObj.climbzone_list,
                create_climbzone_patch,
            )


        rectangle_text = ax.text(
            0.82, 0.88, "", transform=ax.transAxes, fontsize=10, color="navy"
        )

        def on_mouse_event(event):
            if event.inaxes == ax:
                for rect in overlay_patches["obstacles"]:
                    if rect.contains(event)[0]:
                        rectangle_text.set_text(rect.get_label())
                        rectangle_text.set_visible(True)
                        fig.canvas_draw_idle()
                        break
                    else:
                        rectangle_text.set_visible(False)
                        fig.canvas.draw_idle()

        fig.canvas.mpl_connect("motion_notify_event", on_mouse_event)

        # draw robotcleaner icon
        last_rc_x_pos = self.trajectory[0].i
        last_rc_y_pos = self.trajectory[0].j
        robot_icon_patch = patches.Circle(
            (last_rc_x_pos, last_rc_y_pos), radius=100, edgecolor="k", facecolor="y"
        )
        ax.add_patch(robot_icon_patch)

        # draw trajectory legend
        legend_list = []
        legend_label_list = []
        trajectory_type_list = sorted(list(set(self.trajectory_type_list)))
        for traj_type_int in trajectory_type_list:
            for idx, traj_data in enumerate(traj_line_data):
                if traj_data.type == str(traj_type_int):
                    break
            legend_list.append(traj_line_graph[idx])
            legend_label_list.append(TRAJECTORY_PLOT_LABEL[str(traj_type_int)])

        # ax.legend(legend_list, legend_label_list, bbox_to_anchor=(-0.2,0.66,0.3,0.3), ncols=1)
        legend = ax.legend(legend_list, legend_label_list, loc="best")
        # legend.remove()
        # legend.set_visible(False)
        legend.set_visible(True)

        # ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
        ax.set_xlabel("X-axis")
        ax.set_ylabel("Y-axis")
        # ax.set_title(self.get_map_info_title().encode(encoding="utf-8"), fontsize=9, loc='left')
        ax.set_title(str(self.get_map_info_title(utc=utc)), fontsize=9, loc="left")

        # plt.tight_layout()
        if no_image_popup is False:
            plt.show()

        # for debug purpose, add text display window widget
        output_widget = widgets.Output(layout={"border": "1px solid black"})

        # 그래프 업데이트 함수
        def update_plot(step):
            nonlocal last_rc_x_pos, last_rc_y_pos, robot_icon_patch
            new_rc_x_pos = None
            new_rc_y_pos = None

            # for debug purpose, add text display sample code
            # with output_widget:
            #     print("update started....")

            # draw region
            if len(region_cell_fulldata):  # if region info exists
                if checkboxes["REGION_ID"].value:
                    for i, scatter in enumerate(region_scatter):
                        scatter.set_offsets(region_data[i])
                        scatter.set_visible(True)
                else:
                    for i, scatter in enumerate(region_scatter):
                        scatter.set_visible(False)
                for text in region_text:
                    text.set_visible(checkboxes["REGION_ID"].value)

            # draw scatter-type items (= all items except REGION_ID)
            for key, scatter in scatter_plots.items():
                if checkboxes[key].value:
                    scatter.set_offsets(data[key])  # 데이터 업데이트
                    # scatter.set_alpha(alphas[int(key[1:]) - 1])  # 투명도 설정
                    # scatter.set_sizes([sizes[int(key[1:]) - 1]] * len(data[key]))  # 크기 설정
                    scatter.set_visible(True)  # 표시
                else:
                    scatter.set_visible(False)  # 숨김

            # draw trajectories, if slider acts
            if isinstance(step, int):
                for idx, traj in enumerate(traj_line_data):
                    if step >= traj.end:
                        traj_line_graph[idx].set_data(traj.x, traj.y)
                    elif traj.start <= step < traj.end:
                        traj_line_graph[idx].set_data(
                            traj.x[: step - traj.start + 1],
                            traj.y[: step - traj.start + 1],
                        )
                        new_rc_x_pos = traj.x[step - traj.start]
                        new_rc_y_pos = traj.y[step - traj.start]
                    else:
                        traj_line_graph[idx].set_data([], [])

            # erase current robotcleanser icon
            robot_icon = ax.patches[-1]
            robot_icon.remove()

            for key, overlay_patch_list in overlay_patches.items():
                if key in checkboxes:
                    set_overlay_visibility(
                        overlay_patch_list,
                        checkboxes[key].value,
                    )

            # re-draw new icon
            # icon = patches.Circle((new_rc_x_pos, new_rc_y_pos), radius=100, edgecolor='k', facecolor='y')
            # ax.add_patch(icon)

            # draw trajectories, if slider acts
            if isinstance(step, int):
                robot_icon_patch = patches.Circle(
                    (new_rc_x_pos, new_rc_y_pos),
                    radius=100,
                    edgecolor="k",
                    facecolor="y",
                )
                last_rc_x_pos = new_rc_x_pos
                last_rc_y_pos = new_rc_y_pos
            else:
                robot_icon_patch = patches.Circle(
                    (last_rc_x_pos, last_rc_y_pos),
                    radius=100,
                    edgecolor="k",
                    facecolor="y",
                )
            ax.add_patch(robot_icon_patch)

            fig.canvas.draw_idle()  # 그래프 업데이트

        # 체크박스 생성
        style = {"description_width": "initial"}
        checkboxes = {
            key: widgets.Checkbox(
                value=False if key in default_hidden else True,
                description=f"{key:<10}",
                disabled=(not len(data[key])),
                layout=Layout(width="20%", height="25px"),
                style=style,
            )
            for key in data.keys()
        }

        if self.metaObj is not None:
            for key, value in overlay_patches.items():
                checkboxes[key] = widgets.Checkbox(
                    value=True,
                    description=key,
                    disabled=(not len(overlay_patches[key])),
                    layout=Layout(width="20%", height="25px"),
                    style=style,
                )
        # 이벤트 핸들러 등록
        for checkbox in checkboxes.values():
            checkbox.observe(update_plot, "value")

        # Slider 생성
        slider = widgets.IntSlider(
            min=0,
            max=len(trajectories) - 1,
            step=1,
            value=len(trajectories) - 1,
            layout=widgets.Layout(width="60%"),
        )

        # Slider와 업데이트 함수 연결
        widgets.interactive(update_plot, step=slider)

        # 위젯 표시
        # display(widgets.VBox([widgets.HBox(list(checkboxes.values())[:6]), slider]))

        if no_image_popup is False:
            checkbox_widgets = list(checkboxes.values())
            checkbox_rows = [
                widgets.HBox(
                    checkbox_widgets[idx : idx + 6],
                    layout=Layout(width="90%", height="40px"),
                )
                for idx in range(0, len(checkbox_widgets), 6)
            ]
            display(
                widgets.VBox(
                    checkbox_rows + [slider, output_widget],
                    layout=Layout(width="90%"),
                )
            )

        # if no_image_popup and (filename is not None):
        #     return
        if filename is not None:
            plt.savefig(filename)

    def display_online_simple_map(
        self,
        mapsize=None,
        filename=None,
        no_image_popup=False,
        mapsize_scale=7,
        mul_factor=1,
    ):
        """
        Draw and display onlinemap interactive image, but for MLLM.
        if filename is given, the map (w/o widgets) will be also saved as filename.
        if no_image_popup is True, the map and widgets will not be shown. (Use this option to save image to file)

        NOTE: To control the display properly in Jupyter notebook, the below option is suggested.
            %matplotlib widget
            plt.ioff()
        """
        import ipywidgets as widgets
        from ipywidgets import Layout
        from IPython.display import display
        import matplotlib.patches as patches

        np.random.seed(42)

        # get the data by map cell_bit flag
        data = {
            f"{key}": self.get_cell_position(key, scale=40)
            for (key, flag) in list(self.online_cell_bits.items())
            if key != "ALL"
        }
        trajectories = self.get_trajectory()
        default_hidden = [
            "LIDAR_KNOWN",
            "ROBOT_PASSED",
            "AUTO_OBS_CNT",
            "BUMP_CLOSE",
            "STATION_CLOSE",  # "REGION_ID",
            "REAL_WALL_CLOSE",
            "DANGEROUS_CLOSE",
            "LIDAR_WALL_ADJUST",
            "SECTOR_WALL",
            "3D",
            "SOFT_FLOOR",
        ]

        # 색상, 마커, 크기, 투명도 설정
        colors = plt.get_cmap("tab20", 32)  # 32개의 컬러 지정
        region_colors = plt.get_cmap(
            "Pastel1", 18
        )  # 기존, 21개 컬러에서 변경. #1,#2 색이 동일한 것 피하기 위함

        markers = ["o"] * 32  # , 's', 'D', '^', 'v', 'p', '*', 'X', 'h', '8']
        # sizes = np.linspace(50, 200, 32)  # 점 크기 지정
        alphas = np.linspace(0.3, 1.0, 32)  # 투명도 지정

        # Figure 및 Axes 생성
        reference_size = max(
            (self.ij_max.i - self.ij_min.i + 1), (self.ij_max.j - self.ij_min.j + 1)
        )
        reference_scale = max((reference_size - 200) / 200.0, 1.0)

        if mapsize is None:
            mapsize = (
                int(
                    mapsize_scale
                    * reference_scale
                    * (self.ij_max.i - self.ij_min.i + 1)
                    / (self.ij_max.j - self.ij_min.j + 1)
                ),
                mapsize_scale * reference_scale,
            )  # fix the Y-size to 6, then calibrate the X-size to be the 1:1 ratio
            if (filename is not None) and (mapsize[0] == 0):
                mapsize = (mapsize_scale, mapsize_scale)

        fig, ax = plt.subplots(figsize=mapsize)

        # draw "REGION_ID"
        region_scatter = []
        region_data = []
        region_text = []
        region_cell_fulldata = self.get_cell_fulldata("REGION_ID", enlarge_scale=40)

        if len(region_cell_fulldata):  # <= if region info exists
            x, y, region_idx = zip(*region_cell_fulldata)
            rshift_counter = 20 if self.get_map_bitsize() == 32 else 52
            x, y, region_idx = (
                np.array(x),
                np.array(y),
                np.array([idx >> rshift_counter for idx in region_idx]),
            )
            unique_region_idx = sorted(list(set(region_idx)))
            for i, rid in enumerate(unique_region_idx):
                rid_x = x[np.where(region_idx == rid)]
                rid_y = y[np.where(region_idx == rid)]
                scatter = ax.scatter(
                    rid_x,
                    rid_y,
                    # color=colors(i), s=2,
                    linewidths=1,
                    color=region_colors(i * 2),
                    edgecolors=None,
                    label=None,
                )
                region_scatter.append(scatter)
                region_data.append(
                    list(zip([int(x) for x in rid_x], [int(y) for y in rid_y]))
                )
                text = ax.text(
                    (min(rid_x) + max(rid_x)) // 2,
                    (min(rid_y) + max(rid_y)) // 2,
                    s=str(rid),
                    size="large",
                )
                region_text.append(text)
                if "REGION_ID" in default_hidden:
                    scatter.set_visible(False)
                    text.set_visible(False)

        # 각 데이터 그룹의 scatter plot 저장할 딕셔너리
        # 초기 scatter plot 생성
        scatter_plots = {}
        for i, (key, value) in enumerate(data.items()):
            if len(data[key]) and key != "REGION_ID":  # == len(value)
                x, y = zip(*value)  # value[:, 0], value[:, 1]
                scatter_plots[key] = ax.scatter(
                    x,
                    y,
                    color=colors(i),
                    s=2,
                    linewidths=1,
                    marker=None,
                    edgecolors=colors(i),  # alpha=alphas[i],
                    label=key,
                )
                if key in default_hidden:
                    scatter_plots[key].set_visible(False)

        traj_line_data = []
        traj_line_graph = []
        if self.num_of_trajectory > 1:
            # prepare trajectory line for position + type
            start = 0
            prev_traj_type = self.trajectory_type_list[start]
            for idx, traj_type in enumerate(self.trajectory_type_list):
                if prev_traj_type != traj_type:
                    traj_line_data.append(
                        traj_line(
                            start,
                            idx,
                            str(prev_traj_type),
                            [traj[0] for traj in trajectories[start:idx]],
                            [traj[1] for traj in trajectories[start:idx]],
                        )
                    )
                    prev_traj_type = traj_type
                    start = idx
            traj_line_data.append(
                traj_line(
                    start,
                    idx + 1,
                    str(prev_traj_type),
                    [traj[0] for traj in trajectories[start : idx + 1]],
                    [traj[1] for traj in trajectories[start : idx + 1]],
                )
            )

        # draw trajectories
        for idx, traj in enumerate(traj_line_data):
            (line,) = ax.plot([], [], **TRAJECTORY_SIMPLE_PLOT_TYPE, label="Trajectory")
            traj_line_graph.append(line)

        rectangle_list = []
        # draw obstacle icon
        # if self.metaObj is not None and len(self.metaObj.obstacle_list):
        obstacle_width = 100
        obstacle_height = 100
        if self.metaObj is not None:
            for item in self.metaObj.obstacle_list:
                obs = patches.Rectangle(
                    (
                        item.x * 40 - obstacle_width // 2,
                        item.y * 40 - obstacle_height // 2,
                    ),
                    obstacle_width,
                    obstacle_height,
                    edgecolor="blue",
                    facecolor="blue",
                )
                ax.add_patch(obs)  # , alpha = 1.0-item.score/100))
                rectangle_list.append(obs)

        # draw trajectory legend
        # legend_list = []
        # legend_label_list = []

        # legend_list.append(traj_line_graph[idx])
        # legend_label_list.append("trajectory")

        # ax.legend(
        #     legend_list,
        #     legend_label_list,
        #     bbox_to_anchor=(-0.2, 0.66, 0.3, 0.3),
        #     ncols=1,
        # )
        # ax.legend.remove()
        # legend = ax.legend(legend_list, legend_label_list, loc="best")
        # legend.remove()
        # ax.legend.set_visible(False)

        ax.axes.get_xaxis().set_visible(False)
        ax.axes.get_yaxis().set_visible(False)

        plt.tight_layout()
        plt.axis("off")
        if no_image_popup is False:
            plt.show()

        # for debug purpose, add text display window widget
        output_widget = widgets.Output(layout={"border": "1px solid black"})

        # 그래프 업데이트 함수
        def update_plot(step):
            global last_rc_x_pos, last_rc_y_pos, robot_icon_patch
            new_rc_x_pos = None
            new_rc_y_pos = None

            # for debug purpose, add text display sample code
            # with output_widget:
            #     print("update started....")

            # draw region
            if len(region_cell_fulldata):  # if region info exists
                if checkboxes["REGION_ID"].value:
                    for i, scatter in enumerate(region_scatter):
                        scatter.set_offsets(region_data[i])
                        scatter.set_visible(True)
                else:
                    for i, scatter in enumerate(region_scatter):
                        scatter.set_visible(False)
                for text in region_text:
                    text.set_visible(checkboxes["REGION_ID"].value)

            # draw scatter-type items (= all items except REGION_ID)
            for key, scatter in scatter_plots.items():
                if checkboxes[key].value:
                    scatter.set_offsets(data[key])  # 데이터 업데이트
                    # scatter.set_alpha(alphas[int(key[1:]) - 1])  # 투명도 설정
                    # scatter.set_sizes([sizes[int(key[1:]) - 1]] * len(data[key]))  # 크기 설정
                    scatter.set_visible(True)  # 표시
                else:
                    scatter.set_visible(False)  # 숨김

            # draw trajectories, if slider acts
            if isinstance(step, int):
                for idx, traj in enumerate(traj_line_data):
                    if step >= traj.end:
                        traj_line_graph[idx].set_data(traj.x, traj.y)
                    elif traj.start <= step < traj.end:
                        traj_line_graph[idx].set_data(
                            traj.x[: step - traj.start + 1],
                            traj.y[: step - traj.start + 1],
                        )
                        new_rc_x_pos = traj.x[step - traj.start]
                        new_rc_y_pos = traj.y[step - traj.start]
                    else:
                        traj_line_graph[idx].set_data([], [])

            fig.canvas.draw_idle()  # 그래프 업데이트

        # 체크박스 생성
        style = {"description_width": "initial"}
        checkboxes = {
            key: widgets.Checkbox(
                value=False if key in default_hidden else True,
                description=f"{key:<10}",
                disabled=(not len(data[key])),
                layout=Layout(width="20%", height="25px"),
                style=style,
            )
            for key in data.keys()
        }

        if self.metaObj is not None:
            checkboxes["obstacles"] = widgets.Checkbox(
                value=True,
                description="obstacles",
                disabled=(not len(self.metaObj.obstacle_list)),
                layout=Layout(width="20%", height="25px"),
                style=style,
            )
        # 이벤트 핸들러 등록
        for checkbox in checkboxes.values():
            checkbox.observe(update_plot, "value")

        # Slider 생성
        if self.num_of_trajectory > 1:
            slider = widgets.IntSlider(
                min=0,
                max=len(trajectories) - 1,
                step=1,
                value=len(trajectories) - 1,
                layout=widgets.Layout(width="60%"),
            )
        else:
            slider = widgets.IntSlider()

            # Slider와 업데이트 함수 연결
        widgets.interactive(update_plot, step=slider)

        # 위젯 표시
        # display(widgets.VBox([widgets.HBox(list(checkboxes.values())[:6]), slider]))

        if no_image_popup is False:
            display(
                widgets.VBox(
                    [
                        widgets.HBox(
                            list(checkboxes.values())[:6],
                            layout=Layout(width="90%", height="40px"),
                        ),
                        widgets.HBox(
                            list(checkboxes.values())[6:12],
                            layout=Layout(width="90%", height="40px"),
                        ),
                        widgets.HBox(
                            list(checkboxes.values())[12:18],
                            layout=Layout(width="90%", height="40px"),
                        ),
                        widgets.HBox(
                            list(checkboxes.values())[18:24],
                            layout=Layout(width="90%", height="40px"),
                        ),
                        widgets.HBox(
                            list(checkboxes.values())[24:],
                            layout=Layout(width="90%", height="40px"),
                        ),
                        slider,
                        output_widget,
                    ],
                    layout=Layout(width="90%"),
                )
            )

        # if no_image_popup and (filename is not None):
        #     return
        if filename is not None:
            plt.savefig(filename, bbox_inches="tight", pad_inches=0)


# Example usage:
# online_map = OnlineMap()
# online_map.map_size = MAP_SIZE_1D_MAX
# online_map.cell_data[10][20] |= OnlineCellData.ONLINE_CELL_BIT_LIDAR_WALL
# print(online_map.cell_data[10][20])
