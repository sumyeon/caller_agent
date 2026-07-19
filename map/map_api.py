import numpy as np
import datetime
import map.onlinemap as onlinemap
import map.map_utils as utils
from datetime import timezone

# 1.1.0  changed "2025-08-21"   circle_count_v2 added, detech_flinch added,
#        measure_psd_traj_overlap_ratio excluded some LINDAR_WALL PSD effects

# 1.4.0 changed "2025-10-23"
#       Circular path logic upgrade       : magic number 2 => 1
#            to keep lower-version compatibility, new key "circle_count_one" for the new logic is added
#
#       Coverage logic upgrade            : refine coverage using target area
#       Straight line ratio logic upgrade : distance based => cosine similarity based
#            to keep lower-version compatibility, new key "linear_distance_pct_v2", "linear_steps_pct_v2" are added
#
#       Stop near-dangerous logic add     :  new key "stop_near_dangerous" is added

# 1.5.0 changed "2026-02-03"
#       Success & Fail count logic update : When only mopping is done, area count is now based on mopping area data instead of vacuum area data
#       cleaning_method logic add           : new key "cleaning_method" is added
#       success_mop_area logic add          : new key "success_mop_area" is added
#       fromtimestamp                       : specify the timezoen info.

MAP_DIAGNOSIS_API_VERSION = "1.5.0"


class MapApi:
    def __init__(self):
        pass

    def __del__(self):
        pass

    @classmethod
    def categorize_map_errorcode(cls, error_code):
        # For the later use, 'None' should be replaced by '-1'.
        # for compatibility with lower version, let's keep 'None' too.
        if error_code in ["None", "-1", "1081"]:
            return "SUCCESS"
        elif error_code in ["946"]:
            return "CANCEL"
        else:
            return "UNKNOWN"

    @staticmethod
    def _success_area_count(meta):
        "Success area count (behavior-preserving extraction of the original nested ternary)."
        if meta.selectedAreaCount is None:
            return -1
        if (meta.cleanMethod != "CleaningMethod_Mop" and meta.successArea is None) or (
            meta.cleanMethod == "CleaningMethod_Mop" and meta.successMopArea is None
        ):
            return 0
        if meta.cleanMethod != "CleaningMethod_Mop":
            return len(meta.successArea)
        return len(meta.successMopArea)

    @staticmethod
    def _fail_area_count(meta):
        "Fail area count (behavior-preserving extraction of the original nested ternary)."
        if meta.selectedAreaCount is None:
            return -1
        if meta.cleanMethod != "CleaningMethod_Mop":
            return 0 if meta.failArea is None else len(meta.failArea)
        return 0 if meta.failMopArea is None else len(meta.failMopArea)

    @classmethod
    def extract_raw_features(cls, mapobject):
        """
        extract raw features from OnlineMap Object,
        and return features as dictionary object
        """

        features = dict()

        # features['di'] =  mapobject.di  # di does not exist in map-files
        features["driving_pattern"] = (
            ""
            if mapobject.metaObj.drivingPattern is None
            else mapobject.metaObj.drivingPattern
        )

        # NOTE: start_time, end_time is UTC time
        # It will be fixed later by some place before DB insert.
        features["timezone"] = mapobject.metaObj.timezone
        features["time_offset"] = mapobject.metaObj.startTimeOffset

        start_time_utc = datetime.datetime.fromtimestamp(
            (
                mapobject.start_time
                if (
                    mapobject.start_time and mapobject.start_time > 1700000000
                )  # datetime.datetime.fromtimestamp(1700000000) == datetime.datetime(2023, 11, 15, 7, 13, 20)
                else mapobject.metaObj.startTime
            ),
            tz=timezone.utc,
        )

        end_time_utc = (
            datetime.datetime.fromtimestamp(mapobject.metaObj.endTime, tz=timezone.utc)
            if (mapobject.metaObj.endTime and mapobject.metaObj.endTime > 1700000000)
            else np.datetime64("NaT")
        )

        features["start_time"] = start_time_utc + datetime.timedelta(
            seconds=int(features["time_offset"])
        )
        features["end_time"] = (
            end_time_utc + datetime.timedelta(seconds=int(features["time_offset"]))
            if isinstance(end_time_utc, datetime.datetime)
            else end_time_utc
        )

        features["total_area_count"] = (
            -1
            if mapobject.metaObj.selectedAreaCount is None
            else mapobject.metaObj.selectedAreaCount.split("/")[1]
        )

        features["selected_area_count"] = (
            -1
            if mapobject.metaObj.selectedAreaCount is None
            else int(mapobject.metaObj.selectedAreaCount.split("/")[0])
        )

        features["success_area"] = (
            []
            if mapobject.metaObj.successArea is None
            else mapobject.metaObj.successArea
        )
        features["success_mop_area"] = (
            []
            if mapobject.metaObj.successMopArea is None
            else mapobject.metaObj.successMopArea
        )
        features["cleaning_method"] = (
            "NA"
            if mapobject.metaObj.cleanMethod is None
            else mapobject.metaObj.cleanMethod
        )
        features["fail_area"] = (
            [] if mapobject.metaObj.failArea is None else mapobject.metaObj.failArea
        )
        features["fail_mop_area"] = (
            []
            if mapobject.metaObj.failMopArea is None
            else mapobject.metaObj.failMopArea
        )
        features["success_area_count"] = cls._success_area_count(mapobject.metaObj)
        features["fail_area_count"] = cls._fail_area_count(mapobject.metaObj)

        # NOTE: start_time_utc is local time (by mistake). It will be fixed later by some place before DB insert.
        features["start_time_utc"] = start_time_utc

        features["elapsed_clean_time"] = (
            -1 if mapobject.elapsed_clean_time is None else mapobject.elapsed_clean_time
        )
        features["expected_clean_time"] = (
            -1
            if (mapobject.expected_clean_complete_time is None)
            or (mapobject.expected_clean_complete_time < 0)
            or (mapobject.expected_clean_complete_time > 240)
            else mapobject.expected_clean_complete_time
        )
        features["dry_cleaned_cell"] = (
            -1 if mapobject.dry_cleaned_cell is None else mapobject.dry_cleaned_cell
        )
        features["cleaned_square_meter"] = (
            -1
            if mapobject.dry_cleaned_square_meter is None
            else mapobject.dry_cleaned_square_meter
        )

        features["num_of_trajectory"] = mapobject.num_of_trajectory
        features["micom_mode"] = (
            -1 if mapobject.micom_mode is None else mapobject.micom_mode
        )
        features["online_map_version"] = (
            -1 if mapobject.online_map_version is None else mapobject.online_map_version
        )
        features["vision_version"] = (
            -1
            if mapobject.metaObj.visionVersion is None
            else mapobject.metaObj.visionVersion
        )

        result_code = mapobject.metaObj.error.split("_")[
            1
        ]  # "ErrorCode_1" => "1", "ErrorCode_None" => "None"
        features["result_code"] = -1 if result_code == "None" else result_code

        features["result_category"] = cls.categorize_map_errorcode(
            features["result_code"]
        )

        features["history_type"] =  "None"  if mapobject.metaObj.tmpHistoryType is None  else mapobject.metaObj.tmpHistoryType

        features["carpetcleanoption"] = "None" if mapobject.metaObj.mopCarpetCleanOption is None  else mapobject.metaObj.mopCarpetCleanOption

        features["num_carpet"] = len(mapobject.metaObj.carpet_list)
        features["num_climbzone"] = len(mapobject.metaObj.climbzone_list)

        return features

    @classmethod
    def extract_analysis_summary(cls, mapobject):
        """
        extract analytic features from OnlineMap Object,
        and return features as dictionary object
        """
        features = {}

        # raw_circle_count : all number of circles happened including near, same, valid circles
        # circle_count     : unique number of circles only including valid (not around map object but obstacles)
        circular_cellpoint_minfreq_1_list, circular_cellpoint_minfreq_2_list = (
            utils.find_circular_trajectory(mapobject, celltype_filter=True)
        )
        features["circle_count_one"] = len(circular_cellpoint_minfreq_1_list)
        features["circle_count"] = len(circular_cellpoint_minfreq_2_list)

        linear_distance_ratio, linear_steps_ratio = (
            utils.measure_linear_trajectory_ratios(mapobject)
        )
        features["linear_distance_pct"] = float(linear_distance_ratio * 100)
        features["linear_steps_pct"] = float(linear_steps_ratio * 100)

        straight_distance_ratio, straight_steps_ratio = (
            utils.measure_cossimilarity_linear_trajectory_ratios(
                mapobject, cos_threshold=0.999, linear_traj_min_distance=1000
            )
        )
        features["linear_distance_pct_v2"] = float(straight_distance_ratio * 100)
        features["linear_steps_pct_v2"] = float(straight_steps_ratio * 100)

        refined_overlap_ratio, overlap_ratio = utils.measure_psd_traj_overlap_ratio(
            mapobject
        )
        features["psd_traj_overlap_pct"] = float(refined_overlap_ratio * 100)
        features["psd_traj_overlap_pct_old"] = float(overlap_ratio * 100)

        # to avoid json parsing errors due to np.int32 type values, covert int-type values to python int
        duped_traj, num_cells_on_traj = utils.get_duplicated_trajectories(mapobject)
        features["duped_cell_count"] = len(duped_traj)
        features["duped_cell_ratio"] = (
            0.0
            if num_cells_on_traj == 0
            else float(len(duped_traj) / num_cells_on_traj)
        )

        features["mastermap_usage_flag"] = utils.is_using_mastermap(mapobject)

        features["traj_deviation"] = float(utils.cal_trajectory_deviation(mapobject))
        features["last_traj_deviation"] = float(
            utils.cal_last_trajectory_deviation(mapobject)
        )

        detected_flinches, flinch_cell = utils.detect_flinch(mapobject)
        features["flinch_count"] = len(detected_flinches)
        features["flinch_cell_count"] = len(flinch_cell)

        total_coverage, region_coverage_list = utils.measure_coverage(mapobject)
        features["raw_trajectory_coverage_ratio"] = float(total_coverage)
        features["trajectory_coverage_ratio"] = min(
            100.0, total_coverage
        )  # make max coverage ratio to be 100.0%
        features["trajectory_region_coverage_ratio"] = region_coverage_list

        features["stop_near_dangerous"] = utils.detect_stop_near_dangerous(mapobject)

        slip_cell_ratio, num_of_slip_cells = utils.measure_slip_cells_ratio(mapobject)
        features["slip_cell_pct"] = float(slip_cell_ratio * 100)
        features["slip_cell_count"] = num_of_slip_cells

        features["diagnosis_version"] = MAP_DIAGNOSIS_API_VERSION

        return features

    @classmethod
    def extract_map_info_simple(cls, file_uri):
        """
        S3 파일 URL에서 di, year, month, day, id, map번호를 추출합니다.
        접두사 제거 없이 URL의 구성 패턴을 활용합니다.
        Args:
            file_uri (str): S3 파일의 전체 URL (예: "s3://.../di=.../map_123.map")
        Returns:
            dict: 추출된 정보가 담긴 딕셔너리. 추출 실패 시 해당 키는 포함되지 않음.
        """
        extracted_info = {}
        # URL을 '/' 기준으로 분리합니다.
        # 's3:'나 빈 문자열 등 불필요한 부분은 자동으로 걸러집니다.
        parts = file_uri.split("/")
        for part in parts:
            if "=" in part:
                # '키=값' 형태의 부분 처리
                key, value = part.split("=", 1)
                extracted_info[key] = value
            elif part.startswith("map_") and part.endswith(".map"):
                # 'map_번호.map' 형태의 파일명 처리
                # 'map_'와 '.map'을 제거하여 번호만 추출
                map_number = part.replace("map_", "").replace(".map", "")
                extracted_info["map_number"] = map_number
        # 추출된 정보 중 숫자로 변환 가능한 것은 변환
        for key in ["year", "month", "day"]:
            if key in extracted_info:
                try:
                    extracted_info[key] = int(extracted_info[key])
                except ValueError:
                    # 숫자로 변환 실패 시 (예: 'year=abc' 같은 경우)
                    pass  # 또는 오류 로깅
        return extracted_info

    # # 예시 파일 URL
    # file_url = "s3://prd-kr-dxqx-rv/data/map/di=00000670-1235-c4e0-3c5d-aa775cdd58b6/year=2025/month=7/day=13/id=4e35a6db-5239-45f7-970e-ddd1947b3a5c/map_1752421341.map"
    # # 함수 실행
    # extracted_data = extract_map_info_simple(file_url)
    # # 결과 출력
    # print("추출된 정보:")
    # for key, value in extracted_data.items():
    #     print(f"  {key}: {value}")
    # print(f"\nDevice ID (di): {extracted_data.get('di')}")
    # print(f"Year: {extracted_data.get('year')}")
    # print(f"Map Number: {extracted_data.get('map_number')}")

    @classmethod
    def extract_di(cls, file_url):
        """
        extract di value from file URL string
        """
        print(file_url)
        print(file_url)
        print(file_url)
        print(file_url)
        print(file_url)
        print(file_url)
        file_url = "s3://prd-kr-dxqx-rv/data/map/di=00000670-1235-c4e0-3c5d-aa775cdd58b6/year=2025/month=7/day=13/id=4e35a6db-5239-45f7-970e-ddd1947b3a5c/map_1752421341.map"

        # m = re.search(r"[\w.\/]?/year=(?P<year>\d{4})/month=(?P<month>\d{1,2})/day=(?P<day>\d{1,2})/di=(?P<di>[\w\d\-]+)/id=(?P<id>[\d\w\-]+)", parent_dir)
        # (year,month,day,di,id) = m.groups()
        # return di
        return "XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX"

    @classmethod
    def convert_format_for_json(cls, original_dict):
        """
        convert dictionary value format for json convert
        """
        new_dict = dict()
        for key, val in original_dict.items():
            if isinstance(val, datetime.datetime):
                new_dict[key] = val.strftime("%Y-%m-%d %H:%M:%S")
            else:
                new_dict[key] = val

        return new_dict

    @classmethod
    def extract_features(cls, file_url):
        """
        extract features

        """

        mapobject = onlinemap.OnlineMap.fromfile(file_url)
        mapobject.readmeta()

        features = cls.extract_raw_features(mapobject)
        anal_summary = cls.extract_analysis_summary(mapobject)
        features["map_diagnosis"] = anal_summary
        features["map_url"] = file_url
        # features['di'] = cls.extract_di(file_url)
        features["di"] = cls.extract_map_info_simple(file_url).get("di")

        features["diagnosis_version"] = MAP_DIAGNOSIS_API_VERSION

        features_for_json = cls.convert_format_for_json(features)
        # print(features_for_json)
        # features_json_string = json.dumps(features_for_json, indent=4)  # dict => json

        return features_for_json

    @classmethod
    def determine_status_by_map(cls, feature_dict):

        pass
