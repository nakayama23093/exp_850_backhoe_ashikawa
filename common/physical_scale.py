LEGACY_DENOMINATOR = 36.8
PILE_SCOOPS = 3
REAL_DENOMINATOR = LEGACY_DENOMINATOR / PILE_SCOOPS ** (1 / 3)
REAL_SCALE = 1.0 / REAL_DENOMINATOR
OLD_TO_NEW_SIM_LENGTH = REAL_DENOMINATOR / LEGACY_DENOMINATOR  # 同一物体を使う場合のみ
SIM_M_PER_PHYSICAL_MM = REAL_DENOMINATOR / 1000.0

# 新しい掘削バケット。容量は確定値、長さとTCP位置は実測して入力 [mm]。
BUCKET_VOLUME_SIM_M3 = 1.0
BUCKET_WIDTH_MM = None       # 掘削方向に直交する有効幅
BUCKET_TICK_MM = None        # モデル上の進行方向厚み
BUCKET_HEIGHT_MM = None      # バケットの有効高さ
BUCKET_BLADE_OFFSET_MM = None  # ヘッド原点から刃先までの (X, Y, Z)
BUCKET_WRIST_OFFSET_MM = None  # ヘッド原点から巻き込み中心までの (X, Y, Z)
BUCKET_PROFILE_ID = None      # 新バケットの形状・取付校正を識別する文字列

def bucket_tcp_offsets_mm():
    if BUCKET_BLADE_OFFSET_MM is None or BUCKET_WRIST_OFFSET_MM is None:
        raise ValueError("新バケットの刃先・手首の実測オフセットを入力してください")
    if len(BUCKET_BLADE_OFFSET_MM) != 3 or len(BUCKET_WRIST_OFFSET_MM) != 3:
        raise ValueError("バケットTCPオフセットは (X, Y, Z) の3成分が必要です")
    return BUCKET_BLADE_OFFSET_MM, BUCKET_WRIST_OFFSET_MM

def bucket_sim_params():
    dimensions = (BUCKET_WIDTH_MM, BUCKET_TICK_MM, BUCKET_HEIGHT_MM)
    if any(value is None or value <= 0 for value in dimensions):
        raise ValueError("新バケットの有効幅・モデル厚み・高さを実測してください")
    blade, wrist = bucket_tcp_offsets_mm()
    return {
        "B_width": BUCKET_WIDTH_MM * SIM_M_PER_PHYSICAL_MM,
        "B_tick": BUCKET_TICK_MM * SIM_M_PER_PHYSICAL_MM,
        "B_height": BUCKET_HEIGHT_MM * SIM_M_PER_PHYSICAL_MM,
        "Bucket_volume": BUCKET_VOLUME_SIM_M3,
        # 現行コードの符号規約: 旧値 blade=(-25,0,-155.63),
        # wrist=(0,0,-120.63) なら沿道=-25 mm、鉛直=+35 mm。
        "bucket_wrist_offset_along_path":
            -(wrist[0] - blade[0]) * SIM_M_PER_PHYSICAL_MM,
        "bucket_wrist_offset_z":
            (wrist[2] - blade[2]) * SIM_M_PER_PHYSICAL_MM,
    }

# 山の中心とカメラ画像中心が実機座標系のどこにあるかを校正後に設定 [mm]。
PILE_CENTER_ARM_X_MM = None
PILE_CENTER_ARM_Y_MM = None
CAMERA_CENTER_ARM_X_MM = None
CAMERA_CENTER_ARM_Y_MM = None
CAMERA_CALIBRATION_ID = None  # 光学校正とカメラ設置を識別する文字列を設定

# 仮の測定領域。画面の有効画素と掘削経路を確認して確定する。
MEASURE_BOUNDS_SIM_M = (-9.0, 1.0, -7.8, 3.0)