"""
test_curl_trajectory.py : ファイル冒頭の PATH = [x, y, z, l] で指定した巻き込み掘削を、1回だけ実機で動かす

使い方:
    1. 下の PATH を書き換える (backenv 座標。val_grpo の start(backenv) と同じ座標)
    2. python test_curl_trajectory.py
    3. 表示された内容を確認して y で実行
"""
import faulthandler
faulthandler.enable()

import gymnasium as gym
import pickle
import numpy as np
import time
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime

##実験装置を動かすための処理########################
from bullenvs import *
from common import *

from common.robot_actions2 import RobotActions
from common.astra2_functions import Astra2Functions
####################################################

## ここを書き換える ################################
PATH = [-6.0, -3.0, 0.0, 2.64]   # [x, y, z, l] : 始点x, 始点y, 刃先高さz, 巻き込みまでの直線長さl (backenv座標 [m])
####################################################

END_XY = (-6.0, -8.0)       # 終点(機体位置)。backenv と同じ
FRAME_SHIFT = (2.0, 3.0)    # backenv 座標 → 実機 (hoeenv) 座標。val_grpo.py と同じ値
PITCH_S = -20                 # 直線掘削中のピッチ
OPENING_ANGLE_DEG = 55.0    # PITCH_S のときに開口部が地面となす角
CURL_R = 1.3                # backenv の Curl_R
CURL_ANGLE_DEG = 90.0       # backenv の Curl_angle_deg
N_CURL = 10                 # 巻き込み円弧の分割数
DRY_RUN = False             # True: 刃先を DRY_RUN_Z [m] 浮かせて空中で動かす
DRY_RUN_Z = 3.0
SHOW_DEM = True             # 掘削前後の地形を表示する (ウィンドウを閉じると次へ進む)
SAVE_PATH = f"./dem_data/data_curl_{datetime.now():%Y%m%d_%H%M%S}.pkl"


def make_path(p):
    """[x, y, z, l] (backenv座標) -> 実機に送る path, l_c, L"""
    xs, ys, z, l_c = p
    xe, ye = END_XY
    L = float(np.hypot(xe - xs, ye - ys))
    if L < 1e-6:
        raise ValueError("始点と終点が同じです")
    if not (0.0 <= l_c <= L):
        raise ValueError(f"l は 0 ~ {L:.2f} (経路長) の範囲で指定してください")
    dx, dy = FRAME_SHIFT
    path_robot = [xs + dx, xe + dx, ys + dy, ye + dy, z, 0, l_c / L]
    return path_robot, l_c, L


def show_dem(obs, title=""):
    matplotlib.use('TkAgg')
    plt.imshow(np.squeeze(obs), origin="lower")
    plt.title(title)
    plt.colorbar()
    plt.show()


if __name__ == '__main__':

    path, l_c, L = make_path(PATH)   # 実機を動かす前に PATH の値をチェック

    ##実験装置を動かすための処理########################
    sensor_class = Astra2Functions()
    robot_actions = RobotActions(sensor_class)
    simulator_env = gym.make('hoeenv-taniguchi')
    env = gym.make('experiment', kwargs={'simulator_env': simulator_env, 'robot_actions': robot_actions})
    ####################################################

    robot_actions.disable_tcp()
    robot_actions.safe_reset()

    # 掘削前の地形
    expanded_state = env.update_state()
    obs_before = simulator_env.unwrapped.state2obs_dem(state=expanded_state)
    print(f"掘削前 sum:{np.sum(obs_before) * 0.2 * 0.2}")
    if SHOW_DEM:
        show_dem(obs_before, "before")

    # 実行前に軌道の概要を表示して確認
    pitch_e = PITCH_S + OPENING_ANGLE_DEG
    phi = np.radians(min(CURL_ANGLE_DEG, 90.0))
    advance = min(CURL_R * np.sin(phi), L - l_c)
    rise = CURL_R * (1 - np.cos(phi))
    print(f"PATH (backenv) : start=({PATH[0]:.2f}, {PATH[1]:.2f}) end={END_XY} z={PATH[2]:.2f} l={l_c:.2f}")
    print(f"実機 (hoeenv)  : start=({path[0]:.2f}, {path[2]:.2f}) end=({path[1]:.2f}, {path[3]:.2f})")
    print(f"L={L:.2f}  巻き込み: 前進 {advance:.2f} m, 上昇 {rise:.2f} m, pitch {PITCH_S} -> {pitch_e:.1f}")
    if DRY_RUN:
        print(f"*** DRY_RUN: 刃先を {DRY_RUN_Z} m 持ち上げて空中で動かします ***")

    obs_after = None
    try:
        if input("実行しますか? [y/N]: ").strip().lower() == "y":
            res = robot_actions.curl_excavation(
                path=path, l_c=l_c, pitch_s=PITCH_S, opening_angle_deg=OPENING_ANGLE_DEG,
                curl_R=CURL_R, curl_angle_deg=CURL_ANGLE_DEG, n_curl=N_CURL,
                z_offset=DRY_RUN_Z if DRY_RUN else 0.0)
            if res is None:
                print("掘削動作に失敗しました")
            else:
                robot_actions.safe_reset_shovel()
                time.sleep(2)

                # 掘削後の地形
                expanded_state = env.update_state()
                obs_after = simulator_env.unwrapped.state2obs_dem(state=expanded_state)
                print(f"掘削後 sum:{np.sum(obs_after) * 0.2 * 0.2}")
                if SHOW_DEM:
                    show_dem(obs_after, f"after  l={l_c:.2f}")
                    show_dem(np.squeeze(obs_after) - np.squeeze(obs_before), "after - before")
        else:
            print("実行しませんでした")

    except KeyboardInterrupt:
        print("\n中断しました。アームを停止します。")
        robot_actions.arm_api.set_state(4)

    finally:
        try:
            robot_actions.arm_api.set_tcp_offset([0, 0, 0, 0, 0, 0])   # 刃先TCPを残さない
        except Exception:
            pass
        data = {
            "PATH_backenv": PATH,       # [x, y, z, l]
            "path_robot": path,         # [xs, xe, ys, ye, z, tilt, s] (実機座標)
            "l_c": l_c,
            "pitch": [PITCH_S, pitch_e],
            "obs_before": obs_before,
            "obs_after": obs_after,
            "dry_run": DRY_RUN,
        }
        with open(SAVE_PATH, 'wb') as f:
            pickle.dump(data, f)
        print(f"{SAVE_PATH} に保存しました")