"""
test_fixed_dig.py : 環境をリセットして砂山を置き直し、固定の経路で1回だけ掘って掘削量を測る

最初の1ステップでできるだけ多く掘れる掘削軌道を探すための実験用。
val_grpo_inoue_ver2.py から、学習済みモデルの読み込みと方策による行動決定を除いたもの。

使い方:
    1. 下の「ここを書き換える」を設定する (座標はすべて実機 (hoeenv) の座標 [m])
    2. python test_fixed_dig.py
    3. 表示された内容を確認して y で実行
結果は dig_results.csv に1試行1行で追記し、掘削前後の地形は dem_data/dig_日時.npz に保存する。
"""
import faulthandler
faulthandler.enable()

import csv
import math
import os
import time
from datetime import datetime

import gymnasium as gym
import numpy as np

##実験装置を動かすための処理########################
from bullenvs import *
from common import *

from common.robot_actions2 import RobotActions
from common.astra2_functions import Astra2Functions
from bullenvs.hoeenv_exp_taniguchi.bullenv_config import Config
####################################################

## ここを書き換える ################################
PATH = [-4.0, -4.0, 0.0, -5.0, 0.0]  # [xs, xe, ys, ye, z] 始点→終点、刃先高さ z。10/29 に curl で 1.41 掘れた経路と同じ
MODE = "inoue_arc"       # "inoue_arc" / "curl" (curl_excavation) / auto_scoop_excavation_back の mode ("inoue", "level_scoop" など)
SCOOP_START_LEN = 2.64   # 始点から巻き込み(円弧)を始めるまでの距離 [m]。None にすると測定した地形から決める
PITCH_S = -35.5          # 掘削中のバケットの角度。-35.5: 開口面が垂直、0: 底板が水平
PITCH_E = 55             # 巻き込み後の角度。55: 開口面がほぼ水平
ARC_RADIUS = 2.0         # 円弧の半径 [m] (mode="curl" では curl_R として使う)
ARC_CUT_VOLUME = 1.2     # SCOOP_START_LEN=None のとき: 切削量がこの値 [m^3] に達する地点から円弧に入る
ARC_BACK_OFF = 0.3       # SCOOP_START_LEN=None のとき: 砂山に当たる地点のどれだけ手前から掘り始めるか [m]
SPEED_LINE = 20          # 直線部(水平切削)の速さ [mm/s]。inoue_arc の従来値は 20、10/29 の curl の試験は 60
SPEED_CURL = 30          # 巻き込み(円弧)の速さ [mm/s]。inoue_arc の従来値は 30、10/29 の curl の試験は 100

PILE_POSITION = (0, 0)   # 砂山の位置
N_TRIALS = 1             # 同じ設定で何回繰り返すか (毎回砂をならして砂山を置き直す)
TEST_LIFT = 0.0          # >0 で軌道全体をこの高さ [m] だけ持ち上げ、空中で動かす (5.0 で約136mm)
NOTE = ""                # dig_results.csv に残すメモ
####################################################

MODES = ["inoue_arc", "curl", "inoue", "level_scoop", "level", "tamura"]
RESULT_CSV = "dig_results.csv"
OBS_CROP_I, OBS_CROP_J = [135, 175], [150, 190]   # val_grpo_inoue_ver2.py と同じ観測窓 (x: -8〜0, y: -5〜3)
WIDE = (slice(140, 200), slice(125, 185))         # 掘削量を測る広い範囲 (x: -10〜2, y: -7〜5)。窓の外へ押し出した土も数える
WINDOW = (slice(OBS_CROP_J[0], OBS_CROP_J[1]), slice(OBS_CROP_I[0], OBS_CROP_I[1]))
CSV_HEADER = ["time", "mode", "xs", "xe", "ys", "ye", "z", "scoop_start_len", "pitch_s", "pitch_e", "arc_radius",
              "speed_line", "speed_curl", "pile_position", "test_lift", "removed_wide", "removed_window", "cut", "dropped",
              "peak_before", "peak_after", "dig_time", "note"]


def plan_arc_path(path, state, params, cut_volume_target, back_off, radius):
    """測定地形(state)を経路に沿って調べ、掘削開始点と円弧の開始距離を決める(val_grpo_inoue_ver2.py と同じ考え方)。
    経路上の切削量を積算し、cut_volume_target に達する地点から円弧に入る(達しなければ砂山を抜ける地点から)。
    戻り値は (始点を砂山の手前へ移したpath, 新しい始点から円弧開始までの距離)。経路が地形に当たらなければ None。"""
    Md, B_width = params['Md'], params['B_width']
    MOx, MOy = params['MOx'], params['MOy']
    xs, xe, ys, ye, z = path[0], path[1], path[2], path[3], path[4]

    length = math.hypot(xe - xs, ye - ys)
    ux, uy = (xe - xs) / length, (ye - ys) / length  # 経路方向の単位ベクトル
    n_width = int(round(B_width / Md))               # バケット幅のセル数

    cut_volume = 0.0
    first_touch, last_touch, reached = None, None, None
    for k in range(int(length / Md) + 1):
        dist = k * Md
        # 経路に直交する方向へバケット幅ぶん地形を見て、刃先より上にある土の平均高さを求める
        excess = 0.0
        for w in range(n_width):
            offset = (w - (n_width - 1) / 2) * Md
            i = int(round((xs + ux * dist - uy * offset + MOx) / Md))
            j = int(round((ys + uy * dist + ux * offset + MOy) / Md))
            excess += max(float(state[j, i]) - z, 0.0) / n_width
        cut_volume += excess * Md * B_width

        if excess > 0.05:  # 約1.4mm。地面付近のセンサーノイズを接触と判定しないため
            if first_touch is None:
                first_touch = dist
            last_touch = dist
        if reached is None and cut_volume >= cut_volume_target:
            reached = dist

    if first_touch is None:
        return None

    start = max(first_touch - back_off, 0.0)
    arc_at = reached if reached is not None else last_touch
    arc_at = min(arc_at, length - radius)  # 円弧の終点が経路の終点を越えないようにする
    scoop_start_len = max(arc_at - start, Md)

    new_path = list(path)
    new_path[0], new_path[2] = xs + ux * start, ys + uy * start
    return new_path, scoop_start_len


def compare(before, after, Md):
    """掘削前後の地形から、減った量(=取れた量)、削られた量、落ちて積もった量を求める [m^3]"""
    diff = after - before
    return dict(
        removed=float(-diff.sum() * Md * Md),
        cut=float(np.clip(-diff, 0, None).sum() * Md * Md),
        dropped=float(np.clip(diff, 0, None).sum() * Md * Md),
    )


def dig(robot_actions, path, scoop_start_len):
    """設定した MODE で1回掘る。失敗したら False を返す。
    SPEED_LINE / SPEED_CURL が効くのは mode="inoue_arc" と "curl" だけ(他の mode は関数内の固定値)。"""
    if MODE == "curl":
        res = robot_actions.curl_excavation(path=path, l_c=scoop_start_len, pitch_s=PITCH_S,
                                            opening_angle_deg=PITCH_E - PITCH_S, curl_R=ARC_RADIUS,
                                            speed_line=SPEED_LINE, speed_curl=SPEED_CURL)
        return res is not None
    robot_actions.auto_scoop_excavation_back(path=path, scoop_start_len=scoop_start_len,
                                             pitch_s=PITCH_S, pitch_e=PITCH_E, mode=MODE, arc_radius=ARC_RADIUS,
                                             cut_speed=SPEED_LINE, arc_speed=SPEED_CURL)
    return True


def save_result(row, before, after, exec_path):
    """結果を dig_results.csv に追記し、掘削前後の地形(広い範囲)を npz に保存する"""
    new_file = not os.path.exists(RESULT_CSV)
    with open(RESULT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(CSV_HEADER)
        writer.writerow([row[k] for k in CSV_HEADER])
    os.makedirs("./dem_data", exist_ok=True)
    npz_path = f"./dem_data/dig_{row['time']}.npz"
    np.savez(npz_path, before=before, after=after, exec_path=np.asarray(exec_path, dtype=float),
             wide_ij=np.array([WIDE[0].start, WIDE[0].stop, WIDE[1].start, WIDE[1].stop]),
             settings=np.array(str({k: row[k] for k in CSV_HEADER})))
    return npz_path


if __name__ == '__main__':

    if MODE not in MODES:
        raise ValueError(f"MODE は {MODES} のどれかにしてください: {MODE}")

    ##実験装置を動かすための処理########################
    sensor_class = Astra2Functions()  # カメラ起動
    robot_actions = RobotActions(sensor_class)  # xArmに接続

    simulator_env = Config(task='cut')
    simulator_env.params['obs_crop_i'] = OBS_CROP_I
    simulator_env.params['obs_crop_j'] = OBS_CROP_J
    env = gym.make('experiment', kwargs={'simulator_env': simulator_env, 'robot_actions': robot_actions})
    base_env = simulator_env.unwrapped
    Md = base_env.params['Md']
    ####################################################

    xs, xe, ys, ye, z = PATH
    print("=" * 80)
    print(f"経路: ({xs:.2f}, {ys:.2f}) → ({xe:.2f}, {ye:.2f})  z={z:.2f}  長さ {math.hypot(xe - xs, ye - ys):.2f} m")
    print(f"mode={MODE}  pitch {PITCH_S} → {PITCH_E}  円弧の半径 {ARC_RADIUS}  速さ 直線 {SPEED_LINE} / 巻き込み {SPEED_CURL} mm/s  "
          f"巻き込み開始 {'地形から決める' if SCOOP_START_LEN is None else f'始点から {SCOOP_START_LEN} m'}")
    print(f"砂山 {PILE_POSITION}  試行回数 {N_TRIALS}" + (f"  *** 空中で動作確認 (TEST_LIFT={TEST_LIFT}) ***" if TEST_LIFT > 0 else ""))
    print("=" * 80)
    if input("実行しますか? [y/N]: ").strip().lower() != "y":
        print("実行しませんでした")
        raise SystemExit

    robot_actions.disable_tcp()
    robot_actions.safe_reset()

    try:
        for trial in range(N_TRIALS):
            print(f"\n========== 試行 {trial + 1}/{N_TRIALS} ==========")
            # 砂をならして砂山を置き直す
            env.reset(options={'pile_position': PILE_POSITION})
            state_before = np.asarray(env.unwrapped.update_state(), dtype=np.float32)

            exec_path, scoop_start_len = list(PATH) + [0], SCOOP_START_LEN
            if SCOOP_START_LEN is None:
                plan = plan_arc_path(exec_path, state_before, base_env.params, ARC_CUT_VOLUME, ARC_BACK_OFF, ARC_RADIUS)
                if plan is None:
                    print("経路が地形に当たりません。PATH を見直してください")
                    break
                exec_path, scoop_start_len = plan
                print(f"  地形から決めた掘削開始 (x={exec_path[0]:.2f}, y={exec_path[2]:.2f})  "
                      f"そこから {scoop_start_len:.2f} 進んで巻き込みへ")
            exec_path[4] += TEST_LIFT  # 空中での動作確認用に軌道全体を持ち上げる

            t0 = time.time()
            if not dig(robot_actions, exec_path, scoop_start_len):
                print("掘削動作に失敗しました")
                break
            dig_time = time.time() - t0
            robot_actions.safe_reset_shovel()  # 掬った土をサンドプールへ捨てて待機位置へ
            time.sleep(2)
            state_after = np.asarray(env.unwrapped.update_state(), dtype=np.float32)

            wide = compare(state_before[WIDE], state_after[WIDE], Md)
            window = compare(state_before[WINDOW], state_after[WINDOW], Md)
            row = dict(
                time=f"{datetime.now():%Y%m%d_%H%M%S}", mode=MODE,
                xs=round(exec_path[0], 3), xe=round(exec_path[1], 3), ys=round(exec_path[2], 3), ye=round(exec_path[3], 3),
                z=round(exec_path[4], 3), scoop_start_len=round(scoop_start_len, 3), pitch_s=PITCH_S, pitch_e=PITCH_E,
                arc_radius=ARC_RADIUS, speed_line=SPEED_LINE, speed_curl=SPEED_CURL,
                pile_position=str(PILE_POSITION), test_lift=TEST_LIFT,
                removed_wide=round(wide["removed"], 3), removed_window=round(window["removed"], 3),
                cut=round(wide["cut"], 3), dropped=round(wide["dropped"], 3),
                peak_before=round(float(state_before[WINDOW].max()), 3), peak_after=round(float(state_after[WINDOW].max()), 3),
                dig_time=round(dig_time, 1), note=NOTE,
            )
            npz_path = save_result(row, state_before[WIDE], state_after[WIDE], exec_path)

            # 人が見やすい1行まとめ(SDKの警告に埋もれないよう■を付けている)
            print(f"\n■ 取れた量 {wide['removed']:.3f} m^3 (観測窓のみ {window['removed']:.3f})  "
                  f"削った量 {wide['cut']:.3f}  落ちて積もった量 {wide['dropped']:.3f}  掘削時間 {dig_time:.1f} s")
            print("  取れた量: 掘削前後で減った土砂量。測定ノイズは観測窓で ±0.06 程度 (空中テストでの値、広い範囲ではやや大きい)")
            print(f"  ({RESULT_CSV} に追記し、地形を {npz_path} に保存しました)")

    except KeyboardInterrupt:
        print("\n中断しました。アームを停止します。")
        robot_actions.arm_api.set_state(4)

    finally:
        try:
            robot_actions.arm_api.set_tcp_offset([0, 0, 0, 0, 0, 0])   # 刃先TCPを残さない
        except Exception:
            pass
