"""
vertical_sand_generator.py

backhoe_reset.py の代わりに、整地から縦長の土砂山づくりまでを一気に行う。
(BullEnvWrapper.reset と同じ手順に、奥側への追加の山を足したもの)

    1. wipe_out() x2        … 大ブレードで場をならす
    2. setup_sand_pool()    … 土砂置き場を整える
    3. 1つ目の山            … (x0, y0) に置く
    4. 奥側の山 x N_BACK_SCOOPS … (x0, y0 + PILE_RADIUS*SHIFT_RATIO) に置く
    5. 3Dカメラで地形を測り、観測範囲を plt.show() で表示

座標はシミュレータ座標 [m]。+y がアームの奥側 (アーム +X)、
表示画像では下向きが +y。
山全体が観測範囲 (y: -5.2〜2.8) に収まるよう、FORWARD_SHIFT だけ手前 (-y) にずらす。

道具は main2.py で選んだ csv_config の current_attachment から始まる。
違う道具が付いていれば set_tool() が自動で交換する。

使い方 (main2.py のあとに実行):
    python vertical_sand_generator.py
"""
import pickle
import time

import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from bullenvs import *  # 'hoeenv-taniguchi' を登録
from common import *    # 'experiment' を登録
from common.robot_actions2 import RobotActions
from common.astra2_functions import Astra2Functions

## ---- 山の配置 [sim m] ----
PILE_OFFSET = (0, 0)     # backhoe_reset.py の options['pile_position'] に相当 (POx, POy からのずれ)
FORWARD_SHIFT = 1.2      # 山全体を手前 (-y) にずらす量。前回 (y0=-1.0) は下端からはみ出した
PILE_RADIUS = 2.4        # 1つ目の山の半径。obs.pkl (2026-12-01) から推定 2.2〜2.5
SHIFT_RATIO = 0.5        # 奥側の山は 1つ目の中心から PILE_RADIUS * SHIFT_RATIO 奥に置く
N_BACK_SCOOPS = 2        # 奥側の位置に落とす回数
MAX_SHIFT = 3.0          # 奥へずらす量の上限 (安全用)
RELEVEL_POOL = False     # True: 2回目以降のすくう前に setup_sand_pool() (道具交換が2回入る)

KNOWN_ATTACHMENTS = ("none", "bucket", "shovel", "big_blade")  # main2.py で選べる道具
OBS_SAVE_PATH = './bullenvs/bullenv_exp_yamamoto/obs.pkl'      # backhoe_reset.py と同じ保存先


def current_attachment(robot_actions):
    return str(robot_actions.csvconfig.get_param("current_attachment")).strip()


def ensure_tool(robot_actions, attachment):
    """
    指定の道具に交換する。付いている道具が違えば set_tool() が外して付け替える。
    set_tool() は失敗しても何も言わないので、csv の記録で結果を確かめる。
    """
    robot_actions.set_tool(attachment=attachment)
    now = current_attachment(robot_actions)
    if now != attachment:
        raise RuntimeError(
            f"道具を '{attachment}' に交換できませんでした (current_attachment='{now}')。"
            f"アームの状態と csv_config/experiment_parameters.csv を確認してください。")


def place_sand_waypoints(robot_actions, x, y):
    """
    place_sand(x, y) がアームに送る (X, Y, Z) 指令値を同じ式で計算する (確認表示用)。
    common/robot_actions2.py の place_sand と式・値をそろえること。
    """
    diff_X = (y + 4.25) * 1000 * robot_actions.scale
    diff_Y = -(x + 6.0) * 1000 * robot_actions.scale
    offset_X = robot_actions.csvconfig.get_param("pile_motion_offset_X")
    offset_Y = robot_actions.csvconfig.get_param("pile_motion_offset_Y")
    base = [  # place_sand に直接書かれている指令値 (X, Y, Z)
        (580, 200, 380), (520, 220, 360), (545, 220, 366),
        (588, 166, 422), (595, 140, 437), (595, 60, 457),
    ]
    return [(X + diff_X + offset_X, Y + diff_Y + offset_Y, Z) for X, Y, Z in base]


if __name__ == '__main__':
    ## 実験装置を動かすための処理 (backhoe_reset.py と同じ)
    sensor_class = Astra2Functions()
    robot_actions = RobotActions(sensor_class)
    simulator_env = gym.make('hoeenv-taniguchi')
    env = gym.make('experiment', kwargs={'simulator_env': simulator_env, 'robot_actions': robot_actions})

    ## 山の位置
    params = simulator_env.unwrapped.params
    x0 = params['POx'] + PILE_OFFSET[0]
    y0 = params['POy'] + PILE_OFFSET[1] - FORWARD_SHIFT
    back_shift = min(PILE_RADIUS * SHIFT_RATIO, MAX_SHIFT)
    piles = [(x0, y0)] + [(x0, y0 + back_shift)] * N_BACK_SCOOPS

    ## 道具の確認
    start_tool = current_attachment(robot_actions)
    if start_tool not in KNOWN_ATTACHMENTS:
        raise RuntimeError(
            f"current_attachment='{start_tool}' は想定外です。main2.py で道具を選び直してください。")

    robot_actions.disable_tcp()
    robot_actions.safe_reset()

    ## 確認表示
    print("========== vertical_sand_generator ==========")
    print(f"現在の道具   : {start_tool}  (big_blade -> shovel の順に必要に応じて交換)")
    print(f"土砂山       : {len(piles)} 回  (FORWARD_SHIFT={FORWARD_SHIFT}, "
          f"奥へ +{back_shift:.2f} m = アーム +X {back_shift * 1000 * robot_actions.scale:.1f} mm)")
    for k, (x, y) in enumerate(piles, 1):
        wp = place_sand_waypoints(robot_actions, x, y)
        print(f"  {k}: x={x:.2f}, y={y:.2f} [sim m]  "
              f"アーム X {min(p[0] for p in wp):.1f}〜{max(p[0] for p in wp):.1f}, "
              f"Y {min(p[1] for p in wp):.1f}〜{max(p[1] for p in wp):.1f} [mm]")
    print(f"置き場の整地 : 最初の1回{'＋毎回' if RELEVEL_POOL else 'のみ'}")
    input("Enter で実行 (Ctrl+C で中止) ...")

    ## シミュレータだけを初期化 (アームは動かない。BullEnvWrapper.reset と同じ)
    simulator_env.reset(options={'pile_position': PILE_OFFSET})

    ## 1. 整地 (大ブレード)
    ensure_tool(robot_actions, "big_blade")
    robot_actions.wipe_out()
    robot_actions.wipe_out()

    ## 2. 土砂置き場を整える (大ブレード)
    robot_actions.setup_sand_pool()

    ## 3, 4. 土砂山を置く (ショベル)
    for k, (x, y) in enumerate(piles, 1):
        if k > 1 and RELEVEL_POOL:
            ensure_tool(robot_actions, "big_blade")
            robot_actions.setup_sand_pool()
        ensure_tool(robot_actions, "shovel")
        print(f"土砂山 {k}/{len(piles)}: x={x:.2f}, y={y:.2f}")
        robot_actions.scoop_sand(surikiri=True)
        robot_actions.place_sand(x, y)  # 最後に safe_reset まで行う
    robot_actions.safe_reset()
    print("土砂山を作り終えました。")

    ## 5. 3Dカメラで地形を測り、観測範囲を表示 (backhoe_reset.py と同じ表示)
    time.sleep(2)  # BullEnvWrapper.reset と同じく、測定前に少し待つ
    expanded_state = env.unwrapped.update_state()
    obs = simulator_env.unwrapped.state2obs(state=expanded_state)

    matplotlib.use('TkAgg')
    dem = np.squeeze(obs['terrain'])
    plt.imshow(dem)
    plt.show()

    volume = np.sum(obs['terrain']) * 0.2 * 0.2
    print(f"sum:{volume}")
    with open(OBS_SAVE_PATH, 'wb') as f:
        pickle.dump(obs, f)
