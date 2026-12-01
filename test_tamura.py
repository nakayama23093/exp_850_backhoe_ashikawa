"""
test_path_check.py : 手打ちした座標に、実機のバケットが本当に来ているかを確かめる

MODE = "point" : POINTS の各点の真上 (地面から HOVER_Z) に刃先を持っていき、目で確認する (土は掘らない)
MODE = "dig"   : PATH の直線を1回だけ掘り (巻き込みなし)、掘削前後の地形の差に指令した線を重ねて表示する
                 実際に削れた位置と指令の位置のずれ [m] も表示する

座標はすべて実機 (hoeenv) の座標 [m]。
  backenv_hybrid の座標から直すとき: y を -1 する (x はそのまま)
  backenv の座標から直すとき      : x を +2, y を +3 する
"""
import faulthandler
faulthandler.enable()

import time
from datetime import datetime
import numpy as np
import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt

##実験装置を動かすための処理########################
from bullenvs import *
from common import *
from common.robot_actions2 import RobotActions
from common.astra2_functions import Astra2Functions
####################################################

## ここを書き換える ################################
MODE = "point"                         # "point" または "dig"

# MODE="point" : 刃先を持っていく点 [(x, y), ...]
POINTS = [(-4.0, -1.0),              # 土砂山の中心 (hoeenv の POx, POy)
          (-5.0, 0.0),               # キャリブレーションの中心
          (-8.0, -5.0), (0.0, 3.0)]  # 観測範囲の角
HOVER_Z = 2.0                      # 地面からの高さ [m] (0.4 m ≒ 実機 11 mm)

# MODE="dig" : 直線で掘る経路 [xs, xe, ys, ye, z] (始点 → 終点、刃先高さ z)
PATH = [-4.0, -4.0, 1.0, -2.0, 0.3]  # 土砂山の中心を縦に通る 3 m の線
PITCH_S = 0                          # 掘削中のバケットの角度
####################################################

Md = 0.2
WIDE = (slice(140, 200), slice(125, 185))   # 表示する範囲: x -10〜2, y -7〜5 (実機座標)
EXT = [-10, 2, -7, 5]


def measure(env):
    state = np.asarray(env.update_state(), dtype=np.float32)
    return state[WIDE].copy()


def cell_xy(shape):
    rows, cols = np.indices(shape)
    return EXT[0] + (cols + 0.5) * Md, EXT[2] + (rows + 0.5) * Md


def run_point(robot_actions):
    robot_actions.set_tool(attachment="bucket")
    for (x, y) in POINTS:
        print(f"\n点 ({x:.2f}, {y:.2f}) の上空へ移動します")
        robot_actions.move_arm(anchor='bucket', x=x, y=y, z=HOVER_Z + 5, roll=0, speed=150, wait=True)
        robot_actions.enable_bucket_blade_tcp()
        robot_actions.move_bucket(x=x, y=y, z=HOVER_Z, roll=0, pitch=0, speed=30, wait=True)
        X, Y, Z = robot_actions.corrd_xyz2XYZ(x, y, HOVER_Z)
        print(f"  刃先の指令位置: ロボット座標 ({X:.1f}, {Y:.1f}, {Z:.1f}) mm")
        input("  刃先の位置を確認して Enter (ずれていれば、どちらに何 mm ずれているか記録してください)")
        robot_actions.move_bucket(x=x, y=y, z=HOVER_Z + 5, roll=0, pitch=0, speed=100, wait=True)
        robot_actions.disable_tcp()
    robot_actions.safe_reset()


def run_dig(env, robot_actions):
    xs, xe, ys, ye, z = PATH
    before = measure(env)

    print(f"\n経路 ({xs:.2f}, {ys:.2f}) → ({xe:.2f}, {ye:.2f})  z={z:.2f} を直線で掘ります")
    if input("実行しますか? [y/N]: ").strip().lower() != "y":
        print("実行しませんでした")
        return
    robot_actions.auto_scoop_excavation_back(path=[xs, xe, ys, ye, z, 0], scoop_start_len=0,
                                             pitch_s=PITCH_S, pitch_e=PITCH_S, mode="tamura")
    robot_actions.safe_reset_shovel()
    time.sleep(2)
    after = measure(env)

    # 削れた位置と、指令した線のずれ
    diff = after - before
    rem = np.clip(-diff, 0, None)
    rem[rem < 0.05] = 0
    X, Y = cell_xy(diff.shape)
    if rem.sum() > 0:
        cx, cy = (rem * X).sum() / rem.sum(), (rem * Y).sum() / rem.sum()
        L = np.hypot(xe - xs, ye - ys)
        u = np.array([xe - xs, ye - ys]) / L
        n = np.array([-u[1], u[0]])
        # 指令した線のうち、実際に削れた区間に対応する点 (重心を線に投影した点)
        a = np.clip((cx - xs) * u[0] + (cy - ys) * u[1], 0, L)
        px, py = xs + a * u[0], ys + a * u[1]
        perp = (cx - px) * n[0] + (cy - py) * n[1]
        print(f"\n削れた量: {rem.sum() * Md * Md:.2f} m³")
        print(f"削れた場所の重心: ({cx:.2f}, {cy:.2f})")
        print(f"指令した線からのずれ: dx = {cx - px:+.2f} m, dy = {cy - py:+.2f} m "
              f"(線と直角方向に {perp:+.2f} m) ≒ 実機 {abs(perp) * 1000 / 36.8:.1f} mm")
    else:
        cx = cy = None
        print("\n削れた場所が見つかりませんでした (高さの変化が 5 cm 未満)")

    # 図
    fig, ax = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    vmax = float(max(before.max(), after.max()))
    for k, (t, title) in enumerate([(before, "before"), (after, "after")]):
        im = ax[k].imshow(t, origin="lower", extent=EXT, cmap="YlOrBr", vmin=0, vmax=vmax)
        ax[k].set_title(title)
    fig.colorbar(im, ax=ax[:2], shrink=0.8, label="height [m]")
    lim = max(0.3, float(np.abs(diff).max()))
    im2 = ax[2].imshow(diff, origin="lower", extent=EXT, cmap="bwr_r", vmin=-lim, vmax=lim)
    ax[2].set_title("after - before (red: removed, blue: deposited)")
    fig.colorbar(im2, ax=ax[2], shrink=0.8, label="height change [m]")
    for a_ in ax:
        a_.plot([xs, xe], [ys, ye], "g-", lw=2, label="commanded path")
        a_.plot(xs, ys, "go", ms=6)
        a_.plot(-8, -5, alpha=0)  # 範囲を固定
        a_.add_patch(plt.Rectangle((-8, -5), 8, 8, fill=False, ec="gray", ls="--", lw=1))  # 観測範囲
        a_.set_xlabel("x [m]"); a_.set_ylabel("y [m]")
    if cx is not None:
        ax[2].plot(cx, cy, "k+", ms=14, mew=2, label="removed centroid")
    ax[2].legend(loc="upper left", fontsize=8)

    out = f"path_check_{datetime.now():%Y%m%d_%H%M%S}.png"
    fig.savefig(out, dpi=120)
    print(f"図を保存しました: {out}")
    matplotlib.use("TkAgg")
    plt.show()


if __name__ == '__main__':
    ##実験装置を動かすための処理########################
    sensor_class = Astra2Functions()
    robot_actions = RobotActions(sensor_class)
    simulator_env = gym.make('hoeenv-taniguchi')
    env = gym.make('experiment', kwargs={'simulator_env': simulator_env, 'robot_actions': robot_actions})
    ####################################################

    robot_actions.disable_tcp()
    robot_actions.safe_reset()

    try:
        if MODE == "point":
            run_point(robot_actions)
        elif MODE == "dig":
            run_dig(env, robot_actions)
        else:
            print(f"MODE は 'point' か 'dig' にしてください: {MODE}")
    except KeyboardInterrupt:
        print("\n中断しました。アームを停止します。")
        robot_actions.arm_api.set_state(4)
    finally:
        try:
            robot_actions.arm_api.set_tcp_offset([0, 0, 0, 0, 0, 0])   # 刃先TCPを残さない
        except Exception:
            pass