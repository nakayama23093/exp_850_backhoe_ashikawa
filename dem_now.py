"""
dem_now.py : 今の地形 (DEM) をカメラで1回測って、表示・保存する (アームは待機位置に戻すだけで掘らない)

図の色
  0 m 以下      : 青 (別の色)
  0 m より高い  : 白に近い色 (0.001 m など) → 高いほど濃い茶色

保存するもの (dem_data/ に日時付きで保存)
  dem_YYYYmmdd_HHMMSS.npy : 250x250 の地形グリッド全体 (state[j, i]、x = 0.2*i - 35, y = 0.2*j - 35)。値はクリップしない生の値
  dem_YYYYmmdd_HHMMSS.png : 観測範囲の周辺 (実機座標 x: -10〜2, y: -7〜5) の図
"""
import faulthandler
faulthandler.enable()

import os
from copy import copy
from datetime import datetime
import numpy as np
import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from bullenvs import *
from common import *
from common.robot_actions2 import RobotActions
from common.astra2_functions import Astra2Functions

Md = 0.2
WIDE = (slice(140, 200), slice(125, 185))   # 実機座標 x: -10〜2, y: -7〜5
EXT = [-10, 2, -7, 5]
OBS = (-8, -5, 8, 8)                        # val_grpo_push.py の観測範囲 (実機座標 x: -8〜0, y: -5〜3)

if __name__ == '__main__':
    sensor_class = Astra2Functions()
    robot_actions = RobotActions(sensor_class)
    simulator_env = gym.make('hoeenv-taniguchi')
    env = gym.make('experiment', kwargs={'simulator_env': simulator_env, 'robot_actions': robot_actions})

    robot_actions.disable_tcp()
    robot_actions.safe_reset()          # アームをカメラの視野の外へ

    state = np.asarray(env.update_state(), dtype=np.float32)   # 生の値 (0 未満もそのまま)
    wide = state[WIDE]
    obs = state[150:190, 135:175]       # 観測範囲 (40x40)

    n_le0_obs = int((obs <= 0).sum())
    print(f"観測範囲  min/max/mean: {obs.min():.3f}/{obs.max():.3f}/{obs.mean():.3f}, "
          f"sum = {obs.sum() * Md * Md:.2f} m3")
    print(f"床より上の体積 (0 未満を 0 として): {np.clip(obs, 0, None).sum() * Md * Md:.2f} m3")
    print(f"0 m 以下のセル数 (観測範囲): {n_le0_obs} / {obs.size}")

    os.makedirs("dem_data", exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    np.save(f"dem_data/dem_{stamp}.npy", state)

    # 色: 0 m 以下は青、0 m より高い値は白に近い色から濃い茶色へ
    cmap = copy(plt.get_cmap("YlOrBr"))
    cmap.set_under("tab:blue")

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    im = ax.imshow(wide, origin="lower", extent=EXT, cmap=cmap,
                   vmin=1e-6, vmax=max(0.5, float(wide.max())))   # 0 m 以下が「範囲外 (under)」になる
    ax.add_patch(plt.Rectangle(OBS[:2], OBS[2], OBS[3], fill=False, ec="gray", ls="--", lw=1))
    ax.plot(-4, -5, "bv", ms=10)        # 機体位置 (実機座標)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title(f"DEM {stamp}  (cells <= 0 m in obs: {n_le0_obs})")
    ax.legend(handles=[Patch(color="tab:blue", label="<= 0 m"),
                       Patch(fill=False, ec="gray", ls="--", label="observation range")],
              loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax, label="height [m]", extend="min")
    fig.savefig(f"dem_data/dem_{stamp}.png", dpi=120)
    print(f"保存しました: dem_data/dem_{stamp}.npy, .png")

    matplotlib.use("TkAgg")
    plt.show()