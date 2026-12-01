import gymnasium as gym
import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt

from bullenvs import *
from common import *
from common.robot_actions2 import RobotActions
from common.astra2_functions import Astra2Functions
from bullenvs.hoeenv_exp_taniguchi.bullenv_config import Config
from val_grpo import load_grpo_model

# [変更] 比較する観測窓 (obs_crop_i, obs_crop_j)
CROPS = {
    "old": ([132, 172], [149, 189]),  # 谷口さん版の既定値（行動範囲から x に -0.6 m, y に -0.2 m ずれ）
    "new": ([135, 175], [150, 190]),  # 行動範囲 x:-8〜0, y:-5〜3 と一致
}

sensor_class = Astra2Functions()
robot_actions = RobotActions(sensor_class)
simulator_env = Config(task='cut')
simulator_env.params['Azmin'] = 0.0
simulator_env.params['Azmax'] = 3.0
env = gym.make('experiment', kwargs={'simulator_env': simulator_env, 'robot_actions': robot_actions})

state = np.asarray(env.update_state(), dtype=float)
p = simulator_env.params
Md, MOx, MOy = p['Md'], p['MOx'], p['MOy']
zeros = np.zeros(3, dtype=np.float32)

def dist(path, px, py):
    xs, xe, ys, ye = path[:4]
    return abs((xe - xs) * (ys - py) - (ye - ys) * (xs - px)) / np.hypot(xe - xs, ye - ys)

test_path  = [-6, -4, 2.0, -4.0]
step1_path = [-2.598, -4.0, 3.0, -5.0]

model = None
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, (name, (crop_i, crop_j)) in zip(axes, CROPS.items()):
    i0, i1 = crop_i
    j0, j1 = crop_j

    # [変更] NaN を数えてから 0 で埋める
    raw = state[j0:j1, i0:i1]
    n_nan = int(np.isnan(raw).sum())
    win = np.nan_to_num(raw)  # 方策が見ている観測窓

    # 山の重心（高さで重み付け）
    jj, ii = np.nonzero(win > 0.2)
    w = win[jj, ii]
    if w.size == 0:
        print(f"[{name}] 0.2 m を超える地形がありません")
        continue
    cx = Md * (i0 + np.average(ii, weights=w)) - MOx
    cy = Md * (j0 + np.average(jj, weights=w)) - MOy

    # 方策の出力（ロボットには送らない）
    if model is None:
        model = load_grpo_model("tamura/best_model.pt", {"terrain": win, "prev_action": zeros},
                                simulator_env, torch.device("cpu"))
    a, _ = model.predict({"terrain": win.astype(np.float32), "prev_action": zeros})
    path = simulator_env.action2path_cut_xyz(a)[0]

    print(f"\n[{name}] obs_crop_i={crop_i}, obs_crop_j={crop_j}")
    print(f"  観測窓の NaN 数: {n_nan}")
    print(f"  山の重心: ({cx:.2f}, {cy:.2f})")
    print(f"  方策の出力: {np.round(a, 3)} → 始点 ({path[0]:.2f}, {path[2]:.2f}), z={path[4]:.2f}")
    print(f"  重心から経路までの距離: テスト={dist(test_path, cx, cy):.2f} m, "
          f"1ステップ目={dist(step1_path, cx, cy):.2f} m, 今の方策={dist(path, cx, cy):.2f} m")

    extent = [Md * i0 - MOx, Md * i1 - MOx, Md * j0 - MOy, Md * j1 - MOy]
    im = ax.imshow(win, origin='lower', extent=extent)
    fig.colorbar(im, ax=ax, label='height [m]')
    for pth, style, label in [(test_path, 'c-', 'test (OK)'), (step1_path, 'r--', 'GRPO step1'),
                              (path, 'm-', 'GRPO now')]:
        ax.plot([pth[0], pth[1]], [pth[2], pth[3]], style, lw=2, label=label)
    ax.plot(cx, cy, 'wx', ms=12, mew=2, label='pile centroid')
    ax.set_xlim(-8.6, 0.0)
    ax.set_ylim(-5.2, 3.0)
    ax.set_title(f"{name}: crop_i={crop_i}, crop_j={crop_j}")
    ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]'); ax.legend(fontsize=8)

# [変更] 表示ではなく画像として保存（他のモジュールが非表示モードに切り替えているため）
fig.tight_layout()
fig.savefig('check_path.png', dpi=150)
print("\n図を check_path.png に保存しました")