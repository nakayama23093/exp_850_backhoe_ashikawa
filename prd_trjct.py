import json
import os
import argparse
import numpy as np
import gymnasium as gym
import pickle
from stable_baselines3 import PPO
import time
import torch
import matplotlib.pyplot as plt
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn
from copy import deepcopy

##実験装置を動かすための処理########################
from bullenvs import *
from common import *

from common.robot_actions2 import RobotActions
from common.astra2_functions import Astra2Functions
####################################################

def plot_trajectory(json_path):
    """
    保存された軌道JSONファイルを読み込み、2Dと3Dのグラフを描画・保存するスクリプト。
    """
    if not os.path.exists(json_path):
        print(f"エラー: ファイルが見つかりません -> {json_path}")
        return

    with open(json_path, 'r') as f:
        trajectory_data = json.load(f)

    if not trajectory_data:
        print("エラー: 軌道データが空です。")
        return

    print(f"{len(trajectory_data)}ステップ分の軌道データを読み込みました。")

    # グラフの設定 (横長に配置)
    fig = plt.figure(figsize=(14, 6))

    # 1. 2Dプロット (X座標 vs Z座標)
    ax1 = fig.add_subplot(121)
    
    # 2. 3Dプロット (X, Y, Z)
    ax2 = fig.add_subplot(122, projection='3d')

    # ステップごとに色をグラデーションで変える (青 -> 緑 -> 黄 -> 赤)
    colors = plt.cm.jet(np.linspace(0, 1, len(trajectory_data)))

    for step_idx, step_traj in enumerate(trajectory_data):
        if not step_traj:
            continue
            
        # リストをNumpy配列に変換して扱いやすくする
        step_traj = np.array(step_traj)
        x = step_traj[:, 0]
        y = step_traj[:, 1]
        z = step_traj[:, 2]

        # 2Dプロット: X座標 vs Z座標 (横から見た図)
        ax1.plot(x, z, marker='.', markersize=3, color=colors[step_idx], alpha=0.7)
        
        # 3Dプロット: 全体像
        ax2.plot(x, y, z, marker='.', markersize=3, color=colors[step_idx], alpha=0.7)

    # 2Dグラフの装飾
    ax1.set_title("2D Trajectory Profile (X vs Z)")
    ax1.set_xlabel("X Coordinate [m]")
    ax1.set_ylabel("Z Coordinate [m]")
    ax1.grid(True)
    ax1.set_aspect('equal', adjustable='box') # 縦横のスケールを1:1に揃える

    # 3Dグラフの装飾
    ax2.set_title("3D Trajectory")
    ax2.set_xlabel("X [m]")
    ax2.set_ylabel("Y [m]")
    ax2.set_zlabel("Z [m]")

    plt.tight_layout()
    
    # 元のJSONと同じフォルダ・名前に _plot.png を付けて画像保存
    save_path = os.path.splitext(json_path)[0] + "_plot.png"
    plt.savefig(save_path)
    print(f"グラフを画像として保存しました: {save_path}")
    
    # 画面に表示 (X11等のGUI環境があれば表示されます)
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JSONの軌道データをプロットします")
    parser.add_argument("json_path", type=str, help="プロットする軌道JSONファイルのパス")
    args = parser.parse_args()
    
    plot_trajectory(args.json_path)

if __name__ == '__main__':

    ##実験装置を動かすための処理########################
    sensor_class = Astra2Functions()
    robot_actions = RobotActions(sensor_class)
    simulator_env = gym.make('hoeenv-taniguchi')
    #simulator_env = gym.make('bullenv-curve')
    env = gym.make('experiment', kwargs={'simulator_env':simulator_env, 'robot_actions': robot_actions})

    start = time.time()
    done = False
    # state = env.unwrapped.simulator_env.unwrapped.state
    # target = state[135:215, 110:180]#state[175:201, 115:175]
    # np.savetxt("./bullenvs/bullenv_exp_yamamoto/target.csv", target, delimiter=",")
    # robot_actions.safe_reset()
    obs, info = env.reset(options ={'pile_position':(0,0)})
    
    # while not done:
    #     action = env.action_space.sample()
    #     obs, rew, terminated, truncated, info = env.step(action)
    #     done = terminated or truncated

    route = [-4.0, -4.0, -8.5, -4.0, 0.4]
    tcp=True
    # robot_actions.disable_tcp()
    # tcp=False
    robot_actions.safe_reset()
    trajectory_coords = [[-7, -7, 2], [-6, -6, 2], [-5, -5, 2], [-4, -4, 2], [-3, -3, 2.5], [-2, -2, 3], [-1, -1, 4]]
    # robot_actions.shovel_along_trajectory(trajectory = trajectory_coords)
    # robot_actions.safe_reset_shovel()
    # plt.imshow(obs)
    # plt.show()
    # sum = np.sum(obs)
    # sum = sum*0.2*0.2
    # print(f"sum:{sum}")
    # with open('./bullenvs/bullenv_exp_yamamoto/obs.pkl', 'wb') as f:
    #     pickle.dump(obs, f)
    # robot_actions.shovel_route(route, tcp)
    # robot_actions.safe_reset()