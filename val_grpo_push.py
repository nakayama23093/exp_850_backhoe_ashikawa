# from bullenv_config import Config
import gymnasium as gym
import pickle
import numpy as np
from stable_baselines3 import PPO
import time
import torch
import matplotlib.pyplot as plt
import matplotlib
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn
from copy import deepcopy

##実験装置を動かすための処理########################
from bullenvs import *
from common import *

from common.robot_actions2 import RobotActions
from common.astra2_functions import Astra2Functions

#from tamura.bullenv.bullenv_config import Config
from bullenvs.hoeenv_exp_taniguchi.bullenv_config import Config
####################################################


MODEL_PATH = "tamura/best_model.pt"
MAX_STEPS  = 20
device = torch.device("cpu")
FRAME_SHIFT = (0.0, -1.0)
Md = 0.2
REMOVE_RATIO = 0.85   # 初期の体積のこの割合を削ったら終了 (シミュレーションと同じ)


class BackhoePolicyNet(nn.Module):
    def __init__(self, prev_action_dim, action_dim, log_std_init = 1.0):
        super().__init__()

        self.terrain_net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
        )

        terrain_feat_dim = 64 * 4 * 4  # = 1024

        self.prev_action_net = nn.Sequential(
            nn.Linear(prev_action_dim, 64),
            nn.ReLU(),
        )

        concat_dim = terrain_feat_dim + 64

        # PPOの net_arch pi=[256,128,128] と一致
        self.policy_trunk = nn.Sequential(
            nn.Linear(concat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        self.mean_head = nn.Linear(128, action_dim)
        self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)

    def forward(self, terrain, prev_action):
        t_feat = self.terrain_net(terrain.unsqueeze(1))  # (B, H, W) -> (B, 1, H, W)
        p_feat = self.prev_action_net(prev_action)
        feat = torch.cat([t_feat, p_feat], dim=1)
        x = self.policy_trunk(feat)
        mean = self.mean_head(x)
        std = torch.exp(self.log_std).clamp(min=1e-6)
        return mean, std

def load_net(model_path, device):
    net = BackhoePolicyNet(prev_action_dim=4, action_dim=4).to(device) # backenv_hybrid は (x, y, z, l_c) の4次元
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval() #推論モード
    return net

def predict(net, obs, device):
    terrain = torch.from_numpy(np.asarray(obs["terrain"], dtype=np.float32)).to(device).unsqueeze(0)
    prev_action = torch.from_numpy(np.asarray(obs["prev_action"], dtype=np.float32)).to(device).unsqueeze(0)
    with torch.no_grad():
        mean, _ = net(terrain, prev_action)
    return np.clip(mean.squeeze(0).cpu().numpy(), -1.0, 1.0) #出力された4つの行動をクリップ


def action2path_hybrid(action):
    """backenv_hybrid の action2path と同じ変換 (x, y, z, l_c) -> path = [xs, xe, ys, ye, z, tilt, s], l_c[m]"""
    xs = np.interp(action[0], [-1, 1], [-8.0, 0.0])  # Axmin, Axmax
    xe = (-8.0 + 0.0) / 2
    ys = np.interp(action[1], [-1, 1], [4.0, -4.0])  # Ays, Aye
    ye = -4.0
    z = np.interp(action[2], [-1, 1], [0.0, 2.0])    # Azmin, Azmax
    L = float(np.hypot(xe - xs, ye - ys))
    l_c = float(np.interp(action[3], [-1, 1], [0.0, L]))  # Curl_len_min=0
    s = min(l_c / L, 1.0) if L > 1e-6 else 1.0
    return [float(xs), float(xe), float(ys), float(ye), float(z), 0, s], l_c

def to_robot_path(path):

    dx, dy = FRAME_SHIFT
    xs, xe, ys, ye, z, tilt, s = path
    return [xs + dx, xe + dx, ys + dy, ye + dy, z, tilt, s]

def pile_center(terrain):
    """観測 (40x40) から土砂山の重心を backenv_hybrid 座標 [m] で返す"""
    w = np.clip(terrain - np.median(terrain), 0, None)   # 床より高い部分だけを重みにする
    if w.sum() < 1e-6:
        return float("nan"), float("nan")
    rows, cols = np.indices(terrain.shape)
    x = -8.0 + (np.sum(w * cols) / w.sum() + 0.5) * Md   # 観測範囲の左端 x = -8
    y = -4.0 + (np.sum(w * rows) / w.sum() + 0.5) * Md   # 観測範囲の手前の端 y = -4
    return float(x), float(y)

if __name__ == '__main__':

    ##実験装置を動かすための処理########################
    sensor_class = Astra2Functions() #カメラ起動
    robot_actions = RobotActions(sensor_class) #xArmに接続


    # シミュレータの生成
    simulator_env = Config(task='cut')

    simulator_env.params['Azmin'] = 0.0
    simulator_env.params['Azmax'] = 2.0

    # backenv_hybrid の観測範囲 (i: 135〜175, j: 155〜195) を FRAME_SHIFT だけずらす
    di = int(round(FRAME_SHIFT[0] / Md))   # x 方向のセル数 (0)
    dj = int(round(FRAME_SHIFT[1] / Md))   # y 方向のセル数 (-5)

    simulator_env.params['obs_crop_i'] = [135 + di, 175 + di]   # x: -8〜0 (実機座標)
    simulator_env.params['obs_crop_j'] = [155 + dj, 195 + dj]   # y: -5〜3 (実機座標)

    # simulator_env = gym.make('hoeenv-taniguchi')
    #simulator_env = gym.make('bullenv-curve')
    env = gym.make('experiment', kwargs={'simulator_env':simulator_env, 'robot_actions': robot_actions})
    base_env = simulator_env.unwrapped

    robot_actions.safe_reset()
    net = load_net(MODEL_PATH, device)

    obs, info = env.reset(options ={'pile_position':(0,1)})


    #地形測り直し250*250の高さデータ
    expanded_state = env.unwrapped.update_state()
    base_env.prev_action = np.zeros(4, dtype=np.float32) #初期の前回行動も4次元に

    #その配列から40*40を切り出し、prev_actionと合わせる
    obs = simulator_env.state2obstamura(state=expanded_state) 
    obs["terrain"] = np.clip(obs["terrain"], 0.0, None)   # 0 m 以下を 0 にクリップ

    #座標チェック
    t = obs["terrain"]
    cx, cy = pile_center(t)
    print(f"[check] 土砂山の重心 (backenv_hybrid座標) = ({cx:.2f}, {cy:.2f})  学習時の範囲: x -5〜-3, y -1〜1")
    print(f"[check] 初期地形 min/max/mean: {t.min():.3f}/{t.max():.3f}/{t.mean():.3f}")

    # 終了判定用の初期の体積 (クリップ後)
    V0 = float(obs["terrain"].sum() * Md * Md)
    print(f"[check] 初期の体積 = {V0:.2f} m3 ({REMOVE_RATIO*100:.0f}% 除去 = 残り {V0*(1-REMOVE_RATIO):.2f} m3 で終了)")

    actions, paths = [], []
    for step in range(MAX_STEPS):
        action = predict(net, obs, device)
        path, l_c = action2path_hybrid(action)   # backenv_hybrid 座標 (方策の世界)
        path_robot = to_robot_path(path)          # 実機 (hoeenv) 座標

        print(f"step {step}: action={np.round(action, 3)} "
              f"start(sim)=({path[0]:.2f}, {path[2]:.2f}) start(robot)=({path_robot[0]:.2f}, {path_robot[2]:.2f}) "
              f"z={path[4]:.2f} l_c={l_c:.2f}")

        res = robot_actions.curl_excavation(path=path_robot, l_c=l_c, pitch_s=0, opening_angle_deg=55,
                                            curl_R=1.3)
        if res is None:
            print("掘削動作に失敗したので終了します")
            break

        robot_actions.safe_reset_shovel() #排土 → 待機位置への復帰

        time.sleep(2)

        # 観測を更新
        expanded_state = env.unwrapped.update_state()
        base_env.prev_action = np.array(action, dtype=np.float32) #今回の行動を記録
        obs = simulator_env.state2obstamura(state=expanded_state) 
        obs["terrain"] = np.clip(obs["terrain"], 0.0, None)   # 0 m 以下を 0 にクリップ

        t = obs["terrain"]
        cx, cy = pile_center(t)
        print(f"  terrain min/max/mean: {t.min():.3f}/{t.max():.3f}/{t.mean():.3f}, "
              f"山の重心(backenv_hybrid): ({cx:.2f}, {cy:.2f})")

        actions.append(action)
        paths.append(path)
        np.savez("eval_log.npz", actions=np.asarray(actions), paths=np.asarray(paths),
                 terrain=obs["terrain"])

        volume = np.sum(obs["terrain"]) * 0.2 * 0.2
        print(f"sum:{volume}")

        # 終了判定: 初期の体積の REMOVE_RATIO を削ったら終了
        V = float(obs["terrain"].sum() * Md * Md)
        print(f"  除去率: {(1 - V / V0) * 100:.1f}%")
        if V <= (1 - REMOVE_RATIO) * V0:
            print(f"  [DONE] 初期の {REMOVE_RATIO*100:.0f}% を除去したので終了します (step {step}, 残り {V:.2f} m3)")
            break