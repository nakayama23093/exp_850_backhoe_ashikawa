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
"""
GRPO単独学習用のActor-onlyポリシー。
train_path_PPO.py / stable_baselines3への依存を持たない、素のPyTorch実装。
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


class TerrainActionExtractor(nn.Module):
    """Dict観測（terrain, prev_action）を1次元特徴ベクトルに変換する特徴抽出器。"""

    def __init__(self, observation_space):
        super().__init__()
        terrain_shape = observation_space.spaces["terrain"].shape
        prev_action_shape = observation_space.spaces["prev_action"].shape

        n_terrain = int(np.prod(terrain_shape))
        n_prev_action = int(np.prod(prev_action_shape))

        self.terrain_net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_terrain, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.prev_action_net = nn.Sequential(
            nn.Linear(n_prev_action, 64),
            nn.ReLU(),
        )
        self.features_dim = 256 + 64

    def forward(self, obs_dict):
        terrain_feat = self.terrain_net(obs_dict["terrain"])
        prev_action_feat = self.prev_action_net(obs_dict["prev_action"])
        return torch.cat([terrain_feat, prev_action_feat], dim=1)


class GRPOPolicyContinuous(nn.Module):
    """GRPO用のActor-only連続値方針。Criticは持たない。

    log_std は [log_std_min, log_std_max] にクランプする。
    学習が進んでグループ内の分散が完全に消えて advantage が機能しなくなる
    （収束済み方針にGRPOを当てたときに起きた問題）のを防ぐための下限。
    """

    def __init__(self, observation_space, action_space, log_std_init=1.0, log_std_min=-1.5, log_std_max=2.0):
        super().__init__()
        self.features_extractor = TerrainActionExtractor(observation_space)
        features_dim = self.features_extractor.features_dim

        self.mlp = nn.Sequential(
            nn.Linear(features_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        action_dim = action_space.shape[0]
        self.action_mu = nn.Linear(128, action_dim)
        self.action_log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def distribution(self, obs_dict):
        features = self.features_extractor(obs_dict)
        latent = self.mlp(features)
        mu = self.action_mu(latent)
        log_std = torch.clamp(self.action_log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std).expand_as(mu)
        return Normal(mu, std)

    def forward(self, obs_dict):
        return self.distribution(obs_dict)

    def predict(self, obs, deterministic=False, device="cpu"):
        """単一のDict観測（バッチ次元なし）から行動を1つ返す。評価スクリプト用。"""
        obs_tensor = {
            k: torch.as_tensor(np.expand_dims(np.asarray(v), 0), dtype=torch.float32, device=device)
            for k, v in obs.items()
        }
        with torch.no_grad():
            dist = self.distribution(obs_tensor)
            action = dist.mean if deterministic else dist.sample()
        return action.cpu().numpy()[0]


MODEL_PATH = "inoue/best_model4.pth"  # grpo_scratch_best_model_9.6310_9.5047.pth (2026_0907_1302_s1) のコピー
MAX_STEPS = 20
device = torch.device("cpu")


def load_grpo_model(model_path, simulator_env, device):
    """simulator_env の observation_space/action_space に合わせて GRPOPolicyContinuous を構築し、
    学習済みの state_dict を読み込む。log_std の範囲は学習時の variant.txt (2026_0907_1302_s1) と同じ値。
    """
    net = GRPOPolicyContinuous(
        simulator_env.observation_space,
        simulator_env.action_space,
        log_std_init=1.0,
        log_std_min=-1.5,
        log_std_max=2.0,
    ).to(device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()
    return net


if __name__ == '__main__':

    ##実験装置を動かすための処理########################
    sensor_class = Astra2Functions()  # カメラ起動
    robot_actions = RobotActions(sensor_class)  # xArmに接続

    # シミュレータの生成
    simulator_env = Config(task='cut')

    # Azmin/Azmax は高さの値であり配置位置と無関係なので学習時(backhoe側デフォルト)に合わせる。
    simulator_env.params['Azmin'] = 0.0
    simulator_env.params['Azmax'] = 3.0

    # obs_crop_i/j は「実機で実際に砂山が置かれる場所(POx=-4, POy=-1)」を中心にする必要がある。
    # 学習時のPOx,POy(-6,-4)に合わせたクロップにすると、実機の砂山が窓の端に寄ってしまい
    # 学習時に見た配置と大きくズレる。taniguchi版のAxmin/Axmax/Ays/Aye(-8,0 / 3,-5)は
    # すでにPOx,POyを中心に設計されているので、それに一致するクロップ窓を使う
    # (val_grpo.py と同じ値。谷口版の既定値[132,172]/[149,189]は中心が0.6m/0.2mずれているため使わない)。
    simulator_env.params['obs_crop_i'] = [135, 175]
    simulator_env.params['obs_crop_j'] = [150, 190]

    env = gym.make('experiment', kwargs={'simulator_env': simulator_env, 'robot_actions': robot_actions})
    base_env = simulator_env.unwrapped

    robot_actions.safe_reset()
    net = load_grpo_model(MODEL_PATH, simulator_env, device)

    obs, info = env.reset()

    # 地形測り直し250*250の高さデータ
    expanded_state = env.unwrapped.update_state()

    # その配列から40*40を切り出し、prev_actionと合わせる
    obs = simulator_env.state2obstamura(state=expanded_state)

    actions, paths, terrains = [], [], [obs["terrain"].copy()]  # index 0 = reset直後(掘削前)の地形
    for step in range(MAX_STEPS):
        raw_action = net.predict(obs, deterministic=True, device=device)  # クリップ前の生の出力(飽和の程度を見るため)
        action = np.clip(raw_action, -1.0, 1.0)  # BackhoePolicyNet版のpredict()に合わせてクリップ
        path = base_env.action2path_cut_xyz(action)[0]  # 実際の座標に変換

        t = obs["terrain"]
        print(f"step {step}: raw_action={np.round(raw_action, 3)} action={np.round(action, 3)} "
              f"path={[round(v, 2) for v in path]}")
        print(f"  terrain stats: min={t.min():.3f} max={t.max():.3f} mean={t.mean():.3f} "
              f"nan_count={int(np.isnan(t).sum())} prev_action={np.round(obs['prev_action'], 3)}")

        # 実機で掘削
        robot_actions.auto_scoop_excavation_back(path=path, scoop_start_len=2.4, pitch_s=0, pitch_e=55, mode="inoue")
        """
        scoop_start_len：救い上げを始める位置
        pitch_s：掘削中のバケットの角度
        pitch_e：巻き込み後の角度
        """
        robot_actions.safe_reset_shovel()  # 待機位置への復帰

        time.sleep(2)

        # 観測を更新
        expanded_state = env.unwrapped.update_state()
        base_env.prev_action = np.array(action, dtype=np.float32)  # 今回の行動を記録
        obs = simulator_env.state2obstamura(state=expanded_state)

        actions.append(action)
        paths.append(path)
        terrains.append(obs["terrain"].copy())  # 各ステップ後の地形を全て残す(地形が本当に更新されているか後で確認するため)
        np.savez("eval_log_inoue.npz", actions=np.asarray(actions), paths=np.asarray(paths),
                 terrains=np.asarray(terrains))

        volume = np.sum(obs["terrain"]) * 0.2 * 0.2
        print(f"sum:{volume}")
        # 直前ステップとの地形差分(掘削で本当に地形が変わったかの簡易チェック)
        if len(terrains) >= 2:
            diff = np.abs(terrains[-1] - terrains[-2]).sum()
            print(f"terrain diff from previous step: {diff:.4f}  (ほぼ0なら地形が更新されていない可能性)")
