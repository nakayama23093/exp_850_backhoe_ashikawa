import gymnasium as gym
import pickle
import numpy as np
from stable_baselines3 import PPO
import time
import torch
import os
import matplotlib.pyplot as plt
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn
from copy import deepcopy

##実験装置を動かすための処理########################
from bullenvs import *
from common import *

from common.robot_actions2 import RobotActions
from common.astra2_functions import Astra2Functions
####################################################

class CustomCombinedExtractor(BaseFeaturesExtractor):
    """
    Dict観測空間を受け取り、
    - 'terrain' (地形) -> MLP で特徴抽出
    - 'prev_action' (座標) -> MLP で特徴抽出
    を行い、結合して出力するクラス
    """
    def __init__(self, observation_space: gym.spaces.Dict):
        # terrainの特徴量(256) + 状態情報の結合後の特徴量(32)
        super().__init__(observation_space, features_dim=256 + 32)

        # --- 地形用ネットワーク ---
        terrain_shape = observation_space.spaces["terrain"].shape
        n_terrain_dim = np.prod(terrain_shape)
        self.terrain_extractor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_terrain_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )

        # --- その他の情報 (peak_info, prev_action) 用ネットワーク ---
        peak_info_dim = np.prod(observation_space.spaces["peak_info"].shape)
        prev_action_dim = np.prod(observation_space.spaces["prev_action"].shape)
        n_state_info_dim = peak_info_dim + prev_action_dim

        self.state_info_extractor = nn.Sequential(
            nn.Linear(n_state_info_dim, 32),
            nn.ReLU(),
        )

    def forward(self, observations) -> torch.Tensor:
        # 地形の特徴量を抽出
        terrain_features = self.terrain_extractor(observations["terrain"])

        # その他の情報を結合して特徴量を抽出 (バッチ次元を維持して次元1で結合)
        state_info = torch.cat([observations["peak_info"], observations["prev_action"]], dim=1)
        state_features = self.state_info_extractor(state_info)

        # すべての特徴量を結合
        return torch.cat([terrain_features, state_features], dim=1)

if __name__ == '__main__':

    ##実験装置を動かすための処理########################
    sensor_class = Astra2Functions()
    robot_actions = RobotActions(sensor_class)
    simulator_env = gym.make('hoeenv-taniguchi')
    env = gym.make('experiment', kwargs={'simulator_env':simulator_env, 'robot_actions': robot_actions})
    ####################################################
    # with open("Tsukagoshi/2025_0915_1811.pkl","rb") as f:
    #         learner = pickle.load(f)
    # # with open('./bullenvs/bullenv_exp_yamamoto/data.pkl', 'rb') as f:
    # #     action_yamamoto = pickle.load(f) # comment out

    with open('./bullenvs/bullenv_exp_yamamoto/controller_data_n/action_data00.pkl', 'rb') as f:
        action_test = pickle.load(f)

    policy_kwargs = dict(
        # 1. 自作の特徴抽出器を指定 (地形と座標を処理して結合)
        features_extractor_class=CustomCombinedExtractor,
        # 2. 特徴抽出後のメインネットワーク (共有層) のサイズ
        #    pi: Actor用, vf: Critic用
        #    CombinedExtractorの出力(256 + 32 = 288 次元)を受け取り、以下の層を通って出力される
        net_arch=dict(pi=[256, 128], vf=[256, 128]),
        # 3. 活性化関数の指定
        activation_fn=torch.nn.ReLU,
        # 4. ポリシーの初期標準偏差パラメータ
        log_std_init=1.0
    )
    #learner=PPO.load('./bullenvs/bullenv_exp_yamamoto/0.95.zip')
    learner=PPO.load('./taniguchi/2026_0519_0237_s1/best_model_7077888_13.8371_9.1705/best_model.zip')
    times = []
    action=[]
    obs_row = []
    #action_test[2] =[-3.6,5.4]
    #action_test[3] =[4,-5.8]
    #action_test[4] =[-5,-6]
    #action_test[7] =[0,0]
    # pile_shapes = [[18,3],[3,3],[3,18]]
    information_data = {}
    information_data["state"] = []
    information_data["pile_position"] = []
    information_data["fillrate"] = []
    information_data["action"] = []

    os.makedirs("evaluation_gifs", exist_ok=True)
    
    validation_positions_done = simulator_env.params['training_pile_positions']
    validation_positions_undone = [[0, -1], [-1, 0], [1, 0], [0, 1]]
    validation_positions = validation_positions_done + validation_positions_undone

    for pile_position in validation_positions:
        
        start = time.time()
        done = False
        state = env.unwrapped.simulator_env.unwrapped.state
        # target = state[135:215, 110:180]#state[175:201, 115:175]
        # np.savetxt("./bullenvs/bullenv_exp_yamamoto/target.csv", target, delimiter=",")
        obs, info = env.reset(options ={'pile_position':pile_position})
        obs_row.append(obs)
        np.savetxt("./bullenvs/bullenv_exp_yamamoto/obs_0.csv", obs, delimiter=",")
        #act = action_yamamoto["'pile_position':(1, -1)"]# comment out
        act = action_test
        time.sleep(6)
        env.unwrapped.generate_figure()
        i=0

        expanded_state=env.unwrapped.update_state()
        information_data["state"].append(deepcopy(expanded_state))

        while not done:
            
            act, _ = learner.predict(obs, deterministic=True)
            obs, rew, terminated, truncated, info = env.step(act)
            action.append(act)
            print(act, rew, terminated, truncated, info['fillrate'], info['reset_options'])
            done = terminated or truncated
            env.unwrapped.generate_figure()
            i+=1
            np.savetxt(f"./bullenvs/hoeenv_exp_taniguchi/obs_{i}.csv", obs, delimiter=",")
            obs_row.append(obs)

            expanded_state=env.unwrapped.update_state()
            information_data["state"].append(deepcopy(expanded_state))
            information_data['action'].append(deepcopy(act))
            ## エピソードのアニメーションを表示する(予めレンダリングモードを設定しておく必要あり)
            #env.render()

            ## その多機能
            #obs, info = env.unwrapped.predefined_step()  ## 平行押しをする
            #env.unwrapped.show_state_3d()  ## stateの3D表示 
            

            ## エピソードのアニメーションを保存する
            env.unwrapped.save_animation()

            print(info['fillrate'])
            epi_time = time.time() - start
            times.append(epi_time)
            print(f"{(epi_time):.3f}sec, avg:{sum(times)/len(times):.3f}sec")

            information_data["fillrate"].append(deepcopy(info['fillrate']))

            env.unwrapped.simulator_env.unwrapped.save_state()
    with open('./bullenvs/bullenv_exp_yamamoto/controller_data_n/obs_data11.pkl', 'wb') as f:
        pickle.dump(obs_row, f)


with open('./bullenvs/bullenv_exp_yamamoto/information_data_(0,1).pkl', 'wb') as f:
        pickle.dump(information_data, f)