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

## 実験装置を動かすための処理 (backhoe_reset.py と同じ)
if __name__ == '__main__':
    sensor_class = Astra2Functions()
    robot_actions = RobotActions(sensor_class)
    simulator_env = gym.make('hoeenv-taniguchi')
    env = gym.make('experiment', kwargs={'simulator_env': simulator_env, 'robot_actions': robot_actions})
    robot_actions.disable_tcp()
    robot_actions.safe_reset()
    #真ん中をカットする
    robot_actions.wipe_out_middle()

    ## 3Dカメラで地形を測り、観測範囲を表示 (backhoe_reset.py と同じ表示)
    time.sleep(2)  # BullEnvWrapper.reset と同じく、測定前に少し待つ
    expanded_state = env.unwrapped.update_state()
    obs = simulator_env.unwrapped.state2obs(state=expanded_state)

    matplotlib.use('TkAgg')
    dem = np.squeeze(obs['terrain'])
    plt.imshow(dem)
    plt.show()
#test
    volume = np.sum(obs['terrain']) * 0.2 * 0.2
    print(f"sum:{volume}")

