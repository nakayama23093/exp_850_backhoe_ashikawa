import gymnasium as gym
import pickle
import numpy as np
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
    # obs, info = env.reset(options ={'pile_position':(0,0)})
    
    # while not done:
    #     action = env.action_space.sample()
    #     obs, rew, terminated, truncated, info = env.step(action)
    #     done = terminated or truncated

    trajectory = [[-4.0, -8.5, 0.4], ]
    tcp=True
    # tcp=False
    robot_actions.safe_reset()
    # plt.imshow(obs)
    # plt.show()
    # sum = np.sum(obs)
    # sum = sum*0.2*0.2
    # print(f"sum:{sum}")
    # with open('./bullenvs/bullenv_exp_yamamoto/obs.pkl', 'wb') as f:
    #     pickle.dump(obs, f)
    robot_actions.shovel_trajectory(trajectory, tcp)
    robot_actions.safe_reset()