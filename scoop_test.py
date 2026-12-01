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
####################################################

if __name__ == '__main__':

    ##実験装置を動かすための処理########################
    sensor_class = Astra2Functions()
    robot_actions = RobotActions(sensor_class)
    simulator_env = gym.make('hoeenv-taniguchi-2D')
    #simulator_env = gym.make('bullenv-curve')
    env = gym.make('experiment', kwargs={'simulator_env':simulator_env, 'robot_actions': robot_actions})

    start = time.time()
    done = False
    # state = env.unwrapped.simulator_env.unwrapped.state
    # target = state[135:215, 110:180]#state[175:201, 115:175]
    # np.savetxt("./bullenvs/bullenv_exp_yamamoto/target.csv", target, delimiter=",")
    # robot_actions.safe_reset()
    robot_actions.disable_tcp()
    # obs, info = env.reset(options ={'pile_position':(0,0)})
    
    # while not done:
    #     action = env.action_space.sample()
    #     obs, rew, terminated, truncated, info = env.step(action)
    #     done = terminated or truncated

    route = [-4.0, -4.0, -8.5, -4.0, 0.4]
    tcp=True
    # robot_actions.disable_tcp()
    # tcp=False
    robot_actions.safe_reset()
    # trajectory_coords = [[-7, -7, 2], [-6, -6, 2], [-5, -5, 2], [-4, -4, 2], [-3, -3, 2.5], [-2, -2, 3], [-1, -1, 4]]
   


    # robot_actions.shovel_along_trajectory(trajectory = trajectory_coords)

    # robot_actions.execute_pitch_controlled_excavation(trajectory = trajectory_2)


    # robot_actions.trajectory_test(trajectory = trajectory_2)
    # robot_actions.safe_reset_shovel()


    # robot_actions.enable_bucket_blade_tcp() 
    # robot_actions.arm_api.set_position(300, -2.6, 300, -100, 20, 0, speed=150,wait=True)

    # for step in test_trajectory:
    #     robot_actions.execute_pitch_controlled_excavation(trajectory = step)
    #     robot_actions.safe_reset_shovel()


    # robot_actions.enable_bucket_wrist_tcp() 
    # robot_actions.arm_api.set_position(300, -2.6, 300, -180, 20, 0, speed=150,wait=True)
    # robot_actions.safe_reset()

    # path = [-0.5, -4, -1.5, -4, 0.05, 0] #[xs, xe, ys, ye, z, tilt]
    path = [-4, -4, 0.0, -4, 0.3, 0] #ど真ん中

    done = False
    path_list = []
    obs_list = []
    pitch_list = []
    forward_list = []
    data = {}

    for i in range(1):
        # if i>=1:
        #     break
        # obs, info = env.reset(options ={'pile_position':(0,0)})
        # obs_list.append(obs)

        # z = 0.15*i +1.5
        z=1.68
        path = [-4, -4, 1.0, -6, 0.0, 0]
        # path = [-5,-4,1.7,-4,z,0]

        expanded_state = env.update_state()
        obs = simulator_env.unwrapped.state2obs_dem(state=expanded_state)

        #観測範囲を画面表示
        if i<1:
            matplotlib.use('TkAgg')
            dem = np.squeeze(obs)
            plt.imshow(dem)
            plt.show()
        
        sum = np.sum(obs)
        sum = sum*0.2*0.2
        print(f"sum:{sum}")

        # sum = np.sum(obs)
        # sum = sum*0.2*0.2
        # print(f"sum:{sum}")
        # with open('./bullenvs/bullenv_exp_yamamoto/obs.pkl', 'wb') as f:
        #     pickle.dump(obs, f)

        base_env = simulator_env.unwrapped
        base_env.state = deepcopy(expanded_state)
        _v, _d = base_env._cut(path)
        # scoop_start_len = base_env.scoop_start_len
        scoop_start_len = 3.0
        print(scoop_start_len)
        pitch_s = 0
        pitch_e = 60
        hl = i*0.5
        robot_actions.auto_scoop_excavation(path = path, scoop_start_len = scoop_start_len, pitch_s = pitch_s, pitch_e = pitch_e,mode = "level_scoop")
        # robot_actions.auto_scoop_excavation_back(path = path, scoop_start_len = 1.2, pitch_s = pitch_s, pitch_e = pitch_e,mode = "level_scoop")# back_motionあり
        robot_actions.safe_reset_shovel()

        path_list.append(path)
        pitch_list.append([pitch_s,pitch_e])
        forward_list.append(hl)
    
        expanded_state = env.update_state()
        obs = simulator_env.unwrapped.state2obs_dem(state=expanded_state)
        obs_list.append(obs)

    # #観測範囲を画面表示
    matplotlib.use('TkAgg')
    dem = np.squeeze(obs)
    plt.imshow(dem)
    plt.show()

    sum = np.sum(obs)
    sum = sum*0.2*0.2
    print(f"sum:{sum}")

    data = {
            "path": path_list,
            "pitch": pitch_list,
            "forward":forward_list,
            "obs": obs_list,
    }

    sum = np.sum(obs)
    sum = sum*0.2*0.2
    print(f"sum:{sum}")
    with open('./dem_data/data_scoop_forward_2.pkl', 'wb') as f:
        pickle.dump(data, f)
    