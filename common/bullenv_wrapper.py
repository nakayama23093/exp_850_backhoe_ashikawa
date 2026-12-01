from copy import deepcopy
import gymnasium as gym
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from mpl_toolkits.mplot3d import axes3d
from matplotlib.transforms import Bbox
import time
import csv
import pickle
import numpy as np
from common.controller_functions import ControllerFunctions
from common.exp_base import ExpBase2
import threading

from common.csv_config import CsvConfig


class BullEnvWrapper(gym.Env, ExpBase2):
    def __init__(self, **kwargs):
        super().__init__()
        #print(kwargs['kwargs'])

        self.simulator_env = kwargs['kwargs']['simulator_env']
        self.robot_actions = kwargs['kwargs']['robot_actions']

        self.exp_states_history = []

        self.do_predefined_actions = deepcopy(self.simulator_env.unwrapped.params['do_predefined_actions'])
        self.simulator_env.unwrapped.set_params('do_predefined_actions', False)

        self.simulator_env.unwrapped.set_render_mode(mode="off")

        self.show_fig = True

        #self.measure_xmin, self.measure_xmax = -self.simulator_env.unwrapped.params['Tw']-1, 0 + 1
        #self.measure_ymin, self.measure_ymax = -8, self.simulator_env.unwrapped.params['Th'] + 1

        self.measure_xmin, self.measure_xmax = -14, 5
        self.measure_ymin, self.measure_ymax = -10, 10
        self.action_space = self.simulator_env.action_space
        self.observation_space = self.simulator_env.observation_space

        self.episode_count = 0

        self.projection_config = CsvConfig(csvpath = r"./csv_config/projection_parameters.csv")
        self.projection_state = self.simulator_env.unwrapped.state
        projection_thread = threading.Thread(target=self.projection_manager, daemon=True)
        projection_thread.start()


    def projection_manager(self):
        info = {}
        info_old = {}
        projection_state_old = None

        while True:
            try:
                enable = int(self.projection_config.get_param('projection_enable'))
                if enable:
                    projection_fig = plt.figure(figsize=(10.8, 10.8))
                    projection_fig.tight_layout()
                    # ax = projection_fig.add_subplot(111, projection='3d', computed_zorder=False)

                    def close_event(event):
                        self.projection_config.overwritecsv('projection_enable', " 0")

                    projection_fig.canvas.mpl_connect('close_event', close_event)
            
            except Exception as e:
                print(e)
                time.sleep(5)
                continue
            
            if not enable:
                time.sleep(5)
                continue


            while enable:
                try:
                    
                    info['fig_background'] = self.projection_config.get_param('fig_background')
                    info['ax_x'] = self.projection_config.get_param('ax_x')
                    info['ax_y'] = self.projection_config.get_param('ax_y')
                    info['ax_scale'] = self.projection_config.get_param('ax_scale')
                    info['ax_background'] = self.projection_config.get_param('ax_background')
                    
                    info['show_marker'] = int(self.projection_config.get_param('show_marker'))
                    info['show_area'] = int(self.projection_config.get_param('show_area'))
                    info['cmap'] = self.projection_config.get_param('cmap')

                    view_elev = self.projection_config.get_param('view_elev')
                    view_azim = self.projection_config.get_param('view_azim')
                    view_roll = self.projection_config.get_param('view_roll')
                    info['view'] = (view_elev, view_azim, view_roll)

                    info['focal_length'] = self.projection_config.get_param('focal_length')

                    xmin = self.projection_config.get_param('r_range_xmin')
                    xmax = self.projection_config.get_param('r_range_xmax')
                    ymin = self.projection_config.get_param('r_range_ymin')
                    ymax = self.projection_config.get_param('r_range_ymax')
                    info['R_range'] = (xmin, xmax, ymin, ymax)

                    info['plot_markersize'] = self.projection_config.get_param('plot_markersize')
                    info['plot_markeredgewidth'] = self.projection_config.get_param('plot_markeredgewidth')

                    info['area_edge_color'] = self.projection_config.get_param('area_edge_color')
                    info['area_line_width'] = self.projection_config.get_param('area_line_width')

                    if info != info_old or np.any(self.projection_state != projection_state_old):
                        # print("===============update projection==============")
                        self.update_projection(projection_fig, info)
                        info_old = deepcopy(info)
                        projection_state_old = deepcopy(self.projection_state)
                    plt.pause(0.1)
                    enable = int(self.projection_config.get_param('projection_enable'))
            
                except Exception as e:
                    print(e)
                    pass

                time.sleep(0.5)
            
            plt.close(projection_fig)
            

    def update_projection(self, fig, info):
        
        fig_background = info['fig_background']
        ax_x = info['ax_x']
        ax_y = info['ax_y']
        ax_scale = info['ax_scale']
        ax_background = info['ax_background']
        state = self.projection_state
        show_marker = info['show_marker']
        show_area = info['show_area']
        cmap = info['cmap']
        view = info['view']
        focal_length = info['focal_length']
        R_range = info['R_range']
        area_edge_color = info['area_edge_color']
        area_line_width = info['area_line_width']

        fig.axes.clear()
        fig.clear()

        print(fig.axes)


        ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
        # ax.reset_position()
        ax.set_position([ax_x, ax_y, ax_scale, ax_scale])
        print([ax_x, ax_y, ax_scale, ax_scale])
        print(ax.get_position())

        Tw = self.simulator_env.unwrapped.params['Tw']
        Th = self.simulator_env.unwrapped.params['Th']
        Ft = self.simulator_env.unwrapped.params['Ft']

        i_min, j_min = self.simulator_env.unwrapped.xy2ij(R_range[0], R_range[2], return_int=True)
        i_max, j_max = self.simulator_env.unwrapped.xy2ij(R_range[1], R_range[3], return_int=True)
        
        aspect_i_min, aspect_i_max = i_min, i_max
        aspect_j_min, aspect_j_max = j_min, j_max

        state = state[j_min:j_max, i_min:i_max]

        # fig = plt.figure(figsize=(10.8,19.2))
        # plt.tight_layout()
        fig.set_facecolor(fig_background)

        
        # ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
        # ax = fig.add_axis((0,0,1,1), projection='3d', computed_zorder=False)
        ax.set_facecolor(ax_background)

        ax.xaxis.pane.set_edgecolor(ax_background)
        ax.xaxis.pane.set_facecolor(ax_background)
        ax.yaxis.pane.set_edgecolor(ax_background)
        ax.yaxis.pane.set_facecolor(ax_background)
        ax.zaxis.pane.set_edgecolor(ax_background)
        ax.zaxis.pane.set_facecolor(ax_background)
        # ax.margins(0)  # グラフ内の余白をゼロにする
        # ax.set_box_aspect([1, 1, 1])
        

        X = np.arange(i_min, i_max)
        Y = np.arange(j_min, j_max)
        X, Y = np.meshgrid(X, Y)

        vmin, vmax = np.min(state), np.max(state)

        if cmap=='black':
            black_color = np.zeros((state.shape[0], state.shape[1], 3))  # RGBの(0, 0, 0)で黒色
            surf = ax.plot_surface(
                X, Y, state, 
                linewidth=0.5,
                antialiased=True, 
                alpha=0.9,
                vmin=vmin,
                vmax=vmax,
                edgecolor="black",
                shade=False,
                facecolors=black_color,
                )
        else:
            surf = ax.plot_surface(
                X, Y, state,
                cmap=cmap,
                linewidth=0.5,
                antialiased=True, 
                alpha=0.9,
                vmin=vmin,
                vmax=vmax,
                edgecolor="black",
                shade=False,
                )

        # ax.set_xlabel("i", labelpad=10)
        # ax.set_ylabel("j", labelpad=10)
        # ax.set_zlabel("z [m]", labelpad=10)
        ax.set_zticks(np.arange(0, int(np.max(state))+1, 1))
        ax.xaxis.set_major_locator(ticker.NullLocator())
        ax.yaxis.set_major_locator(ticker.NullLocator())
        ax.zaxis.set_major_locator(ticker.NullLocator())
        ax.xaxis.line.set_color((0, 0, 0, 0))
        ax.yaxis.line.set_color((0, 0, 0, 0))
        ax.zaxis.line.set_color((0, 0, 0, 0))
        ax.xaxis.pane.set_facecolor("black")
        ax.yaxis.pane.set_facecolor("black")
        ax.zaxis.pane.set_facecolor("black")


        # Get the test data
        X, Y, Z = axes3d.get_test_data(0.05)
 
        # Set the perspective projection with strong y-axis perspective
        ax.set_proj_type('persp', focal_length=focal_length)  # FOV = 157.4 deg
        # ax.set_title(focal_length, fontsize=10)

        ms = self.projection_config.get_param('plot_markersize')
        mw = self.projection_config.get_param('plot_markeredgewidth')

        if show_marker:
            plt.plot(175,205,marker='+',color = 'red',markersize = ms, markeredgewidth=mw)
            plt.plot(175,145,marker='+',color = 'pink',markersize = ms, markeredgewidth=mw)
            plt.plot(115,145,marker='+',color = 'lightblue',markersize = ms, markeredgewidth=mw)
            plt.plot(115,205,marker='+',color = 'yellow',markersize = ms, markeredgewidth=mw)
        

        
        if show_area:
            ## 目標範囲のインデックスを計算
            area_i_min, area_j_min = self.simulator_env.unwrapped.xy2ij(-Tw, 0, return_int=True)
            area_i_max, area_j_max = self.simulator_env.unwrapped.xy2ij(0, Th, return_int=True)
            
            ## 目標範囲の描画
            ax.bar3d( area_i_min, area_i_max,  0, area_i_max-area_i_min, area_j_max-area_j_min, 0, facecolor='green', edgecolor=area_edge_color, linewidth=area_line_width, alpha=0)

            aspect_i_min = min(aspect_i_min, area_i_min)
            aspect_i_max = max(aspect_i_max, area_i_max)
            aspect_j_min = min(aspect_j_min, area_j_min)
            aspect_j_max = max(aspect_j_max, area_j_max)

        ax.set_aspect('equal')
        ax.set_box_aspect((self.simulator_env.unwrapped.params['Md']*(aspect_i_max-aspect_i_min), self.simulator_env.unwrapped.params['Md']*(aspect_j_max-aspect_j_min), np.max(state)))

        ax.view_init(elev=view[0], azim=view[1], roll=view[2])

        # if colorbar:
        #     fig.colorbar(surf, ax=ax, label='z [m]', shrink=0.5)

        return




    def reset(self, seed:int=None, options:dict=None):

        self.episode_count += 1
        print(f"\n========== EPISODE {self.episode_count} ==========")
        self.epi_start = time.time()

        self.exp_states_history = []

        print(options)
        observation, info = self.simulator_env.reset(options=options)
        ## info has {'reset_options'}
        
        # マウンドを成形
        # self.robot_actions.make_mound()
        self.robot_actions.wipe_out()
        self.robot_actions.wipe_out()
        self.robot_actions.setup_sand_pool()
        
        ## 土砂山を配置
        x, y = self.simulator_env.unwrapped.params['POx'], self.simulator_env.unwrapped.params['POy']
        dx, dy = info['reset_options']['pile_position']

        print(f"reset pilepos : {info['reset_options']['pile_position']}")
        self.robot_actions.scoop_sand(surikiri=True)
        self.robot_actions.place_sand(x+dx, y+dy,)
        
        ##　環境を取得してシミュレーションのものを上書き
        time.sleep(2)
        expanded_state = self.update_state()
        # self.generate_figure()
        
        #self.simulator_env.unwrapped.save_state()

        #self.generate_figure()

        self.exp_states_history.append(deepcopy(expanded_state))
        
        info['exp_states'] = self.exp_states_history

        ## observationを再取得
        observation = self.simulator_env.unwrapped.state2obs(state=expanded_state)

        return (observation, info)


    def step(self, action):
        state_before = self.update_state()
        observation, reward, terminated, truncated, info = self.simulator_env.step(action)
        print(f"step {self.simulator_env.unwrapped.bullstep}: {action}")
        # # info has {'fillrate', 'states', 'actions', 'paths', 'paths_ij', 'reset_options'}

        # 実験装置で撒き出しを実行
        # for act in action:
        #     path = self.simulator_env.unwrapped.action2path(act)
        #     for route in path:
        #         self.robot_actions.execute_route(route)
        # self.robot_actions.safe_reset()

        print(info['trajectory_coords'])
        self.robot_actions.shovel_along_trajectory(trajectory = info['trajectory_coords'])
        self.robot_actions.safe_reset_shovel()

        ##　環境を取得してシミュレーションのものを上書き
        time.sleep(2)
        expanded_state = self.update_state()
        # self.generate_figure()

        info['states'] = self.exp_states_history

        ## observationを再取得
        observation = self.simulator_env.unwrapped.state2obs(state = expanded_state)

        ## rewardとfillrateを再取得
        reward = self.simulator_env.unwrapped.reward_func_cut(state = expanded_state, state_before = state_before, path = info['paths'][-1])
        
        # info['fillrate'] = fillrate

        if truncated or terminated:
            if self.do_predefined_actions:
                observation, info = self.do_predefined_step()
                # fillrate = self.simulator_env.unwrapped.calc_fillrate(expanded_state)
                reward = info['fillrate']
            epi_end = time.time()
            print(f"\nEpisode {self.episode_count}:")
            print(f" - Fillrate: {info['fillrate']}")
            print(f" - Reward  : {reward}")
            print(f" - Time    : {int((epi_end - self.epi_start)//60)}min {int((epi_end - self.epi_start)%60)}sec")

        return (observation, reward, terminated, truncated, info)


    def do_predefined_step(self):
        bullstep = self.simulator_env.unwrapped.bullstep
        observation, info = self.simulator_env.unwrapped.predefined_step()
        # info has {'fillrate', 'states', 'actions', 'paths', 'paths_ij', 'reset_options'}

        paths = info['paths'][bullstep:]
        for path in paths:
            for route in path:
                self.robot_actions.shovel_route(route)
        
        expanded_state = self.update_state()
        # self.generate_figure()

        self.robot_actions.safe_reset()

        info['states'] = self.exp_states_history

        ## observationを再取得
        observation = self.simulator_env.unwrapped.state2obs(state=expanded_state)

        ## 充填率を再計算
        fillrate = self.simulator_env.unwrapped.calc_fillrate(expanded_state)
        info['fillrate'] = fillrate

        return (observation, info)
    
    def update_state(self):
        ##　状態を取得してシミュレーションのものを上書き
        exp_state = self.measure()
        expanded_state = self.state_override(exp_state)
        self.exp_states_history.append(deepcopy(expanded_state))
        self.projection_state = deepcopy(expanded_state)
        return expanded_state

    def make_mound(self):
        self.simulator_env.unwrapped.reset()
        self.simulator_env.unwrapped.state = self.simulator_env.unwrapped._sweep()
        self.robot_actions.make_mound()


    def steps_with_routes(self, routes):
        """
        !! 非同期
        routes = [[xs, xe, ys, ye, z, tilt], [xs, xe, ys, ye, z, tilt], ...]
        から撒き出しを実行
        """

        for route in routes:
            self.robot_actions.shovel_route(route)

        self.robot_actions.safe_reset()


    def render(self):
        self.simulator_env.unwrapped.render()
    

    def set_seed(self, seed:int):
        self.simulator_env.unwrapped.set_seed(seed)
    

    def state_override(self, exp_state):
        """
        シミュレーション上にある状態を測定値で上書きする
        """

        ## 状態の形式を揃えたい
        i_min, j_min = self.simulator_env.unwrapped.xy2ij(self.measure_xmin, self.measure_ymin)

        for j in range(exp_state.shape[0]):
            for i in range(exp_state.shape[1]):
                self.simulator_env.unwrapped.state[j_min+j, i_min+i] = exp_state[j, i]
        
        expanded_state = deepcopy(self.simulator_env.unwrapped.state)
        return expanded_state


    def measure(self):
        
        # sensor_delay = self.csvconfig.get_param('sensor_internal_delay')
        # save_dir = self.csvconfig.get_param('current_save_dir')
        Md = self.simulator_env.unwrapped.params['Md']
        exp_state = self.robot_actions.sensor.measure_sand_astra2(
            Md, 
            self.measure_xmin, 
            self.measure_xmax, 
            self.measure_ymin, 
            self.measure_ymax, 
            shutter_speed=1.0
            )
        
        return exp_state
    

    def place(self, pile_x, pile_y):
        self.robot_actions.scoop_sand(surikiri=True)
        self.robot_actions.place_sand(pile_x, pile_y)

    
    def wipe_field_side(self):
        # self.robot_actions.wipe_field_side()
        pass


    def show_state_3d(
        self, 
        state=None, 
        show=True, 
        range_xy=None, 
        show_area=True, 
        cmap='plasma_r', 
        adaptive_cmap=False, 
        colorbar=True, 
        view=(30, 40, 0)
        ) -> "(fig, ax)":
    
            fig, ax = self.simulator_env.unwrapped.show_state_3d(state, show, range_xy, show_area, cmap, adaptive_cmap, colorbar, view)
            return fig, ax
    

    def generate_figure(self, show=True):
        """
        更新後のfigを作成すると同時にバッファに追加する
        """

        state = self.simulator_env.unwrapped.state
        information = {
                'paths_ij_history':self.simulator_env.unwrapped.paths_ij_history
                }
        fig, ax = self.simulator_env.unwrapped.utils.show_state(
            state, 
            reverse=True, 
            show=False, wait=False, 
            information=information, 
            buffer=True
            )
        
        fig.canvas.manager.set_window_title('BullEnv - Experiment render')
    
        if self.show_fig:
            plt.pause(0.1)
        
        return fig, ax
    

    def save_animation(self, path='./operation.gif', video_length=-1):
        """
        アニメーションを保存する
        path : 保存先のパス
        video_length : アニメーションの長さ[s]。-1でコンフィグの値を使用。pileNoneで指定なし。
        """
        self.simulator_env.unwrapped.save_animation(path, video_length)


    def imitation_control(self):
        """
        ゲームコントローラーでアームを手動操作する
        """
        status = None
        self.controller = ControllerFunctions()
        self.controller.initialize_controller()
        self.robot_actions.initialize_xarm()
        #self.goto_safe()
        self.robot_actions.arm_api.set_mode(mode=5) #cartesian velocity control mode
        self.robot_actions.arm_api.set_state(0)


        status = None
        while True:
            status = self.controller.get_controller_status()
            Xv, Yv = np.sign(status['LY'])*(status['LY']**2), -1*np.sign(status['LX'])*(status['LX']**2)
            Zv = np.sign(-status['LT'] + status['RT'])*(-status['LT'] + status['RT'])**2

            rv, pv = np.sign(status['RX'])*(status['RX']**2)/2, np.sign(status['RY'])*(status['RY']**2)/2
            #rv, pv = -status['RX'], 0
            yv = status['LB'] - status['RB']

            
        
            if status['START'] and status['BACK']:
                """終了"""
                break
            

            elif status['LB'] and status['RB']:
                """環境のリセット"""
                self.robot_actions.arm_api.set_mode(0)#joint position control mode:位置制御
                self.robot_actions.arm_api.set_state(0)
                # self.robot_actions.scoop_sand(surikiri=True)
                # self.robot_actions.place_sand_shape(shape='x_wide')
                # quit()
                self.reset(options ={'pile_position':(0,0)})
                self.robot_actions.set_tool(attachment = "bucket")
                self.robot_actions.arm_api.set_mode(mode=5)#cartesian velocity control mode 
                self.robot_actions.arm_api.set_state(0)

            elif status['BACK']:
                """SDKエラーを解消"""
                self.robot_actions.arm_api.set_allow_approx_motion(on_off=True)
                self.robot_actions.arm_api.set_mode(mode=5) #cartesian velocity control mode
                self.robot_actions.arm_api.set_state(0)
            
            elif status['START']:
                """アームを初期位置にリセット"""
                self.robot_actions.absolute_control(X=219, Y=-2.6, Z=450, roll=-180, pitch=0, yaw=0, speed_factor=2)

            elif status['LOGI']:
                """アームのX,Y,Z,R,P,Yをprint"""
                _, position = self.robot_actions.arm_api.get_position()
                position=self.corrd_headXYZ2blade(hX=position[0], hY=position[1], hZ=position[2])
                position=self.corrd_XYZ2xyz(position[0], position[1], position[2])
                print(position)
                print("====================================================================================================")
                print("mode==imitation control")
                self.imitation_control2()
                break
            
            elif status['B']:
                """角度のみリセット"""
                self.robot_actions.absolute_control(roll=-180, pitch=0, yaw=0, speed_factor=0.5)
            
            elif status['Y']:
                """ブレードを持ち上げる"""
                _, _, blade_Z = self.corrd_xyz2XYZ(0, 0, 5)
                _, _, Z = self.corrd_blade2headXYZ(0, 0, blade_Z)
                self.robot_actions.absolute_control(Z=Z,speed_factor=1.5,pitch=0,roll=-180,yaw=0)


            elif status['X']:
                """ブレード先端を(マウンド高さ+浮かせる高さ)mに設定"""
                _, _, blade_Z = self.corrd_xyz2XYZ(0, 0, 0.6)
                _, _, Z = self.corrd_blade2headXYZ(0, 0, blade_Z)
                self.robot_actions.absolute_control(Z=Z)

            elif status['A']:
                """ブレード先端をz=(マウンド高さ)mに設定"""
                _, _, blade_Z = self.corrd_xyz2XYZ(0, 0, 0.4)
                _, _, Z = self.corrd_blade2headXYZ(0, 0, blade_Z)
                self.robot_actions.absolute_control(Z=Z)

            else:
                self.robot_actions.relative_control(Xv, Yv, Zv, rv, pv, yv)
            
            time.sleep(0.05)


        self.controller.close_window()
        self.robot_actions.arm_api.set_mode(mode=0)
        self.robot_actions.arm_api.set_state(0)
    
    def imitation_control2(self):
        """
        ゲームコントローラーでアームを手動操作する
        """
        status = None
        self.controller = ControllerFunctions()
        self.controller.initialize_controller()
        self.robot_actions.initialize_xarm()
        #self.goto_safe()
        step = 1
        done = False
        action_row = []
        obs_row = []
        angle_origin = 0
        self.robot_actions.arm_api.set_mode(0)#joint position control mode:位置制御
        self.robot_actions.arm_api.set_state(0)
        self.robot_actions.set_tool(attachment = "bucket")
        self.robot_actions.safe_reset()
        time.sleep(6)
        expanded_state = self.update_state()
        # matplotlib.use('TkAgg')
        # dem = np.squeeze(obs)
        # plt.imshow(dem)
        # plt.show()
        # self.generate_figure()
        obs = self.simulator_env.unwrapped.state2obs_dem(state=expanded_state)
        # print(obs.shape)
        obs_row.append(obs)
        self.robot_actions.move_arm(anchor="bucket", x=-4, y=2.5, z=5, roll=0, speed=100, wait=True)
        self.robot_actions.move_arm(anchor="bucket", x=-4, y=2.5, z=0.6, roll=0, speed=100, wait=True)
        self.robot_actions.arm_api.set_mode(mode=5)#cartesian velocity control mode 
        self.robot_actions.arm_api.set_state(0)
        status = None
        angle_pre = 0
        angle_set = False
        angle = 0
        while not done:
            status = self.controller.get_controller_status()
            Xv, Yv = np.sign(status['LY'])*(status['LY']**2), -1*np.sign(status['LX'])*(status['LX']**2)
            #Zv = np.sign(-status['LT'] + status['RT'])*(-status['LT'] + status['RT'])**2
            Zv,rv,pv=0, 0, 0
            yv = status['LB'] - status['RB']
            
            _, position = self.robot_actions.arm_api.get_position()
            yaw = position[5]
            print("yaw",yaw)
            
        
            if status['START'] and status['BACK']:
                """終了"""
                
                break
            
            elif status['HATX'] == 1:
                _, blade_Y, _ = self.corrd_xyz2XYZ(0, 0, 0.4)
                _, Y, _ = self.corrd_bucket2headXYZ(0, blade_Y, 0)
                self.robot_actions.absolute_control(Y=Y,speed_factor=1.5,pitch=0,roll=-180)
            
            elif status['HATX'] == -1:
                _, blade_Y, _ = self.corrd_xyz2XYZ(-12, -12, 0.4)
                _, Y, _ = self.corrd_bucket2headXYZ(0, blade_Y, 0)
                self.robot_actions.absolute_control(Y=Y,speed_factor=1.5,pitch=0,roll=-180)

            elif status["LT"] and status["RT"]:
                
                _, position = self.robot_actions.arm_api.get_position()
                angle=position[5]
                position=self.corrd_headXYZ2bucket(hX=position[0], hY=position[1], hZ=position[2])
                position=self.corrd_XYZ2xyz(position[0], position[1], position[2])
                z = position[2]
                print(position,angle)
                s = [-position[0],-position[1]]
                angle = -angle
                
                length = input("3m以上の掘削長さを入力してください:")
                r = float(length)
                angle = np.deg2rad(angle)
                
                ex, ey = s[0] + r*np.sin(angle), s[1] - r*np.cos(angle) 
                e = [ex,ey]
                print(s,angle,e)
                if ex<-8 or ex>0:
                    print("xe is out of range!!!")
                elif ey<-4 or ey>2:
                    print("ye is out of range!!!")
                else:
                    print("e is in range")
                    self.robot_actions.arm_api.set_mode(0)#joint position control mode:位置制御
                    self.robot_actions.arm_api.set_state(0)
                    path = [s[0], e[0], s[1], e[1], z, z]
                    scoop_start_len = 2.7
                    self.robot_actions.auto_scoop_excavation(path = path, scoop_start_len = scoop_start_len, pitch_s = 0, mode = "scoop")
                    self.robot_actions.safe_reset_shovel()
                    # self.robot_actions.safe_reset()
                    time.sleep(3)
                    expanded_state = self.update_state()
                    # self.generate_figure()
                    obs = self.simulator_env.unwrapped.state2obs_dem(state=expanded_state)
                    
                    print(step)
                    self.robot_actions.arm_api.set_mode(mode=5)#cartesian velocity control mode 
                    self.robot_actions.arm_api.set_state(0)
                    path = np.array(path,dtype=np.float32)
                    path = list(path)
                    print(path)
                    action_row.append(path)
                    obs_row.append(obs)
                    print('step===',step)
                    self.robot_actions.arm_api.set_mode(mode=5)#cartesian velocity control mode 
                    self.robot_actions.arm_api.set_state(0)
                    with open("./dem_data/obs_data.pkl",'wb') as f:
                        pickle.dump(obs_row,f)
                    with open("./dem_data/action_data.pkl",'wb') as f:
                        pickle.dump(action_row,f)
                    step += 1

            elif status['HATY'] :
                _, position = self.robot_actions.arm_api.get_position()
                angle=position[5]
                #print(position)
                position=self.corrd_headXYZ2blade(hX=position[0], hY=position[1], hZ=position[2])
                position=self.corrd_XYZ2xyz(position[0], position[1], position[2])
                #print(position,angle)
                s = [-position[0],-position[1]]
                xe = s[0]-np.tan(np.radians([angle]))*(12-s[1])
                xe=xe[0]
                print(s,angle,xe)
                

            elif status['LB'] and status['RB']:
                """環境のリセット"""
                self.robot_actions.arm_api.set_mode(0)#joint position control mode:位置制御
                self.robot_actions.arm_api.set_state(0)
                self.reset()
                self.robot_actions.set_tool(attachment = "bucket")
                self.robot_actions.safe_reset()
                step = 1
                obs_row = []
                action_row = []
                time.sleep(4)
                expanded_state = self.update_state()
                self.generate_figure()
                obs = self.simulator_env.unwrapped.state2obs_dem(state=expanded_state)
                
                obs_row.append(obs)
                self.robot_actions.arm_api.set_mode(mode=5)#cartesian velocity control mode 
                self.robot_actions.arm_api.set_state(0)

            elif status['BACK']:
                """SDKエラーを解消"""
                self.robot_actions.arm_api.set_allow_approx_motion(on_off=True)
                self.robot_actions.arm_api.set_mode(mode=5) #cartesian velocity control mode
                self.robot_actions.arm_api.set_state(0)
            
            elif status['START']:
                """ 状態の保存（まだできてない）"""
                self.robot_actions.arm_api.set_mode(0)#joint position control mode:位置制御
                self.robot_actions.arm_api.set_state(0)
                self.robot_actions.safe_reset()
                time.sleep(3)
                expanded_state = self.update_state()
                self.generate_figure()
                observation = self.simulator_env.unwrapped.state2obs_dem(state=expanded_state)
                reward, fillrate = self.simulator_env.unwrapped.reward_func(expanded_state)
                print(fillrate)
                self.robot_actions.arm_api.set_mode(mode=5)#cartesian velocity control mode 
                self.robot_actions.arm_api.set_state(0)
                step += 1
                with open("./controller_data/obs_data.csv",mode="a") as f:
                    writer = csv.writer(f)
                    writer.writerows(expanded_state)
                if step ==8:
                    done = True
                    print('step===',step)

            elif status['LOGI']:
                """bladeを始点座標に移動"""
                self.robot_actions.arm_
                self.robot_actions.arm_api.set_mode(0)#joint position control mode:位置制御
                self.robot_actions.arm_api.set_state(0)
                self.robot_actions.set_tool(attachment = "blade")
                self.robot_actions.arm_api.set_mode(mode=5)#cartesian velocity control mode 
                self.robot_actions.arm_api.set_state(0)

            elif status['Y']:
                """向いてる向きに直進"""
                _, position = self.robot_actions.arm_api.get_position()
                angle=position[5]
                #print(position)
                position=self.corrd_headXYZ2blade(hX=position[0], hY=position[1], hZ=position[2])
                position=self.corrd_XYZ2xyz(position[0], position[1], position[2])
                print(position,angle)
                s = [-position[0],-position[1]]
                xe = s[0]-np.tan(np.radians([angle]))*3
                xe=xe[0]
                self.robot_actions.arm_api.set_mode(0)#joint position control mode:位置制御
                self.robot_actions.arm_api.set_state(0)
                if xe>0 or xe<-12:
                    print("xe is out of range!!!")
                elif s[1]>7:
                    self.robot_actions.move_arm(anchor="blade", x=xe, y=8, z=5, roll=0, speed=100, wait=True)
                    self.robot_actions.safe_reset()
                    time.sleep(5)
                    expanded_state = self.update_state()
                    self.generate_figure()
                    obs = self.simulator_env.unwrapped.state2obs_dem(state=expanded_state)
                    reward, fillrate = self.simulator_env.unwrapped.reward_func(expanded_state)
                    print(step)
                    self.robot_actions.arm_api.set_mode(mode=5)#cartesian velocity control mode 
                    self.robot_actions.arm_api.set_state(0)
                    obs_row.append(obs)
                    path = [s[0]+6,xe+6]
                    path = np.array(path,dtype=np.float32)
                    #path = list(path)
                    #action_row.append(path)
                    if step ==8:
                        done = True
                        print('step===',step)
                        print(fillrate)
                        self.robot_actions.arm_api.set_mode(mode=5)#cartesian velocity control mode 
                        self.robot_actions.arm_api.set_state(0)
                        with open("./controller_data/obs_data_curve.pkl",'wb') as f:
                            pickle.dump(obs_row,f)
                        with open("./controller_data/action_data_curve.pkl",'wb') as f:
                            pickle.dump(action_row,f)
                    step += 1
                    print(len(obs_row))
                    print(action_row)
                else:
                    if step <= 2:
                        self.robot_actions.move_arm(anchor="blade", x=xe, y=s[1]+3.0, z=0.6, roll=angle, speed=50, wait=True)
                    else:
                        self.robot_actions.move_arm(anchor="blade", x=xe, y=s[1]+3.0, z=0.4, roll=angle, speed=50, wait=True)
                    if s[1]<-9:
                        action_row.append(s[0]+6)
                    angle_s = angle - angle_origin    
                    action_row.append(angle_s)
                    angle_origin = angle
                    angle_set =False
                self.robot_actions.arm_api.set_mode(mode=5)#joint position control mode:位置制御
                self.robot_actions.arm_api.set_state(0)
                    
                    

            elif status['X']:
                """ブレード先端を(マウンド高さ+浮かせる高さ)mに設定"""
                _, _, blade_Z = self.corrd_xyz2XYZ(0, 0, 0.6)
                _, _, Z = self.corrd_blade2headXYZ(0, 0, blade_Z)
                self.robot_actions.absolute_control(Z=Z)

            elif status['B']:
                """ブレード先端をz=(マウンド高さ)mに設定"""
                _, _, blade_Z = self.corrd_xyz2XYZ(0, 0, 0.4)
                _, _, Z = self.corrd_blade2headXYZ(0, 0, blade_Z)
                self.robot_actions.absolute_control(Z=Z)

            else:
                self.robot_actions.relative_control(Xv, Yv, Zv, rv, pv,yv)
                

            time.sleep(0.05)


        #self.controller.close_window()
        self.robot_actions.arm_api.set_mode(mode=0)
        self.robot_actions.arm_api.set_state(0)


    def calibration(self):
        """
        3Dカメラとプロジェクションのキャリブレーション用パターンを作成
        """
        self.robot_actions.wipe_out()
        self.robot_actions.wipe_out()

        # self.robot_actions.make_square(x1=0, y1=-6, x2=-6, y2=-6)
        # self.robot_actions.make_square(x1=-14, y1=-6, x2=-6, y2=-6)
        # self.robot_actions.make_square(x1=-12, y1=-6, x2=-12, y2=0)
        # self.robot_actions.make_square(x1=-12, y1=6, x2=-12, y2=0)
        # self.robot_actions.make_square(x1=0, y1=-6, x2=0, y2=0)
        # self.robot_actions.make_square(x1=0, y1=6, x2=0, y2=0)
        # self.robot_actions.make_square(x1=0, y1=6, x2=-6, y2=6)
        # self.robot_actions.make_square(x1=-14, y1=6, x2=-6, y2=6)
        self.robot_actions.safe_reset()
        self.robot_actions.sensor.start_pipeline()
        
        print("Measurering flat surface for Astra2 calibration")
        print("Warm up ... Please wait for 20 seconds.")
        time.sleep(20)
        print("measureing ...")
        self.robot_actions.sensor.save_offset_array()
        
        self.robot_actions.make_cross(x=-10, y=-5)
        self.robot_actions.make_cross(x=0, y=-5)
        self.robot_actions.make_cross(x=-10, y=5)
        self.robot_actions.make_cross(x=0, y=5)

        """self.robot_actions.make_square(x=-12, y=-6)
        self.robot_actions.make_point(x=0, y=6)
        self.robot_actions.make_point(x=-12, y=6)"""
        self.robot_actions.safe_reset()

