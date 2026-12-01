"""
BullEnv 2024 Base MASTER
created      : 2024/07/26 by Nakayama Tatsuya 
forked from  : nfs/nakayama/inherit/bullenv_2024/bullenv_2024_master_0926/

final update : 2024/09/26 by *

2024/09/21 継承構造を変更
2024/09/21 多項式近似関数による土砂山生成を追加
2024/09/21 レンダリングの間引きによる高速化を実装

2024/09/22 get_target_state()を追加
2024/09/22 パラメータ do_predefined_step を実装
2024/09/22 差分obsevationや形状一致度計算のために initial_state を保存する
2024/09/22 差分Observetionの実装
2024/09/22 show_state_3d()を実装

2024/09/26 アダプティブ目標範囲の実装
2024/09/26 パラメータの再設定関数 set_params() を追加

--やること--
・分散報酬の再検討

"""

import gymnasium as gym

import numpy as np
import random
import math
import csv
import time
from copy import deepcopy

from .bullenv_utils import Utils

## C++自作ライブラリ
from .cpplib import slopup
from .cpplib import cip
from .cpplib import step_forward
from .cpplib import cip_fix


class BullEnvBase(gym.Env):
    metadata = {'render_modes': ['off', 'realtime', 'onstep', 'bufferonly'], 'render_fps': 1}
    def __init__(self, task='push', **kwargs):
        super().__init__()
        self.task = task

        """utilsの設定"""
        self.utils = Utils(params=self.params)
        ## utils contains xy2ij(), rotate_ij(), render(), save_animation(), show_state_in_step(), show_state()
        self.xy2ij = self.utils.xy2ij
        self.rotate_ij = self.utils.rotate_ij

        """gymnasiumのための処理"""
        ## obs空間を設定
        self.state = self._sweep()
        if self.task != 'cut':
            self._make_ini_sand()

        self.state, _, _ = self._slopup(self.state, 0)
        self.initial_state = deepcopy(self.state)
        # obs = self.state2obs()
        # self.observation_space = gym.spaces.box.Box(low=-np.inf, high=np.inf, shape=obs.shape, dtype=np.float32)

        ## action空間を設定
        self.action_space = self.return_action_space_cut()
        
        ## rewardの範囲を設定
        self.reward_range = [-np.inf, np.inf]


        """初期処理"""
        if self.params['use_experimental_pile_generator']:
            ## 土砂山生成のための準備
            self.standard_regression_dist, self.standard_regression_volume = self._initialize_experimental_pile_generator()
        
        self.bullstep = 0  ## ステップ関数が実行されたカウント。
        self.push_num = 0  ## push関数が実行されたカウント。
        self.states_history = []  ## 状態の履歴。infoとして渡す。
        self.reset_options = {}  ## リセット時のオプション。infoとして渡す。
        self.step_end_frames = [] ## ステップ完了時のフレームを保存するリスト
        self.choice=False
        ## infoとして渡す履歴。
        self.actions_history = []
        self.paths_history = []
        self.paths_ij_history = []
        self.paths_z_history = []
        self.current_volumes_history = []
        self.total_volumes_history = []
        self.total_volume = 0.0
        self.trajectory_coords_history = []
        
        self.previous_total_sand_volume = 0.0

        self.previous_actions = None  ## ひとつ前のエピソードのアクションの履歴。wandb記録用。
        self.pile_volume = None


        ## レンダリングの設定
        if 'render_mode' in kwargs:
            self.utils.render_mode = kwargs['render_mode']
        else:
            self.utils.render_mode = 'off'

    def cip_test(self,angle):
       self.state = cip.cip(self.state, angle)

    def reset(self, seed:int=None, options:dict=None):
        """
        環境をリセットし，基礎マウンドと土砂山を配置する。
        options['pile_position']=(dx, dy)が存在すればその位置に土砂山を配置する。
        """
        if seed is not None:
            self.set_seed(seed)
        
        ## 環境をリセット
        self.state = self._sweep()
        if self.task != 'cut':
            self._make_ini_sand()

        if type(options) is not dict:
            options = {}
        options = self.determine_reset_options(options)
        
        # self.pile_volume = self._mount_place(dx=options['pile_position'][0], dy=options['pile_position'][1], volume=options['pile_volume'])
        # self.state, _ = self._slopup(self.state, 0)
        # self.pile_volume = self._mount_place_capsule(dx=options['pile_position'][0], dy=options['pile_position'][1], vertical_long = 3.4282, volume = 3.3721)
        self.pile_volume = self._mount_place(dx=options['pile_position'][0], dy=options['pile_position'][1], volume=options['pile_volume'])
        self.state, _, _ = self._slopup(self.state, 0)
        self.reset_options = deepcopy(options)

        ## 環境情報をリセット
        self.bullstep = 0
        self.push_num = 0
        self.total_volume=0.0
        self.states_history = [deepcopy(self.state)]
        self.step_end_frames = [] # フレームリストをリセット
        self.actions_history = []
        self.paths_history = []
        self.paths_ij_history = []
        self.paths_z_history = []
        self.current_volumes_history = []
        self.total_volumes_history = []
        
        initial_sand_volume = np.sum(self.state - self.initial_state) * (self.params['Md']**2)
        self.previous_total_sand_volume = initial_sand_volume

        # 最初は「前回」がないので 0 (中心) で埋める
        self.prev_action = np.zeros(3, dtype=np.float32)

        ## observationを生成
        observation = self.state2obs()

        ## レンダリング
        self.utils.animation_buffer = []
        if self.utils.render_mode == 'realtime' or self.utils.render_mode == 'onstep':
            self.utils.show_state(state=self.state, show=True)
        if self.utils.render_mode == 'bufferonly':
            # ステップ完了時のフレームを保存
            self.step_end_frames.append(self.utils.show_state(state=self.state, show=False, return_img=True))

        info = {'reset_options':self.reset_options}

        peak_idx_cur = np.unravel_index(np.argmax(self.state), self.state.shape)
        self.peak_height_fst= self.state[peak_idx_cur]
        
        return (self.state2obs(self.state), info)


    def step(self, action):
        """
        環境を1ステップ進める。
        action : np.ndarray
        """

        if self.task == 'cut':
            ## pathの生成
            if self.params.get('use_polar_action', False):
                paths = self.action2path_cut_polar(action) # 極座標
            else:
                paths = self.action2path_cut_xyz(action) # デカルト座標

            path = paths[0] # 単一パスを取り出す
            
            self.paths_history.append(deepcopy(paths))
            self.paths_ij_history.append(deepcopy([[self.xy2ij(p[0], p[2]), self.xy2ij(p[1], p[3])] for p in paths]))
            self.paths_z_history.append(deepcopy([p[4] for p in paths]))
            
            
            # ターゲット位置 (xs, ys, z)
            target_pos = [path[0], path[2], path[4]]
        
            # 機体位置を定義 
            machine_x = path[1]
            machine_y = path[3]

            # 観測範囲内かどうかの判定
            # is_out_of_obs = not self._is_in_observation_area(path[0], path[2])
        
            
            # 開始地点のめり込み判定
            start_i, start_j = self.xy2ij(path[0], path[2], return_int=True)
            is_collided = False
            # if 0 <= start_i < self.state.shape[1] and 0 <= start_j < self.state.shape[0]:
            #     if path[4] < self.state[start_j, start_i]:
            #         is_collided = True
            
            # 接触判定
            # is_collided = is_collided or self._check_arm_collision(target_pos = target_pos, machine_pos=[machine_x, machine_y])
            
            ##　掘削
            self.state_before_cut = deepcopy(self.state)
            
            if is_collided or path[4] < 0.0:
                # 接触または観測範囲外の場合は掘削キャンセル（空振り）
                cut_volume = 0.0
                pushing_distance = 0.0
                self.trajectory_coords_history.append([])
            else:
                # 通常通り掘削
                cut_volume, pushing_distance = self._cut(path) # pathは単一パス
                
            self.total_volume += cut_volume
            self.current_volumes_history.append(cut_volume)
            self.total_volumes_history.append(self.total_volume)

            ## 環境情報の更新
            self.bullstep += 1
            observation = self.state2obs()
            
            # # 次のステップの観測として使うため、メンバ変数に保存
            self.prev_action = np.array(action, dtype=np.float32).reshape(3,)
            
            # reward = self.total_volume
            reward = self.reward_func_cut(state=deepcopy(self.state), state_before=self.state_before_cut, 
                                          cut_volume=cut_volume, total_volume=self.total_volume, path=path,
                                          pushing_distance=pushing_distance)
            # reward = self.reward_func_cut(state=deepcopy(self.state), state_before=self.state_before_cut, 
            #                               cut_volume=cut_volume, total_volume=self.total_volume, path=path)
            
            self.states_history.append(deepcopy(self.state))
            self.actions_history.append(deepcopy(action))

            ##　終了判定
            
            
            # 報酬条件と同じ判定ロジックを定義
            peak_height_cur = np.max(self.state_before_cut)
            # 報酬が得られる下限値
            reward_threshold = peak_height_cur - 1.00
            
            # 選択した高さがしきい値を下回っているか判定
            is_too_low = path[4] < reward_threshold
            
            
            # A. タスク達成（目標量を掘った）による終了判定
            terminated_by_task = self.is_terminated_cut(total_volume=self.total_volume)
            
            # B. 時間切れ（最大ステップ数）による打ち切り判定
            truncated_by_time = self.is_truncated_cut()
            
            # --- 3. 最終的なフラグの確定 ---
            
            # terminated (終了) は、「タスク達成」または「接触事故(失敗)」の場合に True
            terminated = terminated_by_task #or is_collided
            
            # truncated (打ち切り) は、「時間切れ」の場合に TrueS
            # (ただし、事故で terminated になった場合は truncated は False にするのが一般的です)
            truncated = truncated_by_time and not terminated
            
            trajectory_for_this_step = self.trajectory_coords_history[-1] if self.trajectory_coords_history else []

            info = { 
                'current_cut_volume': cut_volume, 
                'total_volume': self.total_volume,
                'current_state': deepcopy(self.state), # 現在のステップの地形状態をinfoに追加
                'is_collided': is_collided,  #接触判定の結果
                # 'is_out_of_obs': is_out_of_obs #観測範囲外判定の結果
                'trajectory_coords': trajectory_for_this_step
            }
        
        else: # self.task == 'push' (従来の押土タスク)
            paths = self.action2path(action)
            for path in paths:
                self._push(path)
            
            self.bullstep += 1
            observation = self.state2obs()
            reward, fillrate = self.reward_func(deepcopy(self.state))
            terminated = self.is_terminated()
            truncated = self.is_truncated()
            info = {'fillrate': fillrate}

        if terminated or truncated:
            if hasattr(self, 'actions_history'):
                self.previous_actions_history = deepcopy(self.actions_history)
            # エピソード終了時に、画像保存に必要な情報をinfoに追加
            info['states'] = self.states_history
            info['paths_ij'] = self.paths_ij_history
            if self.task == 'cut':
                info['trajectory_coords_history'] = self.trajectory_coords_history

            # if self.params['do_predefined_actions']:
            #     observation, info = self.predefined_step()
        return (self.state2obs(self.state), reward, terminated, truncated, info)
    
    def step_summit_path(self, paths):
        """
        環境を1ステップ進める。
        action : np.ndarray
        """
        if self.task == 'cut':
            ## pathの生成
            path = paths[0] # 単一パスを取り出す
            
            self.paths_history.append(deepcopy(paths))
            self.paths_ij_history.append(deepcopy([[self.xy2ij(p[0], p[2]), self.xy2ij(p[1], p[3])] for p in paths]))
            self.paths_z_history.append(deepcopy([p[4] for p in paths]))

            ##　掘削
            self.state_before_cut = deepcopy(self.state)
            cut_volume = self._cut(path) # 単一パスを渡す
            
            self.total_volume += cut_volume

            self.current_volumes_history.append(cut_volume)
            self.total_volumes_history.append(self.total_volume)


            ## 環境情報の更新
            self.bullstep += 1

            observation = self.state2obs()
            reward = self.reward_func_cut(state=deepcopy(self.state), state_before=self.state_before_cut, 
                                          cut_volume=cut_volume, total_volume=self.total_volume, path=path)
            
            self.states_history.append(deepcopy(self.state))

            ##　終了判定
            # 終了判定は総掘削量(total_volume)にのみ依存するため、不要な引数(cut_volume)を削除します。
            terminated = self.is_terminated_cut(total_volume=self.total_volume)
            truncated = self.is_truncated_cut()
            
            info = { 
                'current_cut_volume': cut_volume, 
                'total_volume': self.total_volume,
                'current_state': deepcopy(self.state) # 現在のステップの地形状態をinfoに追加
            }

        if terminated or truncated:
            # エピソード終了時に、画像保存に必要な情報をinfoに追加
            info['states'] = self.states_history
            info['paths_ij'] = self.paths_ij_history

        return (observation, reward, terminated, truncated, info)
    
    def get_step_end_frames(self):
        """ステップ完了時のフレーム画像のリストを返す"""
        return self.step_end_frames


    def predefined_step(self):
        """事前に定義されたアクションの実行"""
        predefined_actions = self.params['predefined_actions']

        for action in predefined_actions:
            ## pathの生成
            paths = self.action2path(action)
            ## -> list of path : [[xs, xe, ys, ye, z, tilt], ...]
            self.paths_history.append(deepcopy(paths))
            self.paths_ij_history.append(deepcopy([[self.xy2ij(path[0], path[2]), self.xy2ij(path[1], path[3])] for path in paths]))

            ##　押しだし
            for path in paths:
                self._push(path)

            self.states_history.append(deepcopy(self.state))
            self.actions_history.append(deepcopy(action))

        fillrate = self.calc_fillrate(deepcopy(self.state))
        observation = self.state2obs()
        info = {'fillrate': fillrate, 'states':self.states_history, 'actions':self.actions_history,
                'paths':self.paths_history, 'paths_ij':self.paths_ij_history, 'reset_options':self.reset_options}

        return (observation, info)


    def render(self):
        """
        直近のエピソードのアニメーションを表示する。
        事前にset_render_mode()を使用してレンダリングモードを設定しておく。
        """
        self.utils.render()


    def set_render_mode(self, mode='realtime'):
        """
        アニメーションの表示モードを切り替え
        mode : 
            'off' : レンダリングしない。
            'realtime' : リアルタイムでアニメーションを表示。render()やsave_animation()が使用可能。
            'onstep' : 押土の前後のみアニメーションを表示。render()やsave_animation()が使用可能。
            'bufferonly' : リアルタイムのレンダリングをshow()せずにバッファに保存。render()やsave_animation()が使用可能。
        """
        if mode not in self.metadata['render_modes']:
            print(f"[BullEnv Base] mode must be in {self.metadata['render_modes']}")
        self.utils.render_mode = mode


    def save_animation(self, path='./operation.gif', video_length=-1, save_frames=False):
        """
        アニメーションを保存する
        path : 保存先のパス
        video_length : アニメーションの長さ[s]。-1でコンフィグの値を使用。Noneで指定なし。
        save_frames : Trueでアニメーションの各フレームを画像として保存する
        """
        # save_framesがTrueの場合、ステップ完了時のフレームを渡す
        frames_to_save = self.step_end_frames if save_frames else None
        self.utils.save_animation(
            path, video_length, save_frames=save_frames, image_list=frames_to_save
        )


    def set_seed(self, seed:int):
        """
        環境内乱数シードの固定。
        サブプロセスでの実行時は環境ごとにシード設定が必要。
        """
        np.random.seed(seed)
        random.seed(seed)
    

    def _make_ini_sand(self):
        """基礎マウンドを作成"""
        Fw = self.params['Fw']
        Fh = self.params['Fh']
        Ft = self.params['Ft']

        mound_xmin, mound_xmax = -Fw, 0
        mound_ymin, mound_ymax = -Fh, 0

        mound_imin, mound_jmin = self.xy2ij(mound_xmin, mound_ymin)
        mound_imax, mound_jmax = self.xy2ij(mound_xmax, mound_ymax)

        self.state[mound_jmin : mound_jmax, mound_imin : mound_imax] = Ft

    def _push(self, path):
        """
        直線経路に沿って土砂を押し出す
        path : [xs, xe, ys, ye, z, tilt]
        """
        self.push_num += 1

        Md = self.params['Md']
        B_dist = self.params['B_dist']
        B_width = self.params['B_width']
        B_tick = self.params['B_tick']
        As = self.params['As']
        Ns = self.params['Ns']
        S_dist = self.params['S_dist']
        Nw = self.params['Nw']
        R_thinning = self.params['R_thinning']

        """
        path配列 はブルドーザの座標。
        ブレードと車体の距離だけ経路をずらし，ブレードの座標に変換する。
        """
        r = math.sqrt((path[1]-path[0])**2 + (path[3]-path[2])**2)
        if r > 1e-6:
            xs = path[0] + (path[1]-path[0])*B_dist/r
            xe = path[1] + (path[1]-path[0])*B_dist/r
            ys = path[2] + (path[3]-path[2])*B_dist/r
            ye = path[3] + (path[3]-path[2])*B_dist/r
        else:
            xs, xe, ys, ye = path[0], path[1], path[2], path[3]
        z = path[4]
        tilt = path[5] ## [deg]

        ## cip_fix用のstateを記録
        state_before_push = deepcopy(self.state)

        ## 始点-終点の角度
        route_direction = math.degrees(math.atan2(xe-xs, ye-ys))

        ## ブレード面が水平になるように回転
        cip_direction = -route_direction + tilt  #[deg]

        ## cip
        _state = cip.cip(self.state, cip_direction)
        state_without_push = deepcopy(_state)

        ## ブレードの中心座標を計算
        istart, jstart = self.xy2ij(xs, ys, return_int=False, cip_direction=cip_direction)
        iend, jend = self.xy2ij(xe, ye, return_int=False, cip_direction=cip_direction)
        jlen = np.linspace(jstart, jend, num=abs(int(jend)-int(jstart))+1)
        ilen = np.linspace(istart, iend, num=jlen.shape[0])

        ## updated配列の作成
        updated = np.zeros(_state.shape, dtype=bool)
        """
        updated配列はslopupの計算速度を軽減するためのもの。
        各グリッドに対して周囲8グリッドの土砂量が更新されたらTrueとし，その部分のみslopupを行う。
        """

        ## 一押しの計算
        for k in range(len(ilen)):
            i, j = ilen[k].item(), jlen[k].item()
            ## [j, i]はブレードの中心座標。まだfloat

            ## ブレードの存在領域を計算する。
            i_min, i_max = i-B_width/Md/2, i+B_width/Md/2
            j_min = j-B_tick/Md

            ## すべり面より上の土砂を進行方向に1グリッドずらす。
            _state, updated, cut_volume = step_forward.step_forward(
                _state, 
                updated,
                int(i_min), 
                int(i_max), 
                int(j), 
                int(j_min), 
                z, 
                As, 
                Md, 
                S_dist,
                True)  # _push(ブルドーザ等)は常に押土モード
            
            ## cut_volume : すべり面より上側の土砂量
            ## すべりが生じた場合のみslopupを行う。
            if cut_volume > 0:
                """
                mask配列の作成。
                ブレードの存在領域はFalseとし，土砂の変動を行わない。
                """
                mask = np.ones(_state.shape, dtype=bool)
                mask[int(j_min)+1:int(j)+1, int(i_min):int(i_max)] = False
                _state, updated, _ = self._slopup(_state, n_loop=Ns, mask=mask, updated=updated)
            
            ## アニメーション描画
            blade_position = {'i_min':i_min, 'i_max':i_max, 'j_min':j_min, 'j':j}
            information = {
                'paths_ij_history':self.paths_ij_history, 
                'current_path':[(int(ilen[0].item()), int(jlen[0].item())), (i, j)], 
                }
            if (self.utils.render_mode=='realtime' or self.utils.render_mode=='bufferonly') and k%R_thinning==0:
                self.utils.show_state_in_step(_state, cip_direction, blade_position, information)
        
        ## 一押し終わり。一押し後の崩落計算。
        # _state, updated = self._slopup(_state, n_loop=Nw, updated=updated)
        _state, updated, _ = self._slopup(_state, n_loop=Nw, updated=updated)

        ## cip_fix用のstateを作成
        state_after_push = cip.cip(_state, -cip_direction)
        state_without_push = cip.cip(state_without_push, -cip_direction)

        """
        cipは近似解なので繰り返し使うと誤差が蓄積してしまう。
        cip_fixは一押しによる土砂の変動がないグリッドに対してcip以前の値を使用することで，
        誤差を軽減している。
        
        state_after_push : 土砂を押し出してcipしたやつ
        state_before_push : cipや押し出しをする前のやつ
        state_without_push : 押し出しをしないでcipしたやつ
        """
        self.state = cip_fix.cip_fix(
            state_after_push, 
            state_before_push, 
            state_without_push)
        
        information = {'paths_ij_history':self.paths_ij_history}
        if self.utils.render_mode=='realtime' or self.utils.render_mode=='onstep':
            self.utils.show_state(state=self.state, show=True, information=information)
        elif self.utils.render_mode=='bufferonly':
            self.utils.show_state(state=self.state, show=False, information=information)
        
    def _cut(self, path):
        """
        直線経路に沿って土砂を押し出す
        path : [xs, xe, ys, ye, z, tilt]
        """
        self.push_num += 1

        Md = self.params['Md']
        B_dist = self.params['B_dist']
        B_width = self.params['B_width']
        B_tick = self.params['B_tick']
        As = self.params['As']
        Ns = self.params['Ns']
        MOx = self.params['MOx']
        MOy = self.params['MOy']
        S_dist = self.params['S_dist']
        Nw = self.params['Nw']
        R_thinning = self.params['R_thinning']
        trajectory_threshold = self.params['trajectory_threshold']
        
        if path[4] > trajectory_threshold:
            curve_div = self.params['high_excavation_curve_div']
            excavation_len = self.params['high_excavation_len']
        else:
            curve_div = self.params['low_excavation_curve_div']
            excavation_len = self.params['low_excavation_len']

        """
        path配列 はブルドーザの座標。
        ブレードと車体の距離だけ経路をずらし，ブレードの座標に変換する。
        """

        # if path[4]<0:
        #     return 0.0
        # # if self.change_hight:
        # #     return 0.0

        r = math.sqrt((path[1]-path[0])**2 + (path[3]-path[2])**2)
        if r > 1e-6:
            xs = path[0] + (path[1]-path[0])*B_dist/r
            xe = path[1] + (path[1]-path[0])*B_dist/r
            ys = path[2] + (path[3]-path[2])*B_dist/r
            ye = path[3] + (path[3]-path[2])*B_dist/r
        else:
            xs, xe, ys, ye = path[0], path[1], path[2], path[3]
        
        tilt = path[5] ## [deg]

        ## cip_fix用のstateを記録
        state_before_push = deepcopy(self.state)

        ## 始点-終点の角度
        route_direction = math.degrees(math.atan2(xe-xs, ye-ys))

        ## ブレード面が水平になるように回転
        cip_direction = -route_direction + tilt  #[deg]

        ## cip
        _state = cip.cip(self.state, cip_direction)
        state_without_push = deepcopy(_state)

        ## ブレードの中心座標を計算
        istart, jstart = self.xy2ij(xs, ys, return_int=False, cip_direction=cip_direction)
        iend, jend = self.xy2ij(xe, ye, return_int=False, cip_direction=cip_direction)
        jlen = np.linspace(jstart, jend, num=abs(int(jend)-int(jstart))+1)
        ilen = np.linspace(istart, iend, num=jlen.shape[0])

        ## updated配列の作成
        updated = np.zeros(_state.shape, dtype=bool)
        """
        updated配列はslopupの計算速度を軽減するためのもの。
        各グリッドに対して周囲8グリッドの土砂量が更新されたらTrueとし，その部分のみslopupを行う。
        """
        total_cut_volume = 0.0 # 掘削した総土量を初期化
        pushing_distance = 0.0
        self.scoop_start_len = None # 掬い上げ開始位置を記録する変数

        trajectory_for_this_step = []
        
        self.max_cut_vol = 0.0

        ## 一押しの計算
        for k in range(len(ilen)):
            
            progress_len = k*Md
            # if progress_len > excavation_len:
            #     break
            
            scoop_threshold = self.params['scoop_threshold']

            # is_near_end = progress_len >= (excavation_len - 0.6)
            is_near_end = False

            if total_cut_volume < scoop_threshold and not is_near_end:
                z = path[4]
            else:
                if self.scoop_start_len is None:
                    self.scoop_start_len = progress_len
                z = path[4] + ((progress_len - self.scoop_start_len) / curve_div)**2
                
            i, j = ilen[k].item(), jlen[k].item()
            ## [j, i]はブレードの中心座標。まだfloat

            i_orig, j_orig = self.rotate_ij(i, j, -cip_direction)
            x = i_orig * Md - MOx
            y = j_orig * Md - MOy
            trajectory_for_this_step.append([x, y, z])

            ## ブレードの存在領域を計算する。
            i_min, i_max = i-B_width/Md/2, i+B_width/Md/2
            j_min = j-B_tick/Md

            bucket_volume_limit = self.params.get('Bucket_volume', float('inf'))
            # is_pushing_mode = (total_cut_volume >= bucket_volume_limit)
            is_pushing_mode = False

            ## ブレードよりも内側の土砂を削除
            # 次の掘削ステップを実行し、結果を一時的に保持
            _state_after, updated_after, cut_volume = step_forward.step_forward(
                _state, 
                updated,
                int(i_min + 0.5), 
                int(i_max + 0.5), 
                int(j), 
                int(j_min), 
                z, 
                As, 
                Md, 
                S_dist,
                is_pushing_mode)

            # 状態は常に更新する
            # _state = _state_after
            # updated = updated_after

            #押し出し環境の場合
            # if not is_pushing_mode:
            #     new_total = total_cut_volume + cut_volume
            #     if new_total > bucket_volume_limit:
            #         # バケット容量をオーバーした場合、あふれた分を環境に戻す
            #         overflow = new_total - bucket_volume_limit
            #         total_cut_volume = bucket_volume_limit
                    
            #         i_start, i_end = int(i_min + 0.5), int(i_max + 0.5)
            #         if i_end > i_start:
            #             overflow_per_cell = overflow / ((i_end - i_start) * (Md**2))
            #             target_j = min(_state.shape[0] - 1, int(j) + 1) # ブレードの直前(進行方向)にこぼす
            #             _state[target_j, i_start:i_end] += overflow_per_cell
            #             updated[target_j, i_start:i_end] = True
            #     else:
            #         total_cut_volume = new_total
            # else:
            #     if cut_volume > 0:
            #         pushing_distance += Md
            
            if total_cut_volume + cut_volume > bucket_volume_limit:
                # 容量を超える場合は、このステップの掘削結果を適用せずにループを終了
                break 
            
            # 容量を超えない場合のみ、状態と掘削量を更新
            _state = _state_after
            updated = updated_after
            total_cut_volume += cut_volume
            
            if cut_volume > self.max_cut_vol:
                self.max_cut_vol = cut_volume
            
            ## cut_volume : すべり面より上側の土砂量
            ## すべりが生じた場合のみslopupを行う。
            if cut_volume > 0:
                """
                mask配列の作成。
                ブレードの存在領域はFalseとし，土砂の変動を行わない。
                """
                mask = np.ones(_state.shape, dtype=bool)
                mask[int(j_min)+1:int(j)+1, int(i_min):int(i_max)] = False
                
                # 前方に壁ができないように少しずつ崩す
                # _state, updated, loop_count = self._slopup(_state, n_loop=Ns, mask=mask, updated=updated)
            ## アニメーション描画
            blade_position = {'i_min':i_min, 'i_max':i_max, 'j_min':j_min, 'j':j}
            information = {
                'paths_ij_history':self.paths_ij_history, 
                'current_path':[(int(ilen[0].item()), int(jlen[0].item())), (i, j)], 
                }
            if (self.utils.render_mode=='realtime' or self.utils.render_mode=='bufferonly') and k%R_thinning==0:
                self.utils.show_state_in_step(_state, cip_direction, blade_position, information)
        
        self.trajectory_coords_history.append(trajectory_for_this_step)
        
        ## 一押し終わり。一押し後の崩落計算。

        #バックホウの簡略化
        # start_time = time.time()
        _state, updated,  loop_count = self._slopup(_state, n_loop=Nw, updated=updated)
        # end_time = time.time()
        # slopup_time = end_time - start_time
        # print(f"  - 掘削後の崩落計算時間: {slopup_time:.4f} 秒")
        # # 崩落計算の合計回数を表示
        # total_loops = 0
        # if 'loop_count_in_step' in locals():
        #     total_loops = loop_count
        # print(f"  - 掘削後の崩落計算回数 (Nw={Nw}): {loop_count} 回")
        

        ## cip_fix用のstateを作成
        state_after_push = cip.cip(_state, -cip_direction)
        state_without_push = cip.cip(state_without_push, -cip_direction)

        """
        cipは近似解なので繰り返し使うと誤差が蓄積してしまう。
        cip_fixは一押しによる土砂の変動がないグリッドに対してcip以前の値を使用することで，
        誤差を軽減している。
        
        state_after_push : 土砂を押し出してcipしたやつ
        state_before_push : cipや押し出しをする前のやつ
        state_without_push : 押し出しをしないでcipしたやつ
        """
        self.state = cip_fix.cip_fix(
            state_after_push, 
            state_before_push, 
            state_without_push)
        
        information = {'paths_ij_history':self.paths_ij_history}
        if self.utils.render_mode=='realtime' or self.utils.render_mode=='onstep':
            self.utils.show_state(state=self.state, show=True, information=information)
        elif self.utils.render_mode=='bufferonly':
            # ステップ完了時のフレームを保存
            self.step_end_frames.append(self.utils.show_state(state=self.state, show=False, information=information, return_img=True))

        return total_cut_volume, pushing_distance

    def _dig(self, path):
        """
        直線経路に沿って土砂を押し出す
        path : [xs, xe, ys, ye, z, tilt]
        """
        self.push_num += 1

        Md = self.params['Md']
        B_dist = self.params['B_dist']
        B_width = self.params['B_width']
        B_tick = self.params['B_tick']
        As = self.params['As']
        Ns = self.params['Ns']
        S_dist = self.params['S_dist']
        Nw = self.params['Nw']
        R_thinning = self.params['R_thinning']

        """
        path配列 はブルドーザの座標。
        ブレードと車体の距離だけ経路をずらし，ブレードの座標に変換する。
        """
        r = math.sqrt((path[1]-path[0])**2 + (path[3]-path[2])**2)
        if r > 1e-6:
            xs = path[0] + (path[1]-path[0])*B_dist/r
            xe = path[1] + (path[1]-path[0])*B_dist/r
            ys = path[2] + (path[3]-path[2])*B_dist/r
            ye = path[3] + (path[3]-path[2])*B_dist/r
        else:
            xs, xe, ys, ye = path[0], path[1], path[2], path[3]
        # z = path[4]

        # tilt = path[5] ## [deg]
        tilt = path[5]  ## [deg]

        ## 掘削経路の全長をメートルで計算
        path_length_m = math.sqrt((xe - xs)**2 + (ye - ys)**2) if r > 0 else 0

        ## cip_fix用のstateを記録
        state_before_push = deepcopy(self.state)

        ## 始点-終点の角度
        route_direction = math.degrees(math.atan2(xe-xs, ye-ys))

        ## ブレード面が水平になるように回転
        cip_direction = -route_direction + tilt  #[deg]

        ## cip
        _state = cip.cip(self.state, cip_direction)
        state_without_push = deepcopy(_state)

        ## ブレードの中心座標を計算
        istart, jstart = self.xy2ij(xs, ys, return_int=False, cip_direction=cip_direction)
        iend, jend = self.xy2ij(xe, ye, return_int=False, cip_direction=cip_direction)
        jlen = np.linspace(jstart, jend, num=abs(int(jend)-int(jstart))+1)
        ilen = np.linspace(istart, iend, num=jlen.shape[0])

        ## 掘削開始点の地面の高さを取得 (回転後の座標系で)
        ground_z_start = _state[int(jstart), int(istart)]

        ## updated配列の作成
        updated = np.zeros(_state.shape, dtype=bool)
        total_cut_volume = 0.0 # 掘削した総土量を初期化
        """
        updated配列はslopupの計算速度を軽減するためのもの。
        各グリッドに対して周囲8グリッドの土砂量が更新されたらTrueとし，その部分のみslopupを行う。
        """

        total_slopup_loops_in_step = 0
        loop_count_after_step = 0
        total_slopup_time_in_step = 0.0
        slopup_time_after_step = 0.0

        ## 一押しの計算
        for k in range(len(ilen)):
            # 進行度 (0.0から1.0) を計算
            progress_len = k*0.2
            # # path[4] を掘削開始時のZ座標とする
            # excavation_start_z = path[4]
            # # configから掘削軌道パラメータを読み込み
            # excavation_end_z = self.params['excavation_end_z']
            # excavation_curve_exponent = self.params['excavation_curve_exponent']

            # # 進行度に応じて放物線状にZ座標を変化させる (すくい上げ動作)
            # z = excavation_start_z + (excavation_end_z - excavation_start_z) * (progress ** excavation_curve_exponent)
            # # --------------------------------------------------------------------

            if self.params.get('use_j_scoop_trajectory', True):
                # --- J字掬い取り軌道の計算 (絶対距離ベース) ---
                traveled_distance_m = path_length_m * progress

                dig_in_dist = self.params['j_scoop_dig_in_distance']
                horizontal_dist = self.params['j_scoop_horizontal_distance']
                phase1_end_dist = dig_in_dist
                phase2_end_dist = dig_in_dist + horizontal_dist

                # 設定ファイルから掘り下げ深さを取得
                config_dig_depth = self.params['j_scoop_dig_in_depth']
                # 土砂山を掘削する際、地面(z=0)以下に掘り進めないように深さを制限
                dig_depth = min(config_dig_depth, ground_z_start)

                lift_height = self.params['j_scoop_lift_height']
                
                bottom_z = ground_z_start - dig_depth
                final_z = ground_z_start + lift_height

                if traveled_distance_m <= phase1_end_dist and phase1_end_dist > 0:
                    # Phase 1: Digging in (掘り下げ)
                    phase_progress = traveled_distance_m / phase1_end_dist
                    z = ground_z_start - dig_depth * phase_progress
                elif traveled_distance_m <= phase2_end_dist:
                    # Phase 2: Horizontal scoop (水平掬い取り)
                    z = bottom_z
                else:
                    # Phase 3: Lifting up (掬い上げ)
                    phase3_start_dist = phase2_end_dist
                    phase3_total_dist = path_length_m - phase3_start_dist
                    if phase3_total_dist <= 1e-6: # ゼロ除算を回避
                        phase_progress = 1.0
                    else:
                        phase_progress = (traveled_distance_m - phase3_start_dist) / phase3_total_dist

                    exp = self.params['excavation_curve_exponent']
                    z = bottom_z + (final_z - bottom_z) * (phase_progress ** exp)
            else:
                # --- 従来のホイールローダー軌道の計算 ---
                excavation_start_z = path[4]
                excavation_end_z = self.params['excavation_end_z']
                excavation_curve_exponent = self.params['excavation_curve_exponent']  # 曲率
                excavation_curve_div = self.params['excavation_curve_div'] # 大きいほどz方向への移動抑制
                z = excavation_start_z +  (progress_len ** excavation_curve_exponent) /excavation_curve_div

            i, j = ilen[k].item(), jlen[k].item()
            ## [j, i]はブレードの中心座標。まだfloat

            ## ブレードの存在領域を計算する。
            i_min, i_max = i-B_width/Md/2, i+B_width/Md/2
            j_min = j-B_tick/Md

            bucket_volume_limit = self.params.get('Bucket_volume', float('inf'))
            is_pushing_mode = False

            ## すべり面より上の土砂を進行方向に1グリッドずらす。
            _state_after, updated_after, cut_volume = step_forward.step_forward(
                _state, 
                updated,
                int(i_min), 
                int(i_max), 
                int(j), 
                int(j_min), 
                z, 
                As, 
                Md, 
                S_dist,
                is_pushing_mode)
            
            if total_cut_volume + cut_volume > bucket_volume_limit:
                # 容量を超える場合は、このステップの掘削結果を適用せずにループを終了
                break
            
            _state = _state_after
            updated = updated_after
            total_cut_volume += cut_volume
            
            ## cut_volume : すべり面より上側の土砂量
            ## すべりが生じた場合のみslopupを行う。
            if cut_volume > 0:
                """
                mask配列の作成。
                ブレードの存在領域はFalseとし，土砂の変動を行わない。
                """
                mask = np.ones(_state.shape, dtype=bool)
                mask[int(j_min)+1:int(j)+1, int(i_min):int(i_max)] = False
                # _state, updated, loop_count_in_step = self._slopup(_state, n_loop=Ns, mask=mask, updated=updated)
                start_time = time.time()
                _state, updated, loop_count_in_step = self._slopup(_state, n_loop=Ns, mask=mask, updated=updated)
                end_time = time.time()
                total_slopup_time_in_step += (end_time - start_time)
                print(f"  -計算回数 (Ns={Ns}): {loop_count_in_step} 回")
                total_slopup_loops_in_step += loop_count_in_step
            
            ## アニメーション描画
            blade_position = {'i_min':i_min, 'i_max':i_max, 'j_min':j_min, 'j':j}
            information = {
                'paths_ij_history':self.paths_ij_history, 
                'current_path':[(int(ilen[0].item()), int(jlen[0].item())), (i, j)], 
                }
            if (self.utils.render_mode=='realtime' or self.utils.render_mode=='bufferonly') and k%R_thinning==0:
                self.utils.show_state_in_step(_state, cip_direction, blade_position, information)
        
        ## 一押し終わり。一押し後の崩落計算。
        start_time = time.time()
        _state, updated, loop_count_after_step = self._slopup(_state, n_loop=Nw, updated=updated)
        end_time = time.time()
        slopup_time_after_step = end_time - start_time

        # 実際の繰り返し回数を表示
        print(f"  - 掘削中の計算回数 (Ns={Ns}): {total_slopup_loops_in_step} 回")
        print(f"  - 掘削中の計算時間 (Ns={Ns}): {total_slopup_time_in_step:.4f} 秒")
        print(f"  - 掘削後の計算回数 (Nw={Nw}): {loop_count_after_step} 回")
        print(f"  - 掘削後の計算時間 (Nw={Nw}): {slopup_time_after_step:.4f} 秒")

        ## cip_fix用のstateを作成
        state_after_push = cip.cip(_state, -cip_direction)
        state_without_push = cip.cip(state_without_push, -cip_direction)

        """
        cipは近似解なので繰り返し使うと誤差が蓄積してしまう。
        cip_fixは一押しによる土砂の変動がないグリッドに対してcip以前の値を使用することで，
        誤差を軽減している。
        
        state_after_push : 土砂を押し出してcipしたやつ
        state_before_push : cipや押し出しをする前のやつ
        state_without_push : 押し出しをしないでcipしたやつ
        """
        self.state = cip_fix.cip_fix(
            state_after_push, 
            state_before_push, 
            state_without_push)
        
        information = {'paths_ij_history':self.paths_ij_history}
        if self.utils.render_mode=='realtime' or self.utils.render_mode=='onstep':
            self.utils.show_state(state=self.state, show=True, information=information)
        elif self.utils.render_mode=='bufferonly':
            self.utils.show_state(state=self.state, show=False, information=information)

            return total_cut_volume
        

    def _mount_place(self, dx, dy, volume):
        """
        土砂山を指定された場所に配置する。
        """

        Md = self.params['Md']  #0.2m
        POx = self.params['POx']  #-6m
        POy = self.params['POy']  #-4m
        use_experimental_pile_generator = self.params['use_experimental_pile_generator']
        
        Ft = self.params['Ft']   #撒き出し高さ0.4m
        Tw = self.params['Tw']   #目標範囲幅　12m
        adaptive_Th = self.params['adaptive_Th']     #bool

        oi, oj = self.xy2ij(POx, POy, return_int=False)  ## 土砂配置原点
        di, dj = dx/Md, dy/Md  ## 土砂山の中心からの偏差
        self.ci_float, self.cj_float = oi+di, oj+dj  ##　土砂山の中心にしたいインデックス

        pile_volume = 0

        if use_experimental_pile_generator:
            """
            多項式近似関数による土砂山の生成。
            実験装置に近い形状の土砂山を生成する。
            """
            if not (hasattr(self, 'standard_regression_dist') and hasattr(self, 'standard_regression_volume')):
                self.standard_regression_dist, self.standard_regression_volume = self._initialize_experimental_pile_generator()
            
            self.vr = (volume/self.standard_regression_volume) ** (1/3)
            """
            self.vr:体積補正係数。
            これをもとに座標変換をすることで任意の体積の土砂山を生成できる。
            """
            
            for j in range(self.state.shape[0]):
                for i in range(self.state.shape[1]):
                    r = math.sqrt((i-self.ci_float)**2 + (j-self.cj_float)**2) * Md
                    ## r:土砂山の中心からの距離
                    if r <= self.standard_regression_dist*self.vr:
                        pile_height = self._experimental_pile_regression(r/self.vr) * self.vr
                        self.state[j][i] += pile_height
                        pile_volume += pile_height * Md**2

        else:
            """
            従来の土砂山の生成。
            分配配置によりメッシュサイズより細かい座標を指定し配置できる。
            """
            cif, cjf = math.floor(self.ci_float), math.floor(self.cj_float) ##　切り捨て
            cic, cjc = math.ceil(self.ci_float), math.ceil(self.cj_float) ##　切り上げ

            if cif == cic:
                cif, cic = cif-1, cic+1
            if cjf == cjc:
                cjf, cjc = cjf-1, cjc+1
            
            ## 土砂の分配量を決める
            w_ff = 1/math.sqrt((self.ci_float - cif)**2 + (self.cj_float - cjf)**2)
            w_fc = 1/math.sqrt((self.ci_float - cif)**2 + (self.cj_float - cjc)**2)
            w_cf = 1/math.sqrt((self.ci_float - cic)**2 + (self.cj_float - cjf)**2)
            w_cc = 1/math.sqrt((self.ci_float - cic)**2 + (self.cj_float - cjc)**2)
            
            vff = volume/Md**2 * w_ff/(w_ff + w_fc + w_cf + w_cc)
            vfc = volume/Md**2 * w_fc/(w_ff + w_fc + w_cf + w_cc)
            vcf = volume/Md**2 * w_cf/(w_ff + w_fc + w_cf + w_cc)
            vcc = volume/Md**2 * w_cc/(w_ff + w_fc + w_cf + w_cc)

            self.state[cjf][cif] += vff
            self.state[cjc][cif] += vfc
            self.state[cjf][cic] += vcf
            self.state[cjc][cic] += vcc

            pile_volume = (vff + vfc + vcf + vcc) * Md**2
        
        if adaptive_Th:
            ## 土砂量に応じて目標範囲の高さを更新
            self.params['Th'] = pile_volume/(Tw*Ft)
        
        return pile_volume


    def _experimental_pile_regression(self, r):
        """
        土砂山の中心からの距離r[m]に対して土砂山の高さを返す。
        """
        coef = self.params['pile_polynomial_coefficients']
        height = coef[0]
        for i in range(1, len(coef)):
            height += coef[i]*r**i
        return max(height, 0)


    def _initialize_experimental_pile_generator(self):
        """
        土砂山生成のためのパラメータを決定。
        """
        Md = self.params['Md']

        ## 基準土砂山の半径を確認
        dist = 0
        while True:
            if self._experimental_pile_regression(r=dist) <= 0:
                ## 土砂山の高さが負になる距離を求める。以降これ以上離れたグリッドの計算はしない。
                break
            dist += Md

        ## 基準土砂山の体積を決定
        field = np.zeros((int(2*dist/Md+2), int(2*dist/Md)+2))
        ci, cj = field.shape[1]//2, field.shape[0]//2
        for j in range(field.shape[0]):
            for i in range(field.shape[1]):
                r = math.sqrt((i-ci)**2 + (j-cj)**2) * Md
                if r <= dist:
                    field[j][i] = self._experimental_pile_regression(r)
        volume = np.sum(field)*Md**2
        ## ぴったり25m^3にはならないのでこの体積をもとに補正する。

        return dist, volume.item()


    def _slopup(self, state, n_loop=0, mask=None, updated=None):
        """土砂の自然崩落計算をする"""
        if mask is None:
            mask = np.ones(state.shape, dtype=bool)
        if updated is None:
            updated = np.ones(state.shape, dtype=bool)

        Ar = self.params['Ar']
        Md = self.params['Md']
        max_update_diff = self.params['Mdiff']

        """
        mask : stateと同じshapeのbool型配列。Falseのグリッドは土砂の増減を行わない。
        Ar : 安息角[deg]
        Md : メッシュサイズ[m]
        n_loop : 崩落計算の上限回数
        max_update_diff : 崩落計算の終了条件。グリッドの更新量がこの値以下になると計算を終了する。
        """
        state, updated, all_reposed, loop_count = slopup.slopup(state, mask, updated, Ar, Md, n_loop, max_update_diff)
        
        """
        all_reposed : max_update_diffによる終了判定のときTrue。
        loop_count : 崩落計算のループ回数。all_reposedがFalseのときはn_loopと同じ。
        """
        # return state, updated
        return state, updated, loop_count


    def _sweep(self):
        """stateを平地(高さ0)にリセット"""
        Mx = self.params['Mx']
        My = self.params['My']
        Md = self.params['Md']

        Ni = int(Mx/Md)  #メッシュ数X 250
        Nj = int(My/Md)  #メッシュ数Y 250
        state = np.zeros((Nj,Ni))
        return state
    

    def set_params(self, key, value):
        """パラメータを設定する"""
        if key not in self.params:
            print(f"[BullEnv Base] WORNING params doesn't contain key: {key}.")
        else:
            self.params[key] = value
    

    def get_target_state(self):
        """目標範囲を完全に埋めた状態を生成する（デバッグ用）"""
        Tw = self.params['Tw']
        Th = self.params['Th']
        Ft = self.params['Ft']

        ## 環境をリセット
        self.state = self._sweep()
        self._make_ini_sand()

        ## 目標範囲のインデックスを計算
        area_i_min, area_j_min = self.xy2ij(-Tw, 0, return_int=True)
        area_i_max, area_j_max = self.xy2ij(0, Th, return_int=True)

        for j in range(area_j_min, area_j_max):
            for i in range(area_i_min, area_i_max):
                self.state[j][i] = Ft

        ## 崩落計算
        self.state, _ = self._slopup(self.state, 0)


    def save_state(self, path="./state.csv"):
        """stateをcsvファイルに保存（デバッグ用）"""
        np.savetxt(f"{path}", self.state, delimiter=",")


    def show_state(self, state=None, show=True, wait=True, buffer=False) -> "(fig, ax)":
        """
        stateを表示（デバッグ用）
        state : np.ndarray
            表示するstate。Noneで現在の状態を表示。
        show : bool
            Trueで表示する
        wait : bool
            ウィンドウを閉じるまで待機する
        buffer : bool
            アニメーションバッファにfigureを保存する
        """
        if state is None:
            state = self.state
        fig, ax = self.utils.show_state(state=state, show=show, wait=wait, buffer=False)
        return fig, ax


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
        """
        stateを3D表示（デバッグ用）
        state : np.ndarray
            表示するstate。Noneで現在の状態を表示。
        show : bool
            Trueで表示する
        range_xy : [x_min, x_max, y_min, y_max]
            表示範囲を指定する。Noneで自動調整。
        show_area : bool
            目標範囲の表示
        cmap : str
            カラーマップ
        adaptive_cmap : bool
            カラーマップの自動調整
        colorbar : bool
            カラーバーの表示
        view : (elev, azim, roll, dist)
            3D表示の視点
        """
        if state is None:
            state = self.state
        fig, ax = self.utils.show_state_3d(state, show, range_xy, show_area, cmap,adaptive_cmap, colorbar, view)

        return fig, ax


    def make_dem_from_csv(self, path ):
        """csvファイルからDEMを作成"""
        with open(path, 'r') as f:
            data = csv.reader(f, delimiter=',')
            self.dem=[]
            for row in data:
                self.dem.append([float(i) for i in row if i])
            self.dem=np.array(self.dem)
            print(np.shape(self.dem))
            
        return self.dem    
    
    def choose_position(self,dx:float,dy:float):
        if self.choice==True:
            self.diff_x=dx
            self.diff_y=dy
        else:
            print("場所は変更しない")
        return self.diff_x,self.diff_y
    
    def set_choice(self,choice:bool):
        self.choice=choice
        return self.choice

    def reset_from_dem(self, seed:int=None, options:dict=None):
        """
        環境をリセットし，基礎マウンドと土砂山を配置する。
        options['pile_position']=(dx, dy)が存在すればその位置に土砂山を配置する。
        """
        if seed is not None:
            self.set_seed(seed)
        
        ## 環境をリセット
        self.state = self._sweep()
        self._make_ini_sand()
        if type(options) is not dict:
            options = {}
        #options = self.determine_reset_options(options)
        for i in range(len(self.dem)):
            for j in range(len(self.dem[i])):
                self.state[i+136][j+129] += self.dem[i][j]
        
        '''self.pile_volume = self._mount_place(dx=options['pile_position'][0], dy=options['pile_position'][1], volume=options['pile_volume'])
        self.state, _ = self._slopup(self.state, 0)'''
        self.reset_options = deepcopy(options)

        ## 環境情報をリセット
        self.bullstep = 0
        self.push_num = 0
        self.states_history = [deepcopy(self.state)]
        self.actions_history = []
        self.paths_history = []
        self.paths_ij_history = []

        ## observationを生成
        observation = self.state2obs()

        ## レンダリング
        self.utils.animation_buffer = []
        if self.utils.render_mode == 'realtime' or self.utils.render_mode == 'onstep':
            self.utils.show_state(state=self.state, show=True)
        if self.utils.render_mode == 'bufferonly':
            self.utils.show_state(state=self.state, show=False)

        info = {'reset_options':self.reset_options}

        return (observation, info)
    
    #Created by Momiji
    
    def _make_ini_backhoe(self):
        """バックホーの環境に適した基礎マウンドを作成"""
        Fw = self.params['Fw'] 
        Fh = self.params['Fh']
        Ft = self.params['Ft'] + 1

        mound_xmin, mound_xmax = -Fw, 0
        mound_ymin, mound_ymax = -Fh, 8

        mound_imin, mound_jmin = self.xy2ij(mound_xmin, mound_ymin)
        mound_imax, mound_jmax = self.xy2ij(mound_xmax, mound_ymax)

        self.state[mound_jmin : mound_jmax, mound_imin : mound_imax] = Ft

    def _mount_place_capsule(self, dx, dy, vertical_long, volume):
        """
        基礎マウンドを作成した後に,
        カプセルの土砂山を指定された場所に配置する。
        
        dx, dy: 基準位置(POx, POy)からのオフセット [m]
        vertical_long: カプセルの直線部分の長さ [m]
        volume: 基礎土砂山の体積 [m^3] (※総体積ではなくベースとなる円錐の体積)
        """
        
        Md = self.params['Md']  # 0.2m
        POx = self.params['POx']   # 基準X座標
        POy = self.params['POy']   # 基準Y座標
       
        # 1. 直線部分の長さをグリッド数に変換
        vertical_long_grid = vertical_long / Md
        
        # 2. オフセット(dx, dy)をグリッド数に変換
        di = dx / Md
        dj = dy / Md

        # 3. 基準位置(POx, POy)のグリッド座標を取得
        oi, oj = self.xy2ij(POx, POy, return_int=False)

        # 4. 配置したいカプセル全体の「中心」グリッド座標を計算
        center_i = oi + di
        center_j = oj + dj

        # 5. 描画ロジックの始点（左半円の中心）を決定
        #    全体の中心から、直線部分の長さの半分だけ左にずらす
        self.ci_float = center_i - (vertical_long_grid / 2.0)
        self.cj_float = center_j

        # 以降の計算のために変数名を合わせる
        vertical_long = vertical_long_grid 

        pile_volume = 0

        if not (hasattr(self, 'standard_regression_dist') and hasattr(self, 'standard_regression_volume')):
            self.standard_regression_dist, self.standard_regression_volume = self._initialize_experimental_pile_generator()
        
        self.vr = (volume/self.standard_regression_volume) ** (1/3)
        
        """
        self.vr:体積補正係数。
        これをもとに座標変換をすることで任意の体積の土砂山を生成できる。
        """
        
        for i in range(self.state.shape[1]):
            
            #増加量からjが土砂山インデックスに過ぎているかどうかを判断
            count_start = False
            
            #上半円 (左半円)
            if i <= self.ci_float:
                for j in range(self.state.shape[0]):
                    r = math.sqrt((i-self.ci_float)**2 + (j-self.cj_float)**2) * Md
                    
                    if r <= self.standard_regression_dist*self.vr:
                        count_start = True
                        pile_height = self._experimental_pile_regression(r/self.vr) * self.vr
                        self.state[j][i] += pile_height
                        pile_volume += pile_height * Md**2
                    elif count_start:
                            break
            
            #長方形 (直線部分)
            elif i > self.ci_float and i <= self.ci_float + vertical_long:
                for j in range(self.state.shape[0]):
                    # Y軸方向(j)の距離だけを見る
                    r = math.sqrt((j-self.cj_float)**2) * Md
                    
                    if r <= self.standard_regression_dist*self.vr:
                        count_start = True
                        pile_height = self._experimental_pile_regression(r/self.vr) * self.vr
                        self.state[j][i] += pile_height
                        pile_volume += pile_height * Md**2
                    elif count_start:
                            break

            #下半円 (右半円)
            elif i > self.ci_float + vertical_long and i <= 2*self.ci_float + vertical_long: # ※注: この条件式の上限は厳密でなくてもbreakで抜けるので動作します
                # 右半円の中心は (ci_float + vertical_long, cj_float)
                for j in range(self.state.shape[0]):
                    r = math.sqrt((i - (self.ci_float + vertical_long))**2 + (j - self.cj_float)**2) * Md
                    
                    if r <= self.standard_regression_dist*self.vr:
                        count_start = True
                        pile_height = self._experimental_pile_regression(r/self.vr) * self.vr
                        self.state[j][i] += pile_height
                        pile_volume += pile_height * Md**2
                    elif count_start :
                            break
        
        self.vertical_long = vertical_long
        return pile_volume
    
    def make_hole(
        self,
        volume,      
        horizontal = 4.5,   #垂直長さを拘束 [m]
        depth = 1.2,  #穴の深さ
    ):
        """土砂山の体積と同じになるような穴を生成
            土砂山との距離はdistanceで決まる"""
        distance = - 1.2*self.standard_regression_dist*self.vr #土砂山の半径の1.2倍のところから穴を配置
        #ホールのスタートを上半円の先端より少し上、8メートル間隔開けるように定義
        hole_imin ,hole_jmin = int(self.ci_float - (self.standard_regression_dist*self.vr)),int(self.cj_float - distance/self.params['Md'])
        #体積から水平長さを計算
        vertical_long = volume/(depth * horizontal)
        
        hole_imax,hole_jmax = int(self.ci_float + vertical_long/self.params['Md']),int(hole_jmin + horizontal/self.params['Md'])
        self.state[hole_jmin:hole_jmax,hole_imin:hole_imax] -= depth




    def shovel_drop(
        self,
        slovel_volume, #ショベルに入っている土砂山の体積
        start_coordinate, #起点の(i,j)座標。cipを用いて座標を回転することを想定するとショベルが常にi軸と垂直
        slovel_long = 0.6 ,#ショベルの長さ[m]
    ):
        """ショベルから土砂を落とすとき生成された土砂山を計算(Beta)
            落ちた土砂を直方体と考え,横が1メッシュ(0.2m),縦がショベルと同じ長さ,高さはショベルの体積から求める"""
        #いずれxy2ijでstart_coordinateをxy->ij
        hight = slovel_volume/(self.params['Md']* slovel_long) 
        self.state[start_coordinate[1],start_coordinate[0]:(start_coordinate[0]+int(slovel_long/self.params['Md'])+1)] +=hight #スライス式[a:b]はaからb-1まで
        #落下計算
        self.state, _ = self._slopup(self.state, n_loop = 100)
        

    def calculate_fillscope(self):
        """目標範囲の計算"""
        scope = np.zeros(self.state.shape,dtype=np.bool)
        scope[self.state <= (self.params['Ft'] + 1)] = True
        
        #頂点の座標を計算
        index_array = np.where(scope)
        self.scopeindex =((index_array[0],index_array[1]),)
        
        return self.scopeindex
    
    def _check_arm_collision(self, target_pos, machine_pos=None, pivot_height=2.0, margin=0.2, bucket_height=0.75):
        """
        アームと地形の接触判定を行う
        
        target_pos : [x, y, z] 掘削開始点（バケット刃先）
        bucket_height : [m] バケットの刃先からアーム取付ピンまでの高さ（補正値）
        ...
        """
        
        tx, ty, tz = target_pos # tz は刃先の高さ
        
        # ... (機体位置の計算などは同じ) ...
        if machine_pos is None:
            offset_dist = 6.0 
            mx, my = tx + offset_dist, ty 
        else:
            mx, my = machine_pos

        machine_ground_z = 0.0
        
        # 始点：機体のブーム支点高さ
        mz = machine_ground_z + pivot_height
        
        # 【修正点】終点：アームの先端（手首ピン）の高さ
        # 刃先(tz) よりも バケットの分だけ高い位置にあると仮定
        arm_end_z = tz + bucket_height 

        # 機体(M)からターゲット(T)までの距離
        dist_mt = np.sqrt((tx - mx)**2 + (ty - my)**2)
        
        Md = self.params['Md']
        steps = int(dist_mt / Md)
        
        collision = False
        
        for k in range(steps):
            t = k / steps
            
            # 座標の補間
            cx = mx + (tx - mx) * t
            cy = my + (ty - my) * t
            
            # mz(支点) から arm_end_z(手首) への直線
            line_z = mz + (arm_end_z - mz) * t
            
            ci, cj = self.xy2ij(cx, cy, return_int=True)
            
            if 0 <= ci < self.state.shape[1] and 0 <= cj < self.state.shape[0]:
                terrain_z = self.state[cj, ci]
                
                # 地形 > アームライン - マージン なら接触
                if terrain_z > (line_z - margin):
                    collision = True
                    break
        
        return collision

    def _is_in_observation_area(self, x, y):
        """
        指定された座標 (x, y) が観測空間 (obs_crop_i, obs_crop_j) 内に含まれているか判定する。
        """
        if 'obs_crop_i' not in self.params or 'obs_crop_j' not in self.params:
            return True # パラメータがない場合は制限しない
            
        obs_i_min, obs_i_max = self.params['obs_crop_i']
        obs_j_min, obs_j_max = self.params['obs_crop_j']
        
        i, j = self.xy2ij(x, y, return_int=True)
        
        # アクション最大値が境界インデックスと一致する場合を許容するため <= に変更
        return (obs_i_min <= i <= obs_i_max) and (obs_j_min <= j <= obs_j_max)