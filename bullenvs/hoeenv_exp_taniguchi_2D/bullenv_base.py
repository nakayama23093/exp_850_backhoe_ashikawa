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
        self.current_pushed_volumes_history = []
        self.total_pushed_volume = 0.0
        self.last_pushed_volume = 0.0
        self.total_volume = 0.0
        self.trajectory_coords_history = []
        self.last_bucket_pitch_angle = None
        self.last_scoop_pitch_angles = []
        self.last_scoop_wrist_travels = []
        self.last_scoop_wrist_trajectory = []
        self.last_scoop_wrist_position = None
        
        self.previous_total_sand_volume = 0.0

        self.previous_actions = None  ## ひとつ前のエピソードのアクションの履歴。wandb記録用。
        self.pile_volume = None


        ## レンダリングの設定
        if 'render_mode' in kwargs:
            self.utils.render_mode = kwargs['render_mode']
        else:
            self.utils.render_mode = 'off'

    def _get_step_forward_mode(self, mode_name):
        """設定文字列をC++拡張のStepModeへ変換する。"""
        mode_map = {
            'excavation': step_forward.StepMode.EXCAVATION,
            'pushing': step_forward.StepMode.PUSHING,
            'hybrid': step_forward.StepMode.HYBRID,
        }
        normalized_mode = str(mode_name).lower()
        if normalized_mode not in mode_map:
            raise ValueError(f"Unknown cut_step_forward_mode: {mode_name}")
        return mode_map[normalized_mode]

    def _bucket_arc_pitch_angles(
        self,
        initial_tip_j_from_wrist,
        initial_tip_z_from_wrist,
        max_bucket_pitch_deg,
        initial_bucket_pitch_deg=0.0,
    ):
        """Return pitch angles whose forward tip spacing is one terrain grid."""
        Md = float(self.params['Md'])
        initial_bucket_pitch_rad = math.radians(initial_bucket_pitch_deg)
        max_bucket_pitch_rad = math.radians(max_bucket_pitch_deg)
        if initial_bucket_pitch_rad > max_bucket_pitch_rad:
            raise ValueError(
                'initial bucket pitch must not exceed maximum bucket pitch.'
            )

        def horizontal_component(pitch_rad):
            return (
                initial_tip_j_from_wrist * math.cos(pitch_rad)
                - initial_tip_z_from_wrist * math.sin(pitch_rad)
            )

        initial_horizontal_component = horizontal_component(
            initial_bucket_pitch_rad
        )
        final_horizontal_advance = (
            horizontal_component(max_bucket_pitch_rad)
            - initial_horizontal_component
        )

        # 水平成分が最大になる角度を求め、開始位置からMd, 2*Md, ...
        # の各水平変位へ最初に到達するピッチ角を二分探索する。
        stationary_base = math.atan2(
            -initial_tip_z_from_wrist,
            initial_tip_j_from_wrist,
        )
        peak_candidates = [
            initial_bucket_pitch_rad,
            max_bucket_pitch_rad,
        ]
        for period_offset in range(-2, 3):
            candidate = stationary_base + period_offset * math.pi
            if initial_bucket_pitch_rad < candidate < max_bucket_pitch_rad:
                peak_candidates.append(candidate)
        peak_pitch_rad = max(
            peak_candidates,
            key=horizontal_component,
        )

        pitch_angles_deg = [initial_bucket_pitch_deg]
        full_horizontal_steps = max(
            0,
            int(math.floor((final_horizontal_advance - 1e-12) / Md)),
        )
        previous_pitch_rad = initial_bucket_pitch_rad
        for horizontal_step in range(1, full_horizontal_steps + 1):
            target_component = (
                initial_horizontal_component + horizontal_step * Md
            )
            lower_pitch = previous_pitch_rad
            upper_pitch = peak_pitch_rad
            for _ in range(60):
                middle_pitch = 0.5 * (lower_pitch + upper_pitch)
                if horizontal_component(middle_pitch) < target_component:
                    lower_pitch = middle_pitch
                else:
                    upper_pitch = middle_pitch
            target_pitch = 0.5 * (lower_pitch + upper_pitch)
            pitch_angles_deg.append(math.degrees(target_pitch))
            previous_pitch_rad = target_pitch

        if not math.isclose(
            pitch_angles_deg[-1],
            max_bucket_pitch_deg,
            abs_tol=1e-10,
        ):
            pitch_angles_deg.append(max_bucket_pitch_deg)
        return pitch_angles_deg

    def _scoop_wrist_pitch_samples(
        self,
        initial_tip_j_from_wrist,
        initial_tip_z_from_wrist,
        wrist_travel_distance,
        initial_bucket_pitch_deg,
        max_bucket_pitch_deg,
    ):
        """Return samples whose combined tip motion is at most one j grid."""
        Md = float(self.params['Md'])
        values = (
            initial_tip_j_from_wrist,
            initial_tip_z_from_wrist,
            wrist_travel_distance,
            initial_bucket_pitch_deg,
            max_bucket_pitch_deg,
            Md,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Scoop trajectory parameters must be finite.')
        if Md <= 0.0:
            raise ValueError('Md must be positive.')
        if wrist_travel_distance <= 0.0:
            raise ValueError(
                'scoop_wrist_travel_distance must be positive '
                'for a moving-wrist trajectory.'
            )

        initial_pitch_rad = math.radians(initial_bucket_pitch_deg)
        final_pitch_rad = math.radians(max_bucket_pitch_deg)
        pitch_span_rad = final_pitch_rad - initial_pitch_rad
        if pitch_span_rad < 0.0:
            raise ValueError(
                'scoop initial pitch must not exceed final pitch.'
            )

        def pitch_rad_at(wrist_travel):
            return (
                initial_pitch_rad
                + pitch_span_rad
                * wrist_travel / wrist_travel_distance
            )

        def tip_forward_at(wrist_travel):
            pitch_rad = pitch_rad_at(wrist_travel)
            return (
                wrist_travel
                + initial_tip_j_from_wrist * math.cos(pitch_rad)
                - initial_tip_z_from_wrist * math.sin(pitch_rad)
            )

        # q(s) = s + a*cos(theta(s)) - b*sin(theta(s)) の折返し点を
        # q'(s) = 0 から求め、各単調区間を個別に逆算する。
        turning_travels = []
        if pitch_span_rad > 0.0:
            pitch_rate = pitch_span_rad / wrist_travel_distance
            tip_radius = math.hypot(
                initial_tip_j_from_wrist,
                initial_tip_z_from_wrist,
            )
            turning_ratio = 1.0 / (pitch_rate * tip_radius)
            if turning_ratio <= 1.0 + 1e-12:
                turning_ratio = min(max(turning_ratio, -1.0), 1.0)
                phase = math.atan2(
                    initial_tip_z_from_wrist,
                    initial_tip_j_from_wrist,
                )
                turning_angle = math.asin(turning_ratio)
                base_angles = (
                    turning_angle - phase,
                    math.pi - turning_angle - phase,
                )
                period = 2.0 * math.pi
                for base_angle in base_angles:
                    first_period = math.ceil(
                        (initial_pitch_rad - base_angle) / period
                    )
                    last_period = math.floor(
                        (final_pitch_rad - base_angle) / period
                    )
                    for period_index in range(
                        first_period,
                        last_period + 1,
                    ):
                        pitch_candidate = (
                            base_angle + period_index * period
                        )
                        if (
                            initial_pitch_rad + 1e-12
                            < pitch_candidate
                            < final_pitch_rad - 1e-12
                        ):
                            wrist_candidate = (
                                wrist_travel_distance
                                * (pitch_candidate - initial_pitch_rad)
                                / pitch_span_rad
                            )
                            turning_travels.append(wrist_candidate)

        monotonic_bounds = [0.0]
        for wrist_travel in sorted(turning_travels):
            if not math.isclose(
                wrist_travel,
                monotonic_bounds[-1],
                rel_tol=0.0,
                abs_tol=1e-10,
            ):
                monotonic_bounds.append(wrist_travel)
        if not math.isclose(
            monotonic_bounds[-1],
            wrist_travel_distance,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            monotonic_bounds.append(wrist_travel_distance)

        wrist_travels = [0.0]
        pitch_angles_deg = [initial_bucket_pitch_deg]

        def append_sample(wrist_travel):
            if math.isclose(
                wrist_travel,
                wrist_travel_distance,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                wrist_travel = wrist_travel_distance
                pitch_deg = max_bucket_pitch_deg
            else:
                pitch_deg = math.degrees(
                    pitch_rad_at(wrist_travel)
                )
            wrist_travels.append(wrist_travel)
            pitch_angles_deg.append(pitch_deg)

        for bound_index in range(len(monotonic_bounds) - 1):
            lower_bound = monotonic_bounds[bound_index]
            upper_bound = monotonic_bounds[bound_index + 1]
            lower_tip_forward = tip_forward_at(lower_bound)
            upper_tip_forward = tip_forward_at(upper_bound)
            tip_advance = upper_tip_forward - lower_tip_forward
            increasing = tip_advance >= 0.0
            advance_sign = 1.0 if increasing else -1.0
            full_grid_steps = max(
                0,
                int(math.floor(
                    (abs(tip_advance) - 1e-12) / Md
                )),
            )

            previous_wrist_travel = lower_bound
            for grid_step in range(1, full_grid_steps + 1):
                target_tip_forward = (
                    lower_tip_forward
                    + advance_sign * grid_step * Md
                )
                lower_search = previous_wrist_travel
                upper_search = upper_bound
                for _ in range(60):
                    middle_search = 0.5 * (
                        lower_search + upper_search
                    )
                    middle_tip_forward = tip_forward_at(
                        middle_search
                    )
                    if (
                        middle_tip_forward < target_tip_forward
                    ) == increasing:
                        lower_search = middle_search
                    else:
                        upper_search = middle_search
                wrist_travel = 0.5 * (
                    lower_search + upper_search
                )
                append_sample(wrist_travel)
                previous_wrist_travel = wrist_travel

            if not math.isclose(
                wrist_travels[-1],
                upper_bound,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                append_sample(upper_bound)

        return wrist_travels, pitch_angles_deg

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
        self.current_pushed_volumes_history = []
        self.total_pushed_volume = 0.0
        self.last_pushed_volume = 0.0
        self.trajectory_coords_history = []
        self.last_bucket_pitch_angle = None
        self.last_scoop_pitch_angles = []
        self.last_scoop_wrist_travels = []
        self.last_scoop_wrist_trajectory = []
        self.last_scoop_wrist_position = None
        self.previous_collision = False
        
        initial_sand_volume = np.sum(self.state - self.initial_state) * (self.params['Md']**2)
        self.previous_total_sand_volume = initial_sand_volume

        # 最初は「前回」がないので、現在の行動空間と同じshapeの0で埋める。
        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float32)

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
        
            
            # 開始地点のめり込み判定。_scoop_from_tip()使用時は
            # path[0], path[2], path[4]が開始刃先位置なので、その地形セル
            # より刃先が低い場合に、地形を更新せず1 stepを消費する。
            start_i, start_j = self.xy2ij(path[0], path[2], return_int=True)
            is_collided = False
            tip_ground_height = None
            use_scoop_from_tip = self.params.get(
                'use_scoop_from_tip_function',
                False,
            )
            use_level_scoop = self.params.get(
                            'use_level_scoop',
                            False
                        )
            if (
                use_scoop_from_tip
                and 0 <= start_i < self.state.shape[1]
                and 0 <= start_j < self.state.shape[0]
            ):
                tip_ground_height = float(self.state[start_j, start_i])
                is_collided = bool(path[4] < tip_ground_height)
            
            # 接触判定
            # is_collided = is_collided or self._check_arm_collision(target_pos = target_pos, machine_pos=[machine_x, machine_y])
            
            ##　掘削
            self.state_before_cut = deepcopy(self.state)
            
            if is_collided or path[4] < 0.0:
                # 刃先のめり込みまたは負の高さは掘削キャンセル（空振り）。
                # bullstepやaction/path履歴はこの後の共通処理で更新される。
                cut_volume = 0.0
                pushing_distance = 0.0
                pushed_volume = 0.0
                self.last_pushed_volume = 0.0
                self.previous_collision = True
                
                # 空振りの場合も空の軌跡リストを追加しておく
                self.trajectory_coords_history.append([])
                if use_scoop_from_tip:
                    self.last_bucket_pitch_angle = None
                    self.last_scoop_pitch_angles = []
                    self.last_scoop_wrist_travels = []
                    self.last_scoop_wrist_trajectory = []
                    self.last_scoop_wrist_position = None
            elif use_scoop_from_tip:
                if use_level_scoop:
                    self.previous_collision = False
                    cut_volume, pushing_distance = self._level_scoop(path) # pathは単一パス
                    pushed_volume = self.last_pushed_volume
                else:
                    self.previous_collision = False
                    cut_volume, pushing_distance = self._scoop_from_tip(path) # pathは単一パス
                    pushed_volume = self.last_pushed_volume
            else:
                # 通常通り掘削
                self.previous_collision = False
                cut_volume, pushing_distance = self._cut(path) # pathは単一パス
                pushed_volume = self.last_pushed_volume
                
            self.total_volume += cut_volume
            self.total_pushed_volume += pushed_volume
            self.current_volumes_history.append(cut_volume)
            self.total_volumes_history.append(self.total_volume)

            ## 環境情報の更新
            self.bullstep += 1
            # 次のステップの観測として使うため、行動空間と同じshapeで保存する。
            action_array = np.asarray(action, dtype=np.float32)
            if action_array.shape != self.action_space.shape:
                raise ValueError(
                    "action shape must match action_space: "
                    f"expected {self.action_space.shape}, got {action_array.shape}."
                )
            self.prev_action = action_array.copy()
            observation = self.state2obs()
            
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
            
            # --- デバッグ用: 軌道のZ座標をプロットして保存 ---
            # if trajectory_for_this_step:
            #     import matplotlib.pyplot as plt
            #     z_coords = [p[2] for p in trajectory_for_this_step]
            #     Md = self.params['Md']
            #     distance_coords = [i * Md for i in range(len(z_coords))]
            #     plt.figure(figsize=(8, 4))
            #     plt.plot(distance_coords, z_coords, marker='o', linestyle='-', color='b')
            #     plt.title(f"Step {self.bullstep} Trajectory Z-coordinates")
            #     plt.xlabel("Distance [m]")
            #     plt.ylabel("Z Coordinate [m]")
            #     plt.gca().set_aspect('equal', adjustable='box')
            #     plt.grid(True)
            #     plt.tight_layout()
            #     plt.savefig(f"debug_trajectory_step_{self.bullstep}.png")
            #     plt.close()
            # -------------------------------------------------
            
            info = { 
                'current_cut_volume': cut_volume, 
                'total_volume': self.total_volume,
                'current_pushed_volume': pushed_volume,
                'total_pushed_volume': self.total_pushed_volume,
                'bucket_capture_ratio': self.params.get('bucket_capture_ratio', 1.0),
                'effective_capture_ratio': cut_volume / (cut_volume + pushed_volume)
                    if cut_volume + pushed_volume > 0.0 else 0.0,
                'current_state': deepcopy(self.state), # 現在のステップの地形状態をinfoに追加
                'is_collided': is_collided,  #接触判定の結果
                'tip_ground_height': tip_ground_height,
                'physical_path': deepcopy(path),
                'excavation_cancelled': bool(
                    is_collided or path[4] < 0.0
                ),
                # 'is_out_of_obs': is_out_of_obs, #観測範囲外判定の結果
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
            cut_volume, pushing_distance = self._cut(path) # 単一パスを渡す
            pushed_volume = self.last_pushed_volume
            
            self.total_volume += cut_volume
            self.total_pushed_volume += pushed_volume

            self.current_volumes_history.append(cut_volume)
            self.current_pushed_volumes_history.append(pushed_volume)
            self.total_volumes_history.append(self.total_volume)


            ## 環境情報の更新
            self.bullstep += 1

            observation = self.state2obs()
            reward = self.reward_func_cut(state=deepcopy(self.state), state_before=self.state_before_cut, 
                                          cut_volume=cut_volume, total_volume=self.total_volume, path=path,
                                          pushing_distance=pushing_distance)
            
            self.states_history.append(deepcopy(self.state))

            ##　終了判定
            # 終了判定は総掘削量(total_volume)にのみ依存するため、不要な引数(cut_volume)を削除します。
            terminated = self.is_terminated_cut(total_volume=self.total_volume)
            truncated = self.is_truncated_cut()
            
            info = { 
                'current_cut_volume': cut_volume, 
                'total_volume': self.total_volume,
                'current_pushed_volume': pushed_volume,
                'effective_capture_ratio': cut_volume / (cut_volume + pushed_volume)
                    if cut_volume + pushed_volume > 0.0 else 0.0,
                'total_pushed_volume': self.total_pushed_volume,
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
            _state, updated, _, pushed_volume = step_forward.step_forward(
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
                step_forward.StepMode.PUSHING,
                0.0,
                -1.0,
                1,
                int(self.params.get('push_forward_grid_offset', 2)))
            
            ## pushed_volume : 前方へ移動した土砂量
            ## すべりが生じた場合のみslopupを行う。
            if pushed_volume > 0:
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
        直線経路に沿って土砂を掘削し、設定したモードでバケット流入分と押出し分へ分配する。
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
        wrist_offset_along_path = float(
            self.params.get('bucket_wrist_offset_along_path', -1.0)
        )
        wrist_offset_z = float(self.params.get('bucket_wrist_offset_z', 1.0))
        max_bucket_pitch_deg = float(
            self.params.get('bucket_max_pitch_angle', 60.0)
        )
        if not all(math.isfinite(value) for value in (
            wrist_offset_along_path, wrist_offset_z, max_bucket_pitch_deg
        )):
            raise ValueError('Bucket wrist offsets and pitch angle must be finite.')
        if math.hypot(wrist_offset_along_path, wrist_offset_z) <= 1e-12:
            raise ValueError('The bucket tip and virtual wrist must not coincide.')
        if not 0.0 <= max_bucket_pitch_deg <= 180.0:
            raise ValueError('bucket_max_pitch_angle must be in [0, 180].')
        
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

        # ブレード姿勢は180度ごとに等価なので、CIP回転角を[-90, 90)へ
        # 正規化して地形の回転量を最小化する。反転した進行方向は
        # step_forwardのj_directionで表現する。
        raw_cip_direction = -route_direction + tilt
        cip_direction = (raw_cip_direction + 90.0) % 180.0 - 90.0

        ## cip
        _state = cip.cip(self.state, cip_direction)
        state_without_push = deepcopy(_state)

        ## ブレードの中心座標を計算
        istart, jstart = self.xy2ij(xs, ys, return_int=False, cip_direction=cip_direction)
        iend, jend = self.xy2ij(xe, ye, return_int=False, cip_direction=cip_direction)
        j_direction = 1 if jend >= jstart else -1
        jlen = np.linspace(jstart, jend, num=abs(int(round(jend))-int(round(jstart)))+1)
        ilen = np.linspace(istart, iend, num=jlen.shape[0])

        ## updated配列の作成
        updated = np.zeros(_state.shape, dtype=bool)
        """
        updated配列はslopupの計算速度を軽減するためのもの。
        各グリッドに対して周囲8グリッドの土砂量が更新されたらTrueとし，その部分のみslopupを行う。
        """
        total_cut_volume = 0.0 # 掘削した総土量を初期化
        pushing_distance = 0.0
        total_pushed_volume = 0.0
        scoop_start_len = None # 掬い上げ開始位置を記録する変数
        curve_start_index = None
        current_bucket_pitch_deg = 0.0
        
        trajectory_for_this_step = [] # このステップの軌跡を保存するリスト

        mode_name = self.params.get('cut_step_forward_mode', 'excavation')
        step_mode = self._get_step_forward_mode(mode_name)
        bucket_capture_ratio = float(self.params.get('bucket_capture_ratio', 1.0))
        if not 0.0 <= bucket_capture_ratio <= 1.0:
            raise ValueError(
                f"bucket_capture_ratio must be in [0.0, 1.0]: {bucket_capture_ratio}"
            )
        mobilization_ratio = float(
            self.params.get('cut_mobilization_ratio', 1.0)
        )
        if (
            not math.isfinite(mobilization_ratio)
            or not 0.0 <= mobilization_ratio <= 1.0
        ):
            raise ValueError(
                'cut_mobilization_ratio must be finite and in '
                f'[0.0, 1.0]: {mobilization_ratio}'
            )
        slopup_each_substep = self.params.get('cut_slopup_each_substep', True)
        continue_pushing_after_bucket_full = bool(
            self.params.get('hybrid_continue_pushing_after_bucket_full', False)
        )
        bucket_volume_limit = self.params.get('Bucket_volume', float('inf'))
        bucket_full_tolerance = (
            max(1e-12, abs(bucket_volume_limit) * 1e-12)
            if math.isfinite(bucket_volume_limit)
            else 0.0
        )
         
        self.max_cut_vol = 0.0

        # 円弧部分は先端が進行方向へMdだけ水平移動するごとに
        # 1回掘削する。最大ピッチ角の終点は最後の端数区間として
        # 必ず含め、プロット点と掘削サブステップを1対1にする。
        initial_tip_j_from_wrist = -wrist_offset_along_path
        initial_tip_z_from_wrist = -wrist_offset_z
        curve_pitch_angles_deg = self._bucket_arc_pitch_angles(
            initial_tip_j_from_wrist,
            initial_tip_z_from_wrist,
            max_bucket_pitch_deg,
        )
        curve_rotation_steps = len(curve_pitch_angles_deg) - 1
        maximum_substep_count = (
            len(ilen) + curve_rotation_steps + 1
        )

        ## 一押しの計算
        for k in range(maximum_substep_count):
            # 円弧終点（最大ピッチ角）で1回計算した後に終了する。
            if (
                curve_start_index is not None
                and k > curve_start_index + curve_rotation_steps
            ):
                break
            # 既定では満杯時に経路を終了する。継続設定がTrueなら、
            # 残容量0により以後の土砂をすべて押出し側へ回して続行する。
            if (
                step_mode == step_forward.StepMode.HYBRID
                and not continue_pushing_after_bucket_full
                and math.isfinite(bucket_volume_limit)
                and total_cut_volume
                >= bucket_volume_limit - bucket_full_tolerance
            ):
                break
            
            progress_len = k * Md
            if (
                curve_start_index is None
                and progress_len > excavation_len
            ):
                break

            # 円弧開始後は固定手首を基準に位置を計算するため、
            # 元の直線経路配列の末端を越えても円弧を完了できる。
            nominal_index = min(k, len(ilen) - 1)
            nominal_i = round(ilen[nominal_index].item(), 6)
            nominal_j = round(jlen[nominal_index].item(), 6)
            scoop_threshold = self.params['scoop_threshold']

            # 残り掘削距離が0.6m（グリッド3つ分）以下かどうかの判定
            is_near_end = progress_len >= (excavation_len - 0.6)
            use_arc_trajectory = (
                curve_start_index is not None
                or (
                    math.isfinite(curve_div)
                    and (
                        total_cut_volume >= scoop_threshold
                        or is_near_end
                    )
                )
            )

            if not use_arc_trajectory:
                # 直線区間ではバケット底面を水平（ピッチ角0度）とする。
                i = nominal_i
                j = nominal_j
                z = path[4]
                current_bucket_pitch_deg = 0.0
            else:
                if scoop_start_len is None:
                    # 曲線開始時の先端位置から仮想手首を一度だけ求め、
                    # 以降はその手首をj-z平面内で固定する。
                    scoop_start_len = progress_len
                    curve_start_index = k
                    curve_tip_i = nominal_i
                    curve_wrist_j = (
                        nominal_j
                        + j_direction * wrist_offset_along_path / Md
                    )
                    curve_wrist_z = path[4] + wrist_offset_z
                    initial_tip_j_from_wrist = -wrist_offset_along_path
                    initial_tip_z_from_wrist = -wrist_offset_z

                arc_substep_index = min(
                    max(k - curve_start_index, 0),
                    curve_rotation_steps,
                )
                current_bucket_pitch_deg = curve_pitch_angles_deg[
                    arc_substep_index
                ]
                pitch_rad = math.radians(current_bucket_pitch_deg)

                # 手首から先端への初期ベクトルを回転するため、先端は
                # 半径hypot(offset_along_path, offset_z)の円弧上を動く。
                tip_j_from_wrist = (
                    initial_tip_j_from_wrist * math.cos(pitch_rad)
                    - initial_tip_z_from_wrist * math.sin(pitch_rad)
                )
                tip_z_from_wrist = (
                    initial_tip_j_from_wrist * math.sin(pitch_rad)
                    + initial_tip_z_from_wrist * math.cos(pitch_rad)
                )
                i = curve_tip_i
                j = curve_wrist_j + j_direction * tip_j_from_wrist / Md
                z = curve_wrist_z + tip_z_from_wrist

            i = round(i, 6)
            j = round(j, 6)

            # --- 軌道座標の記録 ---
            # 1. 回転後の座標(i, j)を、回転前の座標(i_orig, j_orig)に戻す
            i_orig, j_orig = self.rotate_ij(i, j, -cip_direction)
            # 2. 回転前のグリッド座標をメートル座標(x, y)に変換
            x = i_orig * Md - MOx
            y = j_orig * Md - MOy
            # 3. [x, y, z]をリストに追加
            trajectory_for_this_step.append([x, y, z])
            # --- ここまで ---


            ## ブレードの存在領域を計算する。
            i_min, i_max = i-B_width/Md/2, i+B_width/Md/2
            j_min = j-j_direction*B_tick/Md

            bucket_remaining = max(bucket_volume_limit - total_cut_volume, 0.0)
            if step_mode != step_forward.StepMode.HYBRID:
                bucket_remaining = -1.0

            # すべり面より上の土砂をバケット流入分と押出し分へ分配する
            (
                _state_after,
                updated_after,
                bucket_inflow_volume,
                pushed_volume,
            ) = step_forward.step_forward(
                _state,
                updated,
                int(i_min + 0.5 + 1e-7),
                int(i_max + 0.5 + 1e-7),
                int(j + 1e-7),
                int(j_min + 1e-7),
                z,
                As,
                Md,
                S_dist,
                step_mode,
                bucket_capture_ratio,
                bucket_remaining,
                j_direction,
                int(self.params.get('push_forward_grid_offset', 2)),
                mobilization_ratio,
            )

            
            if (
                step_mode == step_forward.StepMode.EXCAVATION
                and total_cut_volume + bucket_inflow_volume > bucket_volume_limit
            ):
                break

            _state = _state_after
            updated = updated_after
            total_cut_volume += bucket_inflow_volume
            total_pushed_volume += pushed_volume
            if pushed_volume > 0.0:
                pushing_distance += Md

            self.max_cut_vol = max(self.max_cut_vol, bucket_inflow_volume)

            affected_volume = bucket_inflow_volume + pushed_volume
            if affected_volume > 0.0 and slopup_each_substep:
                # バケット領域を固定しつつ、各1グリッド移動直後に崩落させる
                mask = np.ones(_state.shape, dtype=bool)
                if j_direction > 0:
                    blade_j_slice = slice(int(j_min)+1, int(j)+1)
                else:
                    blade_j_slice = slice(int(j), int(j_min)+1)
                mask[blade_j_slice, int(i_min):int(i_max)] = False
                _state, updated, _ = self._slopup(
                    _state,
                    n_loop=Ns,
                    mask=mask,
                    updated=updated,
                )
            ## アニメーション描画
            blade_position = {'i_min':i_min, 'i_max':i_max, 'j_min':j_min, 'j':j}
            information = {
                'paths_ij_history':self.paths_ij_history, 
                'current_path':[(int(ilen[0].item()), int(jlen[0].item())), (i, j)], 
                }
            if (self.utils.render_mode=='realtime' or self.utils.render_mode=='bufferonly') and k%R_thinning==0:
                self.utils.show_state_in_step(_state, cip_direction, blade_position, information)
        
        # このステップの軌跡リストを、エピソード全体の履歴リストに追加
        self.trajectory_coords_history.append(trajectory_for_this_step)
        self.last_bucket_pitch_angle = current_bucket_pitch_deg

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

        self.last_pushed_volume = total_pushed_volume
        return total_cut_volume, pushing_distance

    def _scoop_from_wrist(
        self, path, level_distance=0.0, wrist_travel_distance_override=None,
    ):
        """水平移動する手首を中心にバケットを回転させて掘削する。

        path : [x_wrist, x_direction, y_wrist, y_direction,
                z_wrist, tilt]

        (x_wrist, y_wrist, z_wrist) は巻き込み開始時の手首位置。
        (x_direction, y_direction) は巻き込み方向を決める参照点であり、
        手首や刃先の終点ではない。移動距離が0なら従来の固定手首円弧軌道を
        使用する。level_distance > 0の場合、巻き込み開始刃先から逆方向へ
        level_distanceだけ戻った地点を始点とし、同じ高さ・ピッチで直進して
        から巻き込む。直線と円弧でバケット容量と土砂処理を共有する。
        """
        if len(path) != 6:
            raise ValueError('scoop path must contain six values.')
        path = [float(value) for value in path]
        if not all(math.isfinite(value) for value in path):
            raise ValueError('scoop path values must be finite.')

        self.push_num += 1

        Md = self.params['Md']
        B_width = self.params['B_width']
        B_tick = self.params['B_tick']
        As = self.params['As']
        Ns = self.params['Ns']
        MOx = self.params['MOx']
        MOy = self.params['MOy']
        S_dist = self.params['S_dist']
        Nw = self.params['Nw']
        R_thinning = self.params['R_thinning']
        wrist_offset_along_path = float(
            self.params.get('bucket_wrist_offset_along_path', -1.0)
        )
        wrist_offset_z = float(self.params.get('bucket_wrist_offset_z', 1.0))
        initial_bucket_pitch_deg = float(
            self.params.get('scoop_initial_pitch_angle', -30.0)
        )
        max_bucket_pitch_deg = float(
            self.params.get(
                'scoop_final_pitch_angle',
                self.params.get('bucket_max_pitch_angle', 60.0),
            )
        )
        wrist_travel_distance = float(
            self.params.get('scoop_wrist_travel_distance', 0.0)
            if wrist_travel_distance_override is None
            else wrist_travel_distance_override
        )
        level_distance = float(level_distance)
        if not all(math.isfinite(value) for value in (
            wrist_offset_along_path,
            wrist_offset_z,
            initial_bucket_pitch_deg,
            max_bucket_pitch_deg,
            wrist_travel_distance,
            level_distance,
        )):
            raise ValueError(
                'Bucket wrist offsets, pitch angles, and travel distances '
                'must be finite.'
            )
        if wrist_travel_distance < 0.0:
            raise ValueError(
                'scoop_wrist_travel_distance must be non-negative.'
            )
        if level_distance < 0.0:
            raise ValueError('level_scoop_straight_distance must be non-negative.')
        if math.hypot(wrist_offset_along_path, wrist_offset_z) <= 1e-12:
            raise ValueError('The bucket tip and virtual wrist must not coincide.')
        if not 0.0 <= max_bucket_pitch_deg <= 180.0:
            raise ValueError('scoop final pitch angle must be in [0, 180].')
        if not -180.0 <= initial_bucket_pitch_deg <= max_bucket_pitch_deg:
            raise ValueError(
                'scoop_initial_pitch_angle must be in '
                '[-180, scoop final pitch angle].'
            )

        wrist_x, direction_x = path[0], path[1]
        wrist_y, direction_y = path[2], path[3]
        wrist_z = path[4]
        tilt = path[5]
        direction_distance = math.hypot(
            direction_x - wrist_x,
            direction_y - wrist_y,
        )
        if direction_distance <= 1e-6:
            raise ValueError(
                'scoop direction point must differ from the wrist position.'
            )

        state_before_push = deepcopy(self.state)
        route_direction = math.degrees(math.atan2(
            direction_x - wrist_x,
            direction_y - wrist_y,
        ))
        raw_cip_direction = -route_direction + tilt
        cip_direction = (raw_cip_direction + 90.0) % 180.0 - 90.0

        _state = cip.cip(self.state, cip_direction)
        state_without_push = deepcopy(_state)

        wrist_i, wrist_j = self.xy2ij(
            wrist_x,
            wrist_y,
            return_int=False,
            cip_direction=cip_direction,
        )
        direction_i, direction_j = self.xy2ij(
            direction_x,
            direction_y,
            return_int=False,
            cip_direction=cip_direction,
        )
        if math.isclose(direction_j, wrist_j, abs_tol=1e-9):
            raise ValueError(
                'scoop direction is degenerate after terrain rotation.'
            )
        j_direction = 1 if direction_j > wrist_j else -1

        updated = np.zeros(_state.shape, dtype=bool)
        total_cut_volume = 0.0
        total_pushed_volume = 0.0
        pushing_distance = 0.0
        trajectory_for_this_step = []
        wrist_trajectory_for_this_step = []
        current_bucket_pitch_deg = initial_bucket_pitch_deg
        previous_tip_j = None

        mode_name = self.params.get(
            'scoop_step_forward_mode',
            self.params.get('cut_step_forward_mode', 'excavation'),
        )
        step_mode = self._get_step_forward_mode(mode_name)
        bucket_capture_ratio = float(
            self.params.get('bucket_capture_ratio', 1.0)
        )
        if not 0.0 <= bucket_capture_ratio <= 1.0:
            raise ValueError(
                f"bucket_capture_ratio must be in [0.0, 1.0]: "
                f"{bucket_capture_ratio}"
            )
        mobilization_ratio = float(
            self.params.get('scoop_mobilization_ratio', 1.0)
        )
        if (
            not math.isfinite(mobilization_ratio)
            or not 0.0 <= mobilization_ratio <= 1.0
        ):
            raise ValueError(
                'scoop_mobilization_ratio must be finite and in '
                f'[0.0, 1.0]: {mobilization_ratio}'
            )
        slopup_each_substep = self.params.get(
            'scoop_slopup_each_substep',
            self.params.get('cut_slopup_each_substep', False),
        )
        continue_pushing_after_bucket_full = bool(
            self.params.get('hybrid_continue_pushing_after_bucket_full', False)
        )
        bucket_volume_limit = self.params.get(
            'Bucket_volume', float('inf')
        )
        bucket_full_tolerance = (
            max(1e-12, abs(bucket_volume_limit) * 1e-12)
            if math.isfinite(bucket_volume_limit)
            else 0.0
        )

        initial_tip_j_from_wrist = -wrist_offset_along_path
        initial_tip_z_from_wrist = -wrist_offset_z
        if wrist_travel_distance == 0.0:
            pitch_angles_deg = self._bucket_arc_pitch_angles(
                initial_tip_j_from_wrist,
                initial_tip_z_from_wrist,
                max_bucket_pitch_deg,
                initial_bucket_pitch_deg,
            )
            wrist_travels = [0.0] * len(pitch_angles_deg)
        else:
            (
                wrist_travels,
                pitch_angles_deg,
            ) = self._scoop_wrist_pitch_samples(
                initial_tip_j_from_wrist,
                initial_tip_z_from_wrist,
                wrist_travel_distance,
                initial_bucket_pitch_deg,
                max_bucket_pitch_deg,
            )
        if level_distance > 0.0:
            # 巻き込み開始点は円弧側だけで処理し、直線側では重複させない。
            level_step_count = max(1, int(math.ceil(level_distance / Md - 1e-10)))
            level_wrist_offsets = [
                step * Md - level_distance
                for step in range(level_step_count)
            ]
            wrist_travels = level_wrist_offsets + wrist_travels
            pitch_angles_deg = (
                [initial_bucket_pitch_deg] * level_step_count
                + pitch_angles_deg
            )
        initial_pitch_rad = math.radians(initial_bucket_pitch_deg)
        initial_tip_j_component = (
            initial_tip_j_from_wrist * math.cos(initial_pitch_rad)
            - initial_tip_z_from_wrist * math.sin(initial_pitch_rad)
        )
        initial_tip_j = (
            wrist_j
            + j_direction * (initial_tip_j_component - level_distance) / Md
        )

        self.max_cut_vol = 0.0
        executed_pitch_angles = []
        executed_wrist_travels = []
        for substep_index, (wrist_travel, pitch_deg) in enumerate(
            zip(wrist_travels, pitch_angles_deg)
        ):
            if (
                step_mode == step_forward.StepMode.HYBRID
                and not continue_pushing_after_bucket_full
                and math.isfinite(bucket_volume_limit)
                and total_cut_volume
                >= bucket_volume_limit - bucket_full_tolerance
            ):
                break

            current_bucket_pitch_deg = pitch_deg
            pitch_rad = math.radians(current_bucket_pitch_deg)
            tip_j_from_wrist = (
                initial_tip_j_from_wrist * math.cos(pitch_rad)
                - initial_tip_z_from_wrist * math.sin(pitch_rad)
            )
            tip_z_from_wrist = (
                initial_tip_j_from_wrist * math.sin(pitch_rad)
                + initial_tip_z_from_wrist * math.cos(pitch_rad)
            )

            # CIP後のj方向へ手首を並進し、その手首中心に刃先を回転する。
            current_wrist_i = wrist_i
            current_wrist_j = wrist_j + j_direction * wrist_travel / Md
            i = round(current_wrist_i, 6)
            j = round(
                current_wrist_j + j_direction * tip_j_from_wrist / Md,
                6,
            )
            z = wrist_z + tip_z_from_wrist

            i_orig, j_orig = self.rotate_ij(i, j, -cip_direction)
            x = i_orig * Md - MOx
            y = j_orig * Md - MOy
            wrist_i_orig, wrist_j_orig = self.rotate_ij(
                current_wrist_i,
                current_wrist_j,
                -cip_direction,
            )
            current_wrist_x = wrist_i_orig * Md - MOx
            current_wrist_y = wrist_j_orig * Md - MOy

            i_min, i_max = i-B_width/Md/2, i+B_width/Md/2
            j_min = j-j_direction*B_tick/Md
            bucket_remaining = max(
                bucket_volume_limit - total_cut_volume,
                0.0,
            )
            if step_mode != step_forward.StepMode.HYBRID:
                bucket_remaining = -1.0

            (
                _state_after,
                updated_after,
                bucket_inflow_volume,
                pushed_volume,
            ) = step_forward.step_forward(
                _state,
                updated,
                int(i_min + 0.5 + 1e-7),
                int(i_max + 0.5 + 1e-7),
                int(j + 1e-7),
                int(j_min + 1e-7),
                z,
                As,
                Md,
                S_dist,
                step_mode,
                bucket_capture_ratio,
                bucket_remaining,
                j_direction,
                int(self.params.get('push_forward_grid_offset', 2)),
                mobilization_ratio,
            )

            if (
                step_mode == step_forward.StepMode.EXCAVATION
                and total_cut_volume + bucket_inflow_volume
                > bucket_volume_limit
            ):
                break

            _state = _state_after
            updated = updated_after
            total_cut_volume += bucket_inflow_volume
            total_pushed_volume += pushed_volume
            self.max_cut_vol = max(
                self.max_cut_vol,
                bucket_inflow_volume,
            )
            trajectory_for_this_step.append([x, y, z])
            wrist_trajectory_for_this_step.append([
                current_wrist_x,
                current_wrist_y,
                wrist_z,
            ])
            executed_pitch_angles.append(current_bucket_pitch_deg)
            executed_wrist_travels.append(level_distance + wrist_travel)

            if previous_tip_j is not None and pushed_volume > 0.0:
                pushing_distance += abs(j - previous_tip_j) * Md
            previous_tip_j = j

            affected_volume = bucket_inflow_volume + pushed_volume
            if affected_volume > 0.0 and slopup_each_substep:
                mask = np.ones(_state.shape, dtype=bool)
                if j_direction > 0:
                    blade_j_slice = slice(int(j_min)+1, int(j)+1)
                else:
                    blade_j_slice = slice(int(j), int(j_min)+1)
                mask[blade_j_slice, int(i_min):int(i_max)] = False
                _state, updated, _ = self._slopup(
                    _state,
                    n_loop=Ns,
                    mask=mask,
                    updated=updated,
                )

            blade_position = {
                'i_min': i_min,
                'i_max': i_max,
                'j_min': j_min,
                'j': j,
            }
            information = {
                'paths_ij_history': self.paths_ij_history,
                'current_path': [
                    (int(wrist_i), int(initial_tip_j)),
                    (i, j),
                ],
            }
            if (
                self.utils.render_mode in ('realtime', 'bufferonly')
                and substep_index % R_thinning == 0
            ):
                self.utils.show_state_in_step(
                    _state,
                    cip_direction,
                    blade_position,
                    information,
                )

        self.trajectory_coords_history.append(trajectory_for_this_step)
        self.last_bucket_pitch_angle = current_bucket_pitch_deg
        self.last_scoop_pitch_angles = executed_pitch_angles
        self.last_scoop_wrist_travels = executed_wrist_travels
        self.last_scoop_wrist_trajectory = wrist_trajectory_for_this_step
        # 互換属性には固定の開始位置ではなく、実行できた最終手首位置を格納する。
        if wrist_trajectory_for_this_step:
            self.last_scoop_wrist_position = list(
                wrist_trajectory_for_this_step[-1]
            )
        else:
            self.last_scoop_wrist_position = [wrist_x, wrist_y, wrist_z]

        _state, updated, _ = self._slopup(
            _state,
            n_loop=Nw,
            updated=updated,
        )
        state_after_push = cip.cip(_state, -cip_direction)
        state_without_push = cip.cip(state_without_push, -cip_direction)
        self.state = cip_fix.cip_fix(
            state_after_push,
            state_before_push,
            state_without_push,
        )

        information = {'paths_ij_history': self.paths_ij_history}
        if self.utils.render_mode in ('realtime', 'onstep'):
            self.utils.show_state(
                state=self.state,
                show=True,
                information=information,
            )
        elif self.utils.render_mode == 'bufferonly':
            self.step_end_frames.append(
                self.utils.show_state(
                    state=self.state,
                    show=False,
                    information=information,
                    return_img=True,
                )
            )

        self.last_pushed_volume = total_pushed_volume
        return total_cut_volume, pushing_distance
    
    def _scoop_from_tip(
        self, path, *, level_distance=0.0, wrist_travel_distance_override=None,
    ):
        """刃先の初期位置を基準に巻き込み掘削を行う。

        path : [x_tip, x_direction, y_tip, y_direction, z_tip, tilt]

        (x_tip, y_tip, z_tip) は開始ピッチにおける刃先位置。
        (x_direction, y_direction) は掘削方向を決める参照点であり、
        刃先や手首の終点ではない。指定された刃先位置と開始姿勢から
        仮想手首位置を逆算し、手首基準の実装へ処理を委譲する。
        level_distance > 0ならpathの刃先から直線的に進んだ位置で
        巻き込みを始める。
        """
        if len(path) != 6:
            raise ValueError('scoop path must contain six values.')
        path = [float(value) for value in path]
        if not all(math.isfinite(value) for value in path):
            raise ValueError('scoop path values must be finite.')

        tip_x, direction_x = path[0], path[1]
        tip_y, direction_y = path[2], path[3]
        tip_z = path[4]
        tilt = path[5]

        direction_dx = direction_x - tip_x
        direction_dy = direction_y - tip_y
        direction_distance = math.hypot(direction_dx, direction_dy)
        if direction_distance <= 1e-6:
            raise ValueError(
                'scoop direction point must differ from the tip position.'
            )
        level_distance = float(level_distance)
        if not math.isfinite(level_distance) or level_distance < 0.0:
            raise ValueError(
                'level_scoop_straight_distance must be finite and non-negative.'
            )
        if level_distance > 0.0:
            advance_x = level_distance * direction_dx / direction_distance
            advance_y = level_distance * direction_dy / direction_distance
            tip_x += advance_x
            tip_y += advance_y
            direction_x += advance_x
            direction_y += advance_y

        wrist_offset_along_path = float(
            self.params.get('bucket_wrist_offset_along_path', -1.0)
        )
        wrist_offset_z = float(
            self.params.get('bucket_wrist_offset_z', 1.0)
        )
        initial_bucket_pitch_deg = float(
            self.params.get('scoop_initial_pitch_angle', -30.0)
        )
        if not all(math.isfinite(value) for value in (
            wrist_offset_along_path,
            wrist_offset_z,
            initial_bucket_pitch_deg,
        )):
            raise ValueError(
                'Bucket wrist offsets and initial pitch must be finite.'
            )
        if math.hypot(wrist_offset_along_path, wrist_offset_z) <= 1e-12:
            raise ValueError('The bucket tip and virtual wrist must not coincide.')

        # _scoop_from_wrist()と同じCIP座標系を先に構成する。
        # tiltが0でない場合も、CIP後のi方向へ刃先位置がずれないよう、
        # この座標系内で刃先から手首を逆算する。
        route_direction = math.degrees(math.atan2(
            direction_dx,
            direction_dy,
        ))
        raw_cip_direction = -route_direction + tilt
        cip_direction = (raw_cip_direction + 90.0) % 180.0 - 90.0

        tip_i, tip_j = self.xy2ij(
            tip_x,
            tip_y,
            return_int=False,
            cip_direction=cip_direction,
        )
        _, direction_j = self.xy2ij(
            direction_x,
            direction_y,
            return_int=False,
            cip_direction=cip_direction,
        )
        if math.isclose(direction_j, tip_j, abs_tol=1e-9):
            raise ValueError(
                'scoop direction is degenerate after terrain rotation.'
            )
        j_direction = 1 if direction_j > tip_j else -1

        initial_tip_j_from_wrist = -wrist_offset_along_path
        initial_tip_z_from_wrist = -wrist_offset_z
        initial_pitch_rad = math.radians(initial_bucket_pitch_deg)
        tip_j_component = (
            initial_tip_j_from_wrist * math.cos(initial_pitch_rad)
            - initial_tip_z_from_wrist * math.sin(initial_pitch_rad)
        )
        tip_z_component = (
            initial_tip_j_from_wrist * math.sin(initial_pitch_rad)
            + initial_tip_z_from_wrist * math.cos(initial_pitch_rad)
        )

        Md = float(self.params['Md'])
        if not math.isfinite(Md) or Md <= 0.0:
            raise ValueError('Md must be finite and positive.')
        wrist_i = tip_i
        wrist_j = tip_j - j_direction * tip_j_component / Md
        wrist_z = tip_z - tip_z_component

        wrist_i_orig, wrist_j_orig = self.rotate_ij(
            wrist_i,
            wrist_j,
            -cip_direction,
        )
        wrist_x = wrist_i_orig * Md - self.params['MOx']
        wrist_y = wrist_j_orig * Md - self.params['MOy']

        # _scoop_from_wrist()が同じroute_directionとCIP座標系を再構成
        # できるよう、手首を起点とする等方向の参照点を作る。
        route_direction_rad = math.radians(route_direction)
        wrist_direction_x = (
            wrist_x
            + direction_distance * math.sin(route_direction_rad)
        )
        wrist_direction_y = (
            wrist_y
            + direction_distance * math.cos(route_direction_rad)
        )
        wrist_path = [
            wrist_x,
            wrist_direction_x,
            wrist_y,
            wrist_direction_y,
            wrist_z,
            tilt,
        ]
        return self._scoop_from_wrist(
            wrist_path,
            level_distance=level_distance,
            wrist_travel_distance_override=wrist_travel_distance_override,
        )

    def _scoop(self, path):
        """後方互換用の手首基準入口。新規コードでは基準を明示する。"""
        return self._scoop_from_wrist(path)

    def _level_scoop(self, path):
        """刃先を水平に進め、終点で手首を固定して巻き込む。

        path : [x_tip, x_direction, y_tip, y_direction, z_tip, tilt]
        pathの刃先位置は直線区間の始点。両区間を一回の掘削として扱い、
        流入量・押出し量・容量・CIP・崩落・履歴を共有する。
        既定では1 m直進し、その後の手首移動は0 mとする。
        """
        return self._scoop_from_tip(
            path,
            level_distance=self.params.get('level_scoop_straight_distance', 1.0),
            wrist_travel_distance_override=self.params.get(
                'level_scoop_wrist_travel_distance', 0.0,
            ),
        )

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

            ## 旧_digは純掘削モードを使用する。
            _state_after, updated_after, cut_volume, _ = step_forward.step_forward(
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
                step_forward.StepMode.EXCAVATION,
                1.0,
                -1.0)
            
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

    def calculate_pile_volume(self, state=None):
        """
        指定されたstate（高さマップ）から現在の土砂山の体積を計算する。
        基礎マウンドなど、初期状態からの増分のみを計算対象とする。

        Args:
            state (np.ndarray, optional): 体積を計算したい高さマップ。Noneの場合、self.stateを使用する。

        Returns:
            float: 計算された土砂山の体積 [m^3]。
        """
        if state is None:
            state = self.state

        # 土砂山が置かれる前の状態(self.initial_state)からの差分を計算
        volume_map = state - self.initial_state
        
        # 基礎マウンドより低くなっている部分（掘削された箇所など）は体積計算に含めない
        volume_map = np.maximum(volume_map, 0)

        # 各グリッドの体積 (高さの差分 * 1グリッドの面積) を合計する
        total_volume = np.sum(volume_map) * (self.params['Md']**2)
        return total_volume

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
