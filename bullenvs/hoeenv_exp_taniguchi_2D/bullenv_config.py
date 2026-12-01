"""
BullEnv 2024 Configuration wrapper MASTER
created      : 2024/07/26 by Nakayama Tatsuya 
forked from  : nfs/nakayama/inherit/bullenv_2024/bullenv_2024_master_1003/

final update : 2024/10/03 by *

2024/09/21 継承構造を変更
2024/09/21 多項式近似関数による土砂山生成を追加
2024/09/21 レンダリングの間引きによる高速化を実装

2024/09/22 二値化充填率の計算を実装
2024/09/22 レンダリング範囲をパラメータ化
2024/09/22 パラメータ do_predefined_step を実装
2024/09/22 差分Observetionの実装

2024/09/26 アダプティブ目標範囲の実装

2024/10/01 平行押し時の報酬関数の変更 : _calc_divided_volume_reward()
2024/10/03 報酬関数 _calc_divided_volume_reward() の修正

"""

from .bullenv_base import BullEnvBase
import numpy as np
from copy import deepcopy
from gymnasium import spaces
import math

class Config(BullEnvBase):
    def __init__(self, task='push', **kwargs):
        ext_params = kwargs.get('params', {})
        default_params = {}
        
        """施工環境パラメータ"""
        default_params['Md'] = 0.2 ## 1メッシュの1辺の長さ[m]
        default_params['Mx'] = 50  ## シミュレーション領域長さX[m]
        default_params['My'] = 50  ## シミュレーション領域長さY[m]

        default_params['MOx'] = 35  ## メートル座標系原点x[m]
        default_params['MOy'] = 35  ## メートル座標系原点y[m]

        default_params['Fw'] = 20  ## 基礎マウンド幅x[m]
        default_params['Fh'] = 20  ## 基礎マウンド奥行y[m]

        default_params['Ft'] = 0.4  ## 撒き出し厚，マウンド高さ[m]

        default_params['Pvol'] = 10.0   ## 初期土砂山基準体積[m^3] デフォルト25
        default_params['POx'] = -4.0  ## 土砂山配置x原点[m]
        default_params['POy'] = -2.0  ## 土砂山配置y原点[m]

        # default_params['training_pile_positions'] = [[0,0]]  ## 学習時の土砂山配置を単一位置に固定する場合
        default_params['training_pile_positions'] = [
            [-1, -1], [1, -1], 
            [0, 0], 
            [-1, 1], [1, 1]
            ]  ## 学習時の土砂山配置オプション
        # default_params['validation_pile_positions'] = [[0, 0]]  ## 学習時の土砂山配置オプション
        
        default_params['use_random_pile_position'] = True   ## 学習時に正方形範囲からランダムな位置を生成するか
        default_params['random_pile_position_range'] = 1.0  ## ランダム生成時のXY変動幅（±1.0mの範囲）
        
        default_params['validation_pile_positions'] = [
            [-1, -1], [0, -1], [1, -1], 
            [-1, 0], [0, 0], [1, 0], 
            [-1, 1], [0, 1], [1, 1]
            ]  ## 検証時の土砂山配置オプション[dx, dy]
        

        """目標範囲パラメータ"""
        default_params['Tw'] = 12  ## 目標範囲幅[m]
        default_params['Th'] = 5.2  ## 目標範囲奥行[m]
        default_params['adaptive_Th'] = True  ## 土砂山体積に応じてThを書き換える


        """アクションパラメータ"""
        # default_params['Ays'] = 0 #-12  ## 始点y座標[m]
        # default_params['Aye'] = -8 #10   ## 終点y座標[m]
        default_params['Ays'] = 2.0  ## 観測範囲(j=135)に合わせた始点y座標[m]
        default_params['Aye'] = -6.0   ## 観測範囲(j=175)に合わせた終点y座標[m]
        # default_params['Axmin'] = -11 # (横長)　　  ## 始点x座標最小値
        # default_params['Axmax'] = -1 # (横長)　　  ## 始点x座標最大値
        # default_params['Axmin'] = -10 # (円錐) #-12  ## 始点x座標最小値
        # default_params['Axmax'] = -2 # (円錐) #0   ## 始点x座標最大値
        default_params['Axmin'] = -8.0 # (実機) #-12  ## 始点x座標最小値
        default_params['Axmax'] = 0.0 # (実機) #0   ## 始点x座標最大値
        default_params['Azmin'] = -2.0  ## 掘削深さ最小値[m]
        default_params['Azmax'] = 2.0  ## 掘削深さ最大値[m]
        default_params['relative_scaling_mode'] = False ## Trueの場合は、アクションのz座標を現在の地形の最高地点からの相対値として解釈する。
        # Trueの場合、方策は(x, y)だけを出力し、zは選択地点の現在地表高に固定する。
        default_params['constant_z_mode'] = True

        #極座標アクション用パラメータ ---
        default_params['use_polar_action'] = False  # Trueで極座標、Falseでデカルト座標
        default_params['Ar_min'] = 2.0   # 掘削半径の最小値 [m]
        default_params['Ar_max'] = 8.0  # 掘削半径の最大値 [m]
        # y軸負側半円 (土砂山がある方向) をアクション空間とする
        default_params['Atheta_min'] = -np.pi # 掘削角度の最小値 [rad] (-180度)
        default_params['Atheta_max'] = 0.0      # 掘削角度の最大値 [rad] (0度)
        # --- ▲ここまで追加 ---

        default_params['symmetrical_action_space'] = True  ## アクション空間を原点対称にする

        default_params['Max_step'] = 20  ## 1エピソードの最大ステップ数
        # Trueの場合は目標掘削量で途中終了せず、Max_step回で固定する。
        # このモードでは各stepの掘削量をそのまま報酬に使用する。
        default_params['cut_fixed_horizon'] = False
        
        default_params['predefined_actions'] = []  ## 並行押しをしない場合は空リスト
        #default_params['predefined_actions'] = [[-5.0, -5.0], [5.0, 5.0], [-1.7, -1.7], [1.7, 1.7]]  ## 終了判定後に行う固定アクションのリスト
        default_params['do_predefined_actions'] = False  ## 終了判定後に固定アクションを自動で行う

        """ブルドーザパラメータ"""
        default_params['B_width'] = 1.0## ブレード幅[m]
        default_params['B_tick'] = 0.5  ## ブレード厚[m]
        default_params['B_height'] = 1.85  ## ブレード高さ[m]
        default_params['B_gap'] = 0.2  ## ブレードを浮かせる場合のブレード上げる幅[m]

        default_params['B_dist'] = 0  ## ブレードと車体の距離[m]

        default_params['Dw'] = 3.8  ## ブルドーザ幅[m]
        default_params['Dd'] = 8  ## ブルドーザ奥行き[m]
        default_params['Dh'] = 3.4  ## ブルドーザ高さ[m]
        

        """土砂挙動パラメータ"""
        default_params['Ar'] = 40  ## 安息角[deg]
        default_params['As'] = 45  ## すべり角[deg]
        
        default_params['Ns'] = 10  ## 押し出し時崩落繰り返し回数
        default_params['Nw'] = 1000#10  ## ブルがワープしたあとの繰り返し回数

        default_params['Mdiff'] = 0.001  ## [m] グリッドの変動量がこれを下回ったら完全崩落とする。
        default_params['S_dist'] = 0.4 ## [m] すべりが生じる最大範囲


        """その他"""
        default_params['use_experimental_pile_generator'] = True  ## 実験装置の土砂山生成関数を使用(中山2023/01/24の進捗参照)
        default_params['pile_polynomial_coefficients'] = [
            2.0696192878472877, 
            0.0, 
            -0.9303432890760558, 
            0.5857622127939116, 
            -0.17975481515552316, 
            0.02127309177725789
            ]  ## 土砂山生成関数の係数
        
        default_params['use_thresholding_fillrate'] = True  ## 充填率計算を2値化したstateで行う
        default_params['use_difference_observation'] = False  ## 差分observationを使用する(中山2024/09/19の進捗参照)

        #掘削軌道のパラメータ
        default_params['excavation_end_z'] = 2.5  # 掘削終了時のバケットの高さ [m]
        default_params['excavation_curve_exponent'] = 2.0 # 掘削軌道の曲率を決定する指数, 大きいほど終盤に急上昇
        default_params['excavation_curve_div'] = 4.0 # 掘削軌道の曲率を決定する除数, 大きいほどz方向への移動が抑制
        default_params['excavation_len']=3.0 #掘削の全長
        default_params['Bucket_volume']=1.0 #バケットの容積 [m^3]
        
        
        default_params['high_excavation_len']= 3.0 #x方向の掘削範囲
        default_params['low_excavation_len']= 3.0 #x方向の掘削範囲
        default_params['high_excavation_curve_div'] = 1.0 #掘削軌道の曲率を決定する除数, 大きいほどz方向への移動が抑制
        default_params['low_excavation_curve_div'] = 1.0 # 掘削軌道の曲率を決定する除数, 大きいほどz方向への移動が抑制
        
        # step_forwardの土砂処理モード: 'excavation', 'pushing', 'hybrid'
        default_params['cut_step_forward_mode'] = 'hybrid'
        # hybrid時にcut_arrayからバケットへ流入させる比率 [0.0, 1.0]
        # 残りは進行方向へ押し出される
        default_params['bucket_capture_ratio'] = 0.15
        # すべり面より上の潜在土砂のうち、実際に動員する比率 [0.0, 1.0]
        # 1.0なら従来どおり、すべり面まで地形を低下させる。
        default_params['cut_mobilization_ratio'] = 1.0
        default_params['scoop_mobilization_ratio'] = 1.0
        # step_forwardで押出し分を配置する進行方向の距離 [grid]
        default_params['push_forward_grid_offset'] = 1
        # False: 満杯時に掘削終了、True: 満杯後は押出しだけを継続
        default_params['hybrid_continue_pushing_after_bucket_full'] = True
        # Trueなら_cut内の1グリッドごとのサブステップ直後に崩落計算を行う
        default_params['cut_slopup_each_substep'] = True
        default_params['trajectory_threshold'] = 0.1 #軌道を切り替えるz座標
        
        default_params['scoop_threshold'] = 0.7 # 掬い上げを開始する掘削量 [m^3]

        # 仮想手首まわりのバケット円弧軌道
        # 進行方向を正としたときの「先端から手首」へのオフセット [m]
        default_params['bucket_wrist_offset_along_path'] = -25*0.001*36.8
        # 先端から手首までの鉛直オフセット [m]
        default_params['bucket_wrist_offset_z'] = 35*0.001*36.8
        # scoop_from_tip関数の円弧開始ピッチ角 [deg]（負値を指定可能）
        default_params['scoop_initial_pitch_angle'] = -35.0
        # 円弧区間の最終バケットピッチ角 [deg]
        default_params['bucket_max_pitch_angle'] = 60.0
        # scoop_from_tip関数を用いた学習
        default_params['use_scoop_from_tip_function'] = True

        # scoop中に手首を掘削方向へ水平移動させる距離 [m]
        # 移動中のサブステップは刃先のj変位が最大1グリッドになるよう逆算する
        # 0.0の場合は従来の固定手首円弧軌道を使用する
        default_params['scoop_wrist_travel_distance'] = 1.0

        # _level_scoop専用：水平直線区間と巻き込み中の手首移動距離 [m]
        default_params['level_scoop_straight_distance'] = 1.0
        default_params['level_scoop_wrist_travel_distance'] = 0.0
        default_params['use_level_scoop'] = True

        """J字掬い取り軌道パラメータ (絶対距離指定)"""
        default_params['use_j_scoop_trajectory'] = False       # J字軌道を使用するかどうか
        default_params['j_scoop_dig_in_depth'] = 0.5        # 地面からの掘り下げ深さ [m]
        default_params['j_scoop_lift_height'] = 2.0         # 地面からの最終的な掬い上げ高さ [m]
        default_params['j_scoop_dig_in_distance'] = 1.0       # 掘り下げフェーズの水平距離 [m]
        default_params['j_scoop_horizontal_distance'] = 2.0   # 水平掬い取りフェーズの水平距離 [m]

        """レンダリングパラメータ"""
        default_params['R_thinning'] = 4  ## レンダリング時の間引き間隔。1ですべてのグリッドでレンダリング。
        default_params['R_length'] = 8  ## アニメーション長さ[sec]

        default_params['R_sediment_cmap'] = "Oranges"  ## 土砂のマッピング色
        default_params['R_show_path'] = True  ## パスの描画
        default_params['R_show_blade'] = True  ## ブレードの描画
        default_params['R_show_area'] = True  ## 目標範囲の描画
        # default_params['R_range'] = [None, None, None, None]
        default_params['R_range'] = [-10.0, 2.0, -10.5, 1.5]

        ## レンダリング範囲をxy座標(m)で指定。
        ## 空配列[] で全範囲。
        ## [x_min, x_max, y_min, y_max] で範囲指定。
        ## [None, None, None, None] で自動調整。

        """観測空間(Observation)のパラメータ"""
        default_params['obs_use_difference'] = False # 差分observationを使用するか
        default_params['obs_crop_j'] = [144, 184] # 観測を切り出すj軸(縦)の範囲
        # default_params['obs_crop_i'] = [120, 170] # (横長)　　#観測を切り出すi軸(横)の範囲
        default_params['obs_crop_i'] = [132, 172] # (円錐)     # 観測を切り出すi軸(横)の範囲
        default_params['obs_max_height'] = 3.0       # 観測を正規化する際の最大高さ[m]
        default_params['obs_cnn']=False            #cnnポリシーを用いる場合観測空間をuint8型とする

        default_params.update(ext_params)
        self.params = default_params
        self.task = task

        ## BullEnv Baseの初期化 (observation_space定義後に移動)
        super().__init__(task=self.task, **kwargs)

        # タスクに応じてaction_spaceを上書きする
        # (Baseクラスの__init__で設定された後に行う)
        if self.task == 'cut':
            self.action_space = self.return_action_space_cut()

        # --- 観測空間の定義を修正 ---
        # obs_cnnパラメータに応じて、観測空間のデータ型(dtype)を決定する
        # obs_cnn=True (デフォルト): CnnPolicy向けのuint8形式
        # obs_cnn=False: MLPポリシー向けのfloat32形式
        obs_shape_base = (self.params['obs_crop_j'][1] - self.params['obs_crop_j'][0], 
                          self.params['obs_crop_i'][1] - self.params['obs_crop_i'][0])

        if self.params.get('obs_cnn', True):
            self.observation_space = spaces.Box(low=0, high=255, shape=obs_shape_base + (1,), dtype=np.uint8)
        else:
            self.observation_space = spaces.Dict({
            # 地形データ (40x40)
            "terrain": spaces.Box(low=-np.inf, high=np.inf, shape=obs_shape_base, dtype=np.float32),
            
            # 現在の最高高度地点の i, j 座標とその高さ (z)
            "peak_info": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32),
            
            # 前回の正規化行動。2Dモードでは(x, y)、旧3Dモードでは(x, y, z)。
            "prev_action": spaces.Box(
                low=-1.0,
                high=1.0,
                shape=self.action_space.shape,
                dtype=np.float32,
            ),
            
            "previous_collision": spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32)  # 前回の衝突状況
        })


    """
    このクラスはBullEnvBaseクラスのすべての
    インスタンス変数
        self.state, self.bullstep, etc...
    やメソッド
        self.xy2ij(), etc...
    を直接参照できます。
    """

    def return_action_space(self) -> 'gym.spaces object':
        """アクションスペースを返す"""
        low = np.array([self.params['Axmin'], self.params['Axmin']])
        high = np.array([self.params['Axmax'], self.params['Axmax']])
        if self.params['symmetrical_action_space']:
            low = low + (self.params['Axmax']-self.params['Axmin'])/2
            high = high + (self.params['Axmax']-self.params['Axmin'])/2
        return spaces.Box(low=low, high=high, shape=low.shape, dtype=np.float32)
    
    def return_action_space_cut(self) -> 'gym.spaces object':
        """正規化された掘削開始位置のアクションスペースを返す。"""
        # [-1, 1]に正規化されたアクション空間を定義する
        if self.params.get('constant_z_mode', False):
            if self.params.get('use_polar_action', False):
                raise ValueError(
                    "constant_z_mode=True does not support "
                    "use_polar_action=True. Use Cartesian (x, y) actions."
                )
            return spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        return spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    def state2obs(self, state=None) -> 'observation':
        """stateからobservationを生成"""
        if state is None:
            state = deepcopy(self.state)

        if self.params.get('obs_use_difference', False):
            ## 差分observationを使用
            obs = self._generate_difference_observation(state)
        else:
            ## state全体を使用
            obs = state
      
        previous_collision = np.array(
            [float(self.previous_collision)],
            dtype=np.float32,
)

        # パラメータに基づいて観測範囲を切り出す
        j_min, j_max = self.params.get('obs_crop_j', [0, obs.shape[0]])
        i_min, i_max = self.params.get('obs_crop_i', [0, obs.shape[1]])
        obs = obs[j_min:j_max, i_min:i_max]

        if self.observation_space.dtype == np.uint8:
            # CnnPolicy向けの処理: uint8の画像形式に変換
            # パラメータで指定された最大高さで正規化し、[0, 255]にスケーリング
            max_height = self.params.get('obs_max_height', 3.0)
            # 負の値も0にクリップしてから正規化
            obs_normalized = np.clip(obs, 0.0, max_height) / max_height
            obs_scaled = (obs_normalized * 255).astype(np.uint8)
            # チャンネルの次元を追加 (高さ, 幅, 1)
            obs_reshaped = np.expand_dims(obs_scaled, axis=-1)
            return obs_reshaped
        else:
        #     # MLPポリシー向けの処理: float32のまま返す
            peak_idx = np.unravel_index(np.argmax(self.state), self.state.shape)
            
            # 観測画像の切り出し範囲を基準としたローカル座標（相対座標）に変換する
            local_peak_i = peak_idx[1] - i_min
            local_peak_j = peak_idx[0] - j_min
            
            peak_info = np.array([local_peak_i, local_peak_j, self.state[peak_idx]], dtype=np.float32)

            return {
            "terrain": obs.astype(np.float32),  # 地形データ
            "peak_info": peak_info,             # 現在の最高高度地点の (i, j, z)
            "prev_action": self.prev_action,     # 前回の行動
            "previous_collision": previous_collision  # 前回の衝突状況
        }
    
    def state2obs_dem(self, state=None) -> 'observation':
        """stateからobservationを生成"""
        if state is None:
            state = deepcopy(self.state)

        if self.params.get('obs_use_difference', False):
            ## 差分observationを使用
            obs = self._generate_difference_observation(state)
        else:
            ## state全体を使用
            obs = state

        # パラメータに基づいて観測範囲を切り出す
        j_min, j_max = self.params.get('obs_crop_j', [0, obs.shape[0]])
        i_min, i_max = self.params.get('obs_crop_i', [0, obs.shape[1]])
        obs = obs[j_min:j_max, i_min:i_max]

        if self.observation_space.dtype == np.uint8:
            # CnnPolicy向けの処理: uint8の画像形式に変換
            # パラメータで指定された最大高さで正規化し、[0, 255]にスケーリング
            max_height = self.params.get('obs_max_height', 3.0)
            # 負の値も0にクリップしてから正規化
            obs_normalized = np.clip(obs, 0.0, max_height) / max_height
            obs_scaled = (obs_normalized * 255).astype(np.uint8)
            # チャンネルの次元を追加 (高さ, 幅, 1)
            obs_reshaped = np.expand_dims(obs_scaled, axis=-1)
            return obs_reshaped
        else:
        #     # MLPポリシー向けの処理: float32のまま返す

            return obs.astype(np.float32)

    def determine_reset_options(self, options:dict) -> 'reset options':
        """
        リセット時のオプションを決定
        すでにoptionsが与えられていればそれを用いる。
        """
        is_training = False
        if 'pile_position' not in options.keys():
            if self.params.get('use_random_pile_position', False):
                ## 原点位置を中心とする正方形範囲から任意の連続値点を生成
                pos_range = self.params['random_pile_position_range']
                dx = float(np.random.uniform(-pos_range, pos_range))
                dy = float(np.random.uniform(-pos_range, pos_range))
                options['pile_position'] = [dx, dy]
            else:
                ## 位置はリスト（training_pile_positions）からランダムに選択して固定
                idx = np.random.randint(0, len(self.params['training_pile_positions']))
                options['pile_position'] = self.params['training_pile_positions'][idx]
            
            # 体積をランダム化するために True をセット
            is_training = True
            
        if 'pile_volume' not in options.keys():
            options['pile_volume'] = self._determine_pile_volume(is_training)

        return options
    
    
    def _determine_pile_volume(self, is_training: bool = True) -> 'pile_volume [m^3]':
        """
        リセット時の土砂量を決定
        乱数処理をする場合はここに記述
        """
        base_volume = self.params['Pvol']
        if is_training:
            # 基準体積から ±10% の範囲でランダムに決定
            variation = base_volume * 0.1
            pile_volume = float(np.random.uniform(base_volume - variation, base_volume + variation))
        else:
            pile_volume = base_volume
        return pile_volume

    def _blade_ground_height(self) -> 'ブレード地上高[m]':
        """ブレードの地上高を決定"""
        B_gap = self.params['B_gap']
        Ft = self.params['Ft']
        step = self.bullstep
        
        if step<=1:
            height = Ft + B_gap
        else:
            height = Ft
        return height
    
    def action2path(self, action) -> 'list of path':
        """actionからrouteを生成"""

        action = np.array(action)
        z = self._blade_ground_height()
        if self.params['symmetrical_action_space']:
            action = action - (self.params['Axmax']-self.params['Axmin'])/2

        xs, xe = action[0], action[1]
        ys, ye = self.params['Ays'], self.params['Aye']
        tilt = 0 #[deg]
        return [[xs, xe, ys, ye, z, tilt]]
    
    def action2path_cut(self, action) -> 'list of path':
        """actionからrouteを生成"""
        # モデルから出力された[-1, 1]の2次元アクションを、実際の物理的な座標に変換する
        action_scaled = np.array(action)
        state = deepcopy(self.state)

        # X座標を [-1, 1] から [Axmin, Axmax] へ変換
        x_low = self.params['Axmin']
        x_high = self.params['Axmax']
        xs = np.interp(action_scaled[0], [-1, 1], [x_low, x_high])
        xe = np.interp(action_scaled[1], [-1, 1], [x_low, x_high])
        
        # --- Z座標を環境側で自動設定 ---
        if self.bullstep<3:
            z=self.peak_height_fst-1.25
        else:
            z=0.0

        # --- ここまで ---

        # Y座標とtiltは固定値
        ys, ye = self.params['Ays'], self.params['Aye']
        tilt = 0 #[deg]
        return [[xs, xe, ys, ye, z, tilt]]
    
    def action2path_cut_2(self, action) -> 'list of path':
        """actionからrouteを生成"""
        # モデルから出力された[-1, 1]の2次元アクションを、実際の物理的な座標に変換する
        action_scaled = np.array(action)
        state = deepcopy(self.state)

        # X座標を [-1, 1] から [Axmin, Axmax] へ変換
        x_low = self.params['Axmin']
        x_high = self.params['Axmax']
        xs = np.interp(action_scaled[0], [-1, 1], [x_low, x_high])
        xe = np.interp(action_scaled[1], [-1, 1], [x_low, x_high])
        
        # --- Z座標を環境側で自動設定 ---
        # 現在の地形で最も高い地点の高さを取得し、それを掘削目標高さ(z)とする
        peak_idx_cur = np.unravel_index(np.argmax(state), state.shape)
        peak_height_cur = state[peak_idx_cur]

        z=peak_height_cur - 1.0
        if z<=0.0:
            z=0.0

        # --- ここまで ---

        # Y座標とtiltは固定値
        ys, ye = self.params['Ays'], self.params['Aye']
        tilt = 0 #[deg]
        return [[xs, xe, ys, ye, z, tilt]]
    
    def action2path_cut_3(self, action) -> 'list of path':
        """actionからrouteを生成"""
        # モデルから出力された[-1, 1]の2次元アクションを、実際の物理的な座標に変換する
        action_scaled = np.array(action)
        state = deepcopy(self.state)

        # X座標を [-1, 1] から [Axmin, Axmax] へ変換
        x_low = self.params['Axmin']
        x_high = self.params['Axmax']
        xs = np.interp(action_scaled[0], [-1, 1], [x_low, x_high])
        xe = (x_low + x_high)/2
        # --- Z座標を環境側で自動設定 ---
        # 現在の地形で最も高い地点の高さを取得し、それを掘削目標高さ(z)とする
        peak_idx_cur = np.unravel_index(np.argmax(state), state.shape)
        peak_height_cur = state[peak_idx_cur]

        z=peak_height_cur - 1.0
        if z<=0.0:
            z=0.0

        # Y座標とtiltは固定値
        y_low = self.params['Ays']
        y_high = self.params['Aye']
        ys = np.interp(action_scaled[1], [-1, 1], [y_low, y_high])
        ye = self.params['Aye']
        tilt = 0 #[deg]
        return [[xs, xe, ys, ye, z, tilt]]
    
    def action2path_cut_xyz(self, action) -> 'list of path':
        """正規化actionから6要素の物理的な掘削パスを生成する。"""
        constant_z_mode = self.params.get('constant_z_mode', False)
        expected_shape = (2,) if constant_z_mode else (3,)
        action_scaled = np.asarray(action, dtype=np.float32)
        if action_scaled.shape != expected_shape:
            raise ValueError(
                "Cartesian cut action must have shape "
                f"{expected_shape}, got {action_scaled.shape}."
            )
        # state=deepcopy(self.state)
        
        # X座標を [-1, 1] から [Axmin, Axmax] へ変換
        x_low = self.params['Axmin']
        x_high = self.params['Axmax']
        xs = np.interp(action_scaled[0], [-1, 1], [x_low, x_high])
        xe = (x_low + x_high)/2
        
        # Y座標を [-1, 1] から [Ays, Aye] へ変換
        y_low = self.params['Ays']
        y_high = self.params['Aye']
        ys = np.interp(action_scaled[1], [-1, 1], [y_low, y_high])
        ye = self.params['Aye']

        # 2Dモードでは、選択したXYセルの現在地表高を開始刃先zとする。
        if constant_z_mode:
            tip_i, tip_j = self.xy2ij(xs, ys, return_int=True)
            z = float(self.state[tip_j, tip_i])
        elif self.params['relative_scaling_mode']:
            # 選択したxy座標のグリッドの高さを基準に、相対的なz座標を計算する
            tip_i, tip_j = self.xy2ij(xs, ys, return_int=True)
            tip_ground_height = self.state[tip_j, tip_i]
            z = tip_ground_height + np.interp(action_scaled[2], [-1, 1], [0, 1])
        else:
            z_high = self.params['Azmax']
            z_low = self.params['Azmin']
            z = np.interp(action_scaled[2], [-1, 1], [z_low, z_high])
        
        # tiltは固定値
        tilt = 0 #[deg]
        return [[xs, xe, ys, ye, z, tilt]]
    
    def action2path_cut_polar(self, action) -> 'list of path':
        """
        actionを極座標(半径, 角度, 高さ)として解釈し、掘削パスを生成する。
        終点（本体位置）は(0, 0)で固定。
        """
        action_scaled = np.array(action)

        # 1. アクションを物理量 (r, theta, z) に変換
        # 半径 r
        r_low, r_high = self.params['Ar_min'], self.params['Ar_max']
        r = np.interp(action_scaled[0], [-1, 1], [r_low, r_high])

        # 角度 theta
        # y軸負側半円 (土砂山がある方向) をアクション空間とする
        theta_low, theta_high = self.params['Atheta_min'], self.params['Atheta_max']
        theta = np.interp(action_scaled[1], [-1, 1], [theta_low, theta_high])

        # 高さ z
        z_low, z_high = self.params['Azmin'], self.params['Azmax']
        z = np.interp(action_scaled[2], [-1, 1], [z_low, z_high])

        # 2. 終点 (xe, ye) を設定
        # 本体位置は原点(0,0)に固定
        xe = 0.0
        ye = 0.0
        
        # 3. 極座標から始点 (xs, ys) を計算
        xs = xe + r * np.cos(theta)
        ys = ye + r * np.sin(theta)

        # 4. パスを生成
        tilt = 0  # [deg]
        return [[xs, xe, ys, ye, z, tilt]]

    def summit_path(self, state):
        """
        頂点を通過するパスを作成
        """
        MOx = self.params['MOx']
        MOy = self.params['MOy']
        Md = self.params['Md']

        # 現在の地形で最も高い地点とその高さを取得
        peak_idx_cur = np.unravel_index(np.argmax(state), state.shape)
        peak_x = Md * peak_idx_cur[1] - MOx
        peak_y = Md * peak_idx_cur[0] - MOy
        peak_height_cur = state[peak_idx_cur]

        # xe, Y座標, tiltは固定値
        x_low = self.params['Axmin']
        x_high = self.params['Axmax']
        xe = (x_low + x_high)/2
        ys = self.params['Ays']
        ye = self.params['Aye']
        tilt = 0 #[deg]

        # 経路が頂点(peak_x, peak_y)を通過するように始点xsを計算
        # 直線の式: (y - ys) / (x - xs) = (ye - ys) / (xe - xs)
        # これに (peak_x, peak_y) を代入して xs について解く
        if abs(xe - peak_x) < 1e-6: # ゼロ除算を避ける
            # 頂点が終点とほぼ同じx座標にある場合、垂直な経路になる
            xs = xe
        else:
            # xs = peak_x - (peak_y - ys) * (xe - peak_x) / (ye - peak_y)
            # ye - peak_y が0になる可能性を避けるため、式を変形
            xs = peak_x - (xe - peak_x) * (peak_y - ys) / (ye - peak_y) if abs(ye - peak_y) > 1e-6 else peak_x

        # 頂点通過を優先した計算値が行動範囲外へ出る場合は、最も近い
        # 許容境界へ制限する。境界に達した場合、PATHは頂点を厳密には
        # 通過しないが、行動範囲を優先する。
        unclipped_xs = float(xs)
        xs = float(np.clip(unclipped_xs, x_low, x_high))
        self.last_summit_path_unclipped_xs = unclipped_xs
        self.last_summit_path_was_clipped = not math.isclose(xs, unclipped_xs)

        # --- Z座標を環境側で自動設定 ---
        z=peak_height_cur - 1.0
        if z<=0.0:
            z=0.0

        return [[xs, xe, ys, ye, z, tilt]]
    
    def hight_correct(self, path=[], state=None) :
        """z座標を強制的に補正"""
        corrected = False
        peak_idx_cur = np.unravel_index(np.argmax(state), state.shape)
        peak_height_cur = state[peak_idx_cur]
        if path[4] < (peak_height_cur-1.2):
            path[4] = peak_height_cur-1.2
            corrected = True
        return path, corrected
    
    
    def is_truncated(self) -> 'bool':
        """ステップ経過による終了を判定"""
        if self.bullstep >= self.params['Max_step']:
            return True
        else:
            return False
    
    def is_terminated(self) -> 'bool':
        """施工結果による終了を判定"""
        #未実装です
        return False
    
    def is_truncated_cut(self) -> 'bool':
        """【掘削タスク用】ステップ経過による打ち切りを判定"""
        if self.bullstep >= self.params['Max_step']:
            return True
        else:
            return False
    
    def is_terminated_cut(self, total_volume=0.0) -> 'bool':
        
        # """【掘削タスク用】施工結果によるタスク完了を判定"""
        if self.params.get('cut_fixed_horizon', False):
            return False
        
        # 初期土砂量の70%を除去したらタスク完了とする
        if self.pile_volume is None:
            raise RuntimeError("pile_volume is not initialized; reset the environment before evaluating termination")
        target_volume_from_pile = self.pile_volume * 0.70

        if total_volume >= target_volume_from_pile and self.pile_volume > 0:
            return True
        # elif cut_volume>1.0:
        #     return True
        else:
            return False
    
    def reward_func(self, state=None) -> 'reward':
        """報酬を決定する。充填率も同時に計算"""
        if state is None:
            state = deepcopy(self.state)
        fillrate = self.calc_fillrate(state)
        if self.bullstep == self.params['Max_step']:
            reward = fillrate  ## 充填率を報酬とする
            #reward = self._calc_divided_volume_reward(state)  ## 平行押しの際に用いる報酬関数
        else:
            reward = 0.0
    
    def reward_func_cut(self, step=None, state=None, state_before=None, cut_volume=0.0, total_volume=0.0, path=None, change_hight = False, pushing_distance=0.0) -> 'reward':
        if state is None:
            state = deepcopy(self.state)
        if state_before is None:
            state_before = self.state 

        reward= 0.0
        
        # collision = self.previous_collision

        # # 固定回数モードの累積報酬は総掘削量と一致させる。
        # if self.params.get('cut_fixed_horizon', False):
        #     if collision:
        #         reward -= 0.03
        #     elif cut_volume < 1e-4:
        #         reward -= 0.01
        #     return reward + cut_volume

        # # --- 従来の報酬設計 ---
        # # 基準となる高さを「掘削前」の地形から取得する
        # peak_height_before = np.max(state_before)

        # # 掘削開始Z座標が、掘削前の最高点から一定範囲内であればプラス報酬
        # # それより低い場合はペナルティ
        # reward_threshold = peak_height_before - 0.75

        # if path[4] >= reward_threshold:
        #     # 良い掘削：掘削量(cut_volume)がそのまま報酬になる
        #     reward+= cut_volume
        # else:
        #     # 悪い掘削：低すぎる場所を掘ったことに対するペナルティ
        #     # ペナルティの大きさは、閾値からの差分（負の値）とする
        #     reward+= 0.5*path[4]*cut_volume
        
        reward+= cut_volume*0.1
        # タスク完了ボーナス
        if self.is_terminated_cut(total_volume):
            reward += 1.0
            # 少ないステップで完了したほど大きなボーナスを与える
            reward += 0.05* (self.params['Max_step'] - step)
        
        return reward
        

    def calc_fillrate(self, state) -> 'fillrate':
        """目標範囲内の土砂の割合を計算"""
        if self.params['use_thresholding_fillrate']:
            ## [新]stateを2値化して充填率を計算
            return self._calc_fillrate_thresholding(state)
        else:
            ## 従来の充填率計算
            return self._calc_fillrate_classic(state)

    def _calc_fillrate_classic(self, state):
        """[古い]従来の充填率計算"""
        Pvol = self.params['Pvol']
        Tw = self.params['Tw']
        Th = self.params['Th']
        Ft = self.params['Ft']
        Md = self.params['Md']

        ## 目標範囲のインデックスを計算
        area_i_min, area_j_min = self.xy2ij(-Tw, 0, return_int=True)
        area_i_max, area_j_max = self.xy2ij(0, Th, return_int=True)

        volume_in_target = 0
        for j in range(area_j_min, area_j_max):
            for i in range(area_i_min, area_i_max):
                volume_in_target += min(state[j][i], Ft) * Md**2

        return (volume_in_target / Pvol).item()


    def _calc_fillrate_thresholding(self, state):
        """
        step関数を通したstateでの充填率計算。
        ノイズの影響を受けにくい。
        """
        state = deepcopy(state)
        
        Pvol = self.params['Pvol']
        Tw = self.params['Tw']
        Th = self.params['Th']
        Ft = self.params['Ft']
        Md = self.params['Md']

        ## 目標範囲のインデックスを計算
        area_i_min, area_j_min = self.xy2ij(-Tw, 0, return_int=True)
        area_i_max, area_j_max = self.xy2ij(0, Th, return_int=True)

        ## 撒き出し厚の1/2を閾値として2値化
        state = state - (Ft/2)
        state = np.heaviside(state, 1)  ## 0 or 1
        state = state*Ft  ## 0 or Ft

        volume_in_target = 0
        for j in range(area_j_min, area_j_max):
            for i in range(area_i_min, area_i_max):
                volume_in_target += min(state[j][i], Ft) * Md**2

        return (volume_in_target / Pvol).item()

    def _calc_variance_reward(self, state):
        """[古い]土砂の分布の分散を計算"""
        Tw = self.params['Tw']
        Th = self.params['Th']
        Ays = self.params['Ays']

        ## 計算範囲のインデックスを計算
        area_i_min, area_j_min = self.xy2ij(-Tw, Ays, return_int=True)
        area_i_max, area_j_max = self.xy2ij(0, Th, return_int=True)

        strip = []
        for i in range(area_i_min, area_i_max):
            strip.append(np.sum(state[area_j_min:area_j_max, i]))
        
        vol_mean = np.mean(strip)
        vol_sum = np.sum(strip)
        for k in range(len(strip)):
            strip[k] = abs(strip[k] - vol_mean)
            
        return (-1*np.sum(strip)/vol_sum).item()
    
    def _calc_divided_volume_reward(self, state):
        """
        平行押し前の報酬を決定する。_calc_variance_rewardの後継。
        目標範囲をx軸方向にn分割し, 
        それぞれの土砂量と(土砂山体積/n)との差分を計算しペナルティにする。
        """

        state = deepcopy(state)

        Tw = self.params['Tw']
        Th = self.params['Th']
        Ays = self.params['Ays']
        Md = self.params['Md']

        ## 計算範囲のインデックスを計算
        area_i_min, area_j_min = self.xy2ij(-Tw, Ays, return_int=True)
        area_i_max, _ = self.xy2ij(0, Th, return_int=True)

        ##分割数
        n_sprit = 6

        ##左右端の短冊は目標土砂量を少なくする
        edge_vol_ratio = 0.95

        ## 土砂マウンド分を減算
        state -= self.initial_state
        xw = (area_i_max - area_i_min) / n_sprit
        penalties = []

        for n in range(n_sprit):
            i_min = int(area_i_min + n*xw)
            i_max = int(area_i_min + (n+1)*xw)
            ## 分割エリア内にあるべき土砂量
            target_vol = self.pile_volume*(i_max-i_min)/(area_i_max-area_i_min)
            if n==0 or n==n_sprit-1:
                target_vol = target_vol * edge_vol_ratio
            else:
                target_vol = target_vol * (1+((1-edge_vol_ratio)/(n_sprit-2)))
            penalty = -abs(np.sum(state[area_j_min: , i_min:i_max]) * Md**2 - target_vol)
            penalties.append(penalty)
            
        return (np.sum(penalties)).item()

    def _generate_difference_observation(self, state):
        """目標に対して土砂の過不足をobservationとする"""

        state = deepcopy(state)

        Tw = self.params['Tw']
        Th = self.params['Th']
        Ft = self.params['Ft']

        ## 目標範囲のインデックスを計算
        area_i_min, area_j_min = self.xy2ij(-Tw, 0, return_int=True)
        area_i_max, area_j_max = self.xy2ij(0, Th, return_int=True)

        ## 目標範囲分の土砂を減算
        state[area_j_min:area_j_max, area_i_min:area_i_max] -= Ft  
        
        ## マウンド分の土砂を減算
        diff = state - self.initial_state

        return diff
