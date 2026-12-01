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
    def __init__(self, **kwargs):
        params={}
        
        """施工環境パラメータ"""
        params['Md'] = 0.2 ## 1メッシュの1辺の長さ[m]

        params['Mx'] = 50  ## シミュレーション領域長さX[m]
        params['My'] = 50  ## シミュレーション領域長さY[m]

        params['MOx'] = 35  ## メートル座標系原点x[m]
        params['MOy'] = 35  ## メートル座標系原点y[m]

        params['Fw'] = 20  ## 基礎マウンド幅x[m]
        params['Fh'] = 20  ## 基礎マウンド奥行y[m]

        params['Ft'] = 0.4  ## 撒き出し厚，マウンド高さ[m]

        params['Pvol'] = 25   ## 初期土砂山基準体積[m^3]
        params['POx'] = -6  ## 土砂山配置x原点[m]
        params['POy'] = -4  ## 土砂山配置y原点[m]

        params['training_pile_positions'] = [[0, 0]]  ## 学習時の土砂山配置オプション
        
        # params['training_pile_positions'] = [
        #     [-1, -1], [1, -1], 
        #     [0, 0], 
        #     [-1, 1], [1, 1]
        #     ]  ## 学習時の土砂山配置オプション
        
        params['validation_pile_positions'] = [[0, 0]]  ## 学習時の土砂山配置オプション
        
        # params['validation_pile_positions'] = [
        #     [-1, -1],  [1, -1], 
        #     [0, 0], 
        #     [-1, 1], [1, 1]
        #     ]  ## 検証時の土砂山配置オプション[dx, dy]
        

        """目標範囲パラメータ"""
        params['Tw'] = 12  ## 目標範囲幅[m]
        params['Th'] = 5.2  ## 目標範囲奥行[m]
        params['adaptive_Th'] = True  ## 土砂山体積に応じてThを書き換える


        """アクションパラメータ"""
        params['Ays'] = -10 #-12  ## 始点y座標[m]
        params['Aye'] = 8 #10   ## 終点y座標[m]
        params['Axmin'] = -12  ## 始点x座標最小値
        params['Axmax'] = 0   ## 始点x座標最大値

        params['angle_min'] = -10
        params['angle_max'] = 10

        params['Aym'] = 3.8 ## y方向に進む距離
        params['Axm'] = math.tan(math.radians(20)) # 20度分だけx方向に曲がる距離

        params['symmetrical_action_space'] = True  ## アクション空間を原点対称にする

        params['Max_step'] = 48  ## 1エピソードの最大ステップ数
        
        params['predefined_actions'] = []  ## 並行押しをしない場合は空リスト
        #params['predefined_actions'] = [[-5.0, -5.0], [5.0, 5.0], [-1.7, -1.7], [1.7, 1.7]]  ## 終了判定後に行う固定アクションのリスト
        params['do_predefined_actions'] = False  ## 終了判定後に固定アクションを自動で行う

        """ブルドーザパラメータ"""
        params['B_width'] = 4.4  ## ブレード幅[m]
        params['B_tick'] = 0.5  ## ブレード厚[m]
        params['B_height'] = 1.85  ## ブレード高さ[m]
        params['B_gap'] = 0.2  ## ブレードを浮かせる場合のブレード上げる幅[m]

        params['B_dist'] = 0  ## ブレードと車体の距離[m]

        params['Dw'] = 3.8  ## ブルドーザ幅[m]
        params['Dd'] = 8  ## ブルドーザ奥行き[m]
        params['Dh'] = 3.4  ## ブルドーザ高さ[m]
        

        """土砂挙動パラメータ"""
        params['Ar'] = 40  ## 安息角[deg]
        params['As'] = 85  ## すべり角[deg]
        
        params['Ns'] = 7  ## 押し出し時崩落繰り返し回数
        params['Nw'] = 10  ## ブルがワープしたあとの繰り返し回数

        params['Mdiff'] = 0.001  ## [m] グリッドの変動量がこれを下回ったら完全崩落とする。
        params['S_dist'] = 10 ## [m] すべりが生じる最大範囲


        """その他"""
        params['use_experimental_pile_generator'] = True  ## 実験装置の土砂山生成関数を使用(中山2023/01/24の進捗参照)
        params['pile_polynomial_coefficients'] = [
            2.0696192878472877, 
            0.0, 
            -0.9303432890760558, 
            0.5857622127939116, 
            -0.17975481515552316, 
            0.02127309177725789
            ]  ## 土砂山生成関数の係数
        
        params['use_thresholding_fillrate'] = True  ## 充填率計算を2値化したstateで行う
        params['use_difference_observation'] = False  ## 差分observationを使用する(中山2024/09/19の進捗参照)


        """レンダリングパラメータ"""
        params['R_thinning'] = 4  ## レンダリング時の間引き間隔。1ですべてのグリッドでレンダリング。
        params['R_length'] = 8  ## アニメーション長さ[sec]

        params['R_sediment_cmap'] = "Oranges"  ## 土砂のマッピング色
        params['R_show_path'] = True  ## パスの描画
        params['R_show_blade'] = True  ## ブレードの描画
        params['R_show_area'] = True  ## 目標範囲の描画
        
        """実験装置用レンダリングパラメータ"""
        params['R_range'] = [-13,1,-8,5.2+1]
        ## レンダリング範囲をxy座標(m)で指定。
        ## 空配列[] で全範囲。
        ## [x_min, x_max, y_min, y_max] で範囲指定。
        ## [None, None, None, None] で自動調整。
        params['view'] = (45, 90, 0) ## (elev, azim, roll)3D表示の視点
        params['focal_length'] = "'persp'\nfocal_length = 0.2"


        ## パラメータの設定
        self.params = params

        ## BullEnv Baseの初期化
        super().__init__(**kwargs)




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
        angle_low = np.array(self.params['angle_min'])
        angle_high = np.array(self.params['angle_max'])

        x_low = np.array(self.params['Axmin'])
        x_high = np.array(self.params['Axmax'])

        low = np.array([angle_low, x_low])
        high = np.array([angle_high, x_high])

        return spaces.Box(low=low, high=high, shape=(2,), dtype=np.float32)

    def state2obs(self, state=None) -> 'observation':
        """stateからobservationを生成"""
        # state から pile_position を取得 (例: (x, y) のタプル)
        pile_position = self.reset_options['pile_position']
        bullstep = self.bullstep   # ステップ数

        # 観測空間に合った形式に変換 (リスト形式)
        obs = [pile_position[0], pile_position[1], bullstep ]
        # print(obs)
        return np.array(obs, dtype=np.float32)  # NumPy配列に変換して返す
    

    def determine_reset_options(self, options:dict) -> 'reset options':
        """
        リセット時のオプションを決定
        すでにoptionsが与えられていればそれを用いる。
        """
        if 'pile_position' not in options.keys():
            ## "training_reset_options"からランダムに選択。
            idx = np.random.randint(0, len(self.params['training_pile_positions']))
            options['pile_position'] = self.params['training_pile_positions'][idx]
        if 'pile_volume' not in options.keys():
            options['pile_volume'] = self._determine_pile_volume()

        return options
    
    
    def _determine_pile_volume(self) -> 'pile_volume [m^3]':
        """
        リセット時の土砂量を決定
        乱数処理をする場合はここに記述
        """
        pile_volume = self.params['Pvol']
        return pile_volume

    def _blade_ground_height(self) -> 'ブレード地上高[m]':
        """ブレードの地上高を決定"""
        B_gap = self.params['B_gap']
        Ft = self.params['Ft']
        step = self.bullstep
        
        if step<=11:
            height = Ft + B_gap
        else:
            height = Ft
        return height
    
    def action2path(self, action) -> 'list of path':
        """actionからrouteを生成"""
        

        if self.bullstep% 6 ==  0:
            self.bull_state = [action[1],-10]
            self.bull_angle = 0

        angle = self.bull_angle + action[0]

        if self.bull_state[0] <= -12 or 0 <= self.bull_state[0]:
            xs, xe = self.bull_state[0], self.bull_state[0]
            ys, ye = self.bull_state[1], self.bull_state[1] + self.params['Aym']
        #領域の端を直進

        elif angle < 0 :
            xs, xe = self.bull_state[0], self.bull_state[0] - self.params['Aym']*math.tan(math.radians(np.abs(angle)))
            ys, ye = self.bull_state[1], self.bull_state[1] + self.params['Aym']
        else :
            xs, xe = self.bull_state[0], self.bull_state[0] + self.params['Aym']*math.tan(math.radians(angle))
            ys, ye = self.bull_state[1], self.bull_state[1] + self.params['Aym']

        z = self._blade_ground_height()
        """if self.params['symmetrical_action_space']:
            action = action - (self.params['Axmax']-self.params['Axmin'])/2

        xs, xe = action[0]-6, action[1]-6
        ys, ye = self.params['Ays'], self.params['Aye']"""
        tilt = 0 #[deg]
        return [[xs, xe, ys, ye, z, tilt, angle]]
    
    def is_truncated(self) -> 'bool':
        """ステップ経過による終了を判定"""
        if self.bullstep >= self.params['Max_step']:
            return True
        else:
            return False
    
    def is_terminated(self) -> 'bool':
        """施工結果による終了を判定"""
        if self.bull_state[0] <= -13.5 or 1.5 <= self.bull_state[0]:
            return True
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

        
        return reward, fillrate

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