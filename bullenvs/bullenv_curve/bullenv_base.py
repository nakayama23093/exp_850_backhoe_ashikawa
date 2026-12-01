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
from copy import deepcopy

from .bullenv_utils import Utils

## C++自作ライブラリ
from .cpplib import slopup
from .cpplib import cip
from .cpplib import step_forward
from .cpplib import cip_fix

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from mpl_toolkits.mplot3d import axes3d


class BullEnvBase(gym.Env):
    metadata = {'render_modes': ['off', 'realtime', 'onstep', 'bufferonly'], 'render_fps': 1}
    def __init__(self, **kwargs):
        super().__init__()

        ## bullの位置を設定
        self.bull_state = [-6,-12]

        ## bullの角度を設定
        self.bull_angle = 0

        """utilsの設定"""
        self.utils = Utils(params=self.params)
        ## utils contains xy2ij(), rotate_ij(), render(), save_animation(), show_state_in_step(), show_state()
        self.xy2ij = self.utils.xy2ij
        self.rotate_ij = self.utils.rotate_ij

        """初期処理"""
        if self.params['use_experimental_pile_generator']:
            ## 土砂山生成のための準備
            self.standard_regression_dist, self.standard_regression_volume = self._initialize_experimental_pile_generator()
        
        self.bullstep = 0  ## ステップ関数が実行されたカウント。
        self.push_num = 0  ## push関数が実行されたカウント。
        self.states_history = []  ## 状態の履歴。infoとして渡す。
        self.reset_options = {}  ## リセット時のオプション。infoとして渡す。

        """gymnasiumのための処理"""
        ## obs空間を設定
        self.state = self._sweep()
        self._make_ini_sand()
        self.state, _ = self._slopup(self.state, 0)
        self.initial_state = deepcopy(self.state)
        self.reset_options = {'pile_position':(0,0)}
        obs = self.state2obs()

        # 観測空間を定義 (範囲を適切に設定する)
        self.observation_space = gym.spaces.Box(
            low=np.array([-1, -1, 0], dtype=np.float32),  # 土砂山のx, y位置の最小値とステップ数の最小値
            high=np.array([1, 1, 51], dtype=np.float32),  # 土砂山のx, y位置の最大値とステップ数の最大値
            shape=(3,),
            dtype=np.float32
        )
        ## action空間を設定
        self.action_space = self.return_action_space()
        
        ## rewardの範囲を設定
        self.reward_range = [-np.inf, np.inf]


        

        ## infoとして渡す履歴。
        self.actions_history = []
        self.paths_history = []
        self.paths_ij_history = []
        
        self.previous_actions = None  ## ひとつ前のエピソードのアクションの履歴。wandb記録用。
        self.pile_volume = None

        ## レンダリングの設定
        if 'render_mode' in kwargs:
            self.utils.render_mode = kwargs['render_mode']
        else:
            self.utils.render_mode = 'off'


    def reset(self, seed:int=None, options:dict=None):
        """
        環境をリセットし，基礎マウンドと土砂山を配置する。
        options['pile_position']=(dx, dy)が存在すればその位置に土砂山を配置する。
        """
        if seed is not None:
            self.set_seed(seed)
        
        ## 環境をリセット
        self.bull_state = [-6,-10]
        self.bull_angle = 0
        self.state = self._sweep()
        self._make_ini_sand()
        if type(options) is not dict:
            options = {}
        options = self.determine_reset_options(options)
        
        self.pile_volume = self._mount_place(dx=options['pile_position'][0], dy=options['pile_position'][1], volume=options['pile_volume'])
        self.state, _ = self._slopup(self.state, 0)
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
    

    def step(self, action):
        """
        環境を1ステップ進める。
        action : np.ndarray
        """

        do_predefined_actions = self.params['do_predefined_actions']

        ## pathの生成
        paths = self.action2path(action)
        ## -> list of path : [[xs, xe, ys, ye, z, tilt], ...]
        self.paths_history.append(deepcopy(paths))
        self.paths_ij_history.append(deepcopy([[self.xy2ij(path[0], path[2]), self.xy2ij(path[1], path[3])] for path in paths]))
        
        ##　押しだし
        for path in paths:
            #print(path)
            self._push(path)
            #self.bull_state = [path[1],path[3]-0.8]#back for 0.8m in simulator
            self.bull_state = [path[1],path[3]]
            self.bull_angle = path[6]

        ## 環境情報の更新
        self.bullstep += 1

        observation = self.state2obs()
        reward, fillrate = self.reward_func(deepcopy(self.state))

        self.states_history.append(deepcopy(self.state))
        self.actions_history.append(deepcopy(action))

        ##　終了判定
        terminated = self.is_terminated()
        truncated = self.is_truncated()

        info = {'fillrate': fillrate, 'states':self.states_history, 'actions':self.actions_history,
                 'paths':self.paths_history, 'paths_ij':self.paths_ij_history, 'reset_options':self.reset_options}
        
        # if self.bullstep% 6 ==  0:
        #     self.bull_state = [-6,-12]
        #     self.bull_angle = 0

        
        if truncated or terminated:
            self.previous_actions_history = deepcopy(self.actions_history)
            if do_predefined_actions:
                observation, info = self.predefined_step()
        
        # if terminated:
        #     reward = 0.5

        return (observation, reward, terminated, truncated, info)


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


    def save_animation(self, path='./operation.gif', video_length=-1):
        """
        アニメーションを保存する
        path : 保存先のパス
        video_length : アニメーションの長さ[s]。-1でコンフィグの値を使用。Noneで指定なし。
        """
        self.utils.save_animation(path, video_length)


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
        xs = path[0] + (path[1]-path[0])*B_dist/r
        xe = path[1] + (path[1]-path[0])*B_dist/r
        ys = path[2] + (path[3]-path[2])*B_dist/r
        ye = path[3] + (path[3]-path[2])*B_dist/r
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
                S_dist)
            
            ## cut_volume : すべり面より上側の土砂量
            ## すべりが生じた場合のみslopupを行う。
            if cut_volume > 0:
                """
                mask配列の作成。
                ブレードの存在領域はFalseとし，土砂の変動を行わない。
                """
                mask = np.ones(_state.shape, dtype=bool)
                mask[int(j_min)+1:int(j)+1, int(i_min):int(i_max)] = False
                _state, updated = self._slopup(_state, n_loop=Ns, mask=mask, updated=updated)
            
            ## アニメーション描画
            blade_position = {'i_min':int(i_min), 'i_max':int(i_max), 'j_min':int(j_min), 'j':int(j)}
            information = {
                'paths_ij_history':self.paths_ij_history, 
                'current_path':[(int(ilen[0].item()), int(jlen[0].item())), (i, j)], 
                }
            if (self.utils.render_mode=='realtime' or self.utils.render_mode=='bufferonly') and k%R_thinning==0:
                self.utils.show_state_in_step(_state, cip_direction, blade_position, information)
        
        ## 一押し終わり。一押し後の崩落計算。
        _state, updated = self._slopup(_state, n_loop=Nw, updated=updated)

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
        

    def _mount_place(self, dx, dy, volume):
        """
        土砂山を指定された場所に配置する。
        """

        Md = self.params['Md']
        POx = self.params['POx']
        POy = self.params['POy']
        use_experimental_pile_generator = self.params['use_experimental_pile_generator']
        
        Ft = self.params['Ft']
        Tw = self.params['Tw']
        adaptive_Th = self.params['adaptive_Th']

        oi, oj = self.xy2ij(POx, POy, return_int=False)  ## 土砂配置原点
        di, dj = dx/Md, dy/Md  ## 土砂山の中心からの偏差
        ci_float, cj_float = oi+di, oj+dj  ##　土砂山の中心にしたいインデックス

        pile_volume = 0

        if use_experimental_pile_generator:
            """
            多項式近似関数による土砂山の生成。
            実験装置に近い形状の土砂山を生成する。
            """
            if not (hasattr(self, 'standard_regression_dist') and hasattr(self, 'standard_regression_volume')):
                self.standard_regression_dist, self.standard_regression_volume = self._initialize_experimental_pile_generator()
            
            vr = (volume/self.standard_regression_volume) ** (1/3)
            """
            vr:体積補正係数。
            これをもとに座標変換をすることで任意の体積の土砂山を生成できる。
            """
            
            for j in range(self.state.shape[0]):
                for i in range(self.state.shape[1]):
                    r = math.sqrt((i-ci_float)**2 + (j-cj_float)**2) * Md
                    ## r:土砂山の中心からの距離
                    if r <= self.standard_regression_dist*vr:
                        pile_height = self._experimental_pile_regression(r/vr) * vr
                        self.state[j][i] += pile_height
                        pile_volume += pile_height * Md**2

        else:
            """
            従来の土砂山の生成。
            分配配置によりメッシュサイズより細かい座標を指定し配置できる。
            """
            cif, cjf = math.floor(ci_float), math.floor(cj_float) ##　切り捨て
            cic, cjc = math.ceil(ci_float), math.ceil(cj_float) ##　切り上げ

            if cif == cic:
                cif, cic = cif-1, cic+1
            if cjf == cjc:
                cjf, cjc = cjf-1, cjc+1
            
            ## 土砂の分配量を決める
            w_ff = 1/math.sqrt((ci_float - cif)**2 + (cj_float - cjf)**2)
            w_fc = 1/math.sqrt((ci_float - cif)**2 + (cj_float - cjc)**2)
            w_cf = 1/math.sqrt((ci_float - cic)**2 + (cj_float - cjf)**2)
            w_cc = 1/math.sqrt((ci_float - cic)**2 + (cj_float - cjc)**2)
            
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
        return state, updated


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


    def exp_show_state_3d(
            self, 
            state=None, 
            show=True, 
            range_xy= None,
            show_area=True, 
            cmap='plasma_r', 
            adaptive_cmap=False, 
            colorbar=None, 
            view=None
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

    
        Tw = self.params['Tw']
        Th = self.params['Th']
        Ft = self.params['Ft']

        if range_xy == None:
            i_min, j_min = self.xy2ij(self.params['R_range'][0], self.params['R_range'][2], return_int=True)
            i_max, j_max = self.xy2ij(self.params['R_range'][1], self.params['R_range'][3], return_int=True)
        else:
            i_min, j_min = self.xy2ij(-self.params['Fw']-1, -self.params['Fh']-1, return_int=True)
            i_max, j_max = self.xy2ij(1, self.params['Th']+4, return_int=True)
            


        
        aspect_i_min, aspect_i_max = i_min, i_max
        aspect_j_min, aspect_j_max = j_min, j_max

        state = state[j_min:j_max, i_min:i_max]

        fig = plt.figure(figsize=(10.8,19.2))
        plt.tight_layout()
        # fig.set_facecolor('black')

        
        ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
        # ax = fig.add_axis((0,0,1,1), projection='3d', computed_zorder=False)
        # ax.set_facecolor('black')
        ax.margins(0)  # グラフ内の余白をゼロにする
        ax.set_box_aspect([1, 1, 0.8])
        

        X = np.arange(i_min, i_max)
        Y = np.arange(j_min, j_max)
        X, Y = np.meshgrid(X, Y)

        # Plot the surface.
        if adaptive_cmap:
            vmin, vmax = np.min(state), np.max(state)
        else:
            vmin, vmax = 0, 2.2

        black_color = np.zeros((state.shape[0], state.shape[1], 3))  # RGBの(0, 0, 0)で黒色
        surf = ax.plot_surface(
            X, Y, state, cmap=cmap,
            linewidth=0.5,
            antialiased=True, 
            alpha=0.9,
            vmin=vmin,
            vmax=vmax,
            edgecolor="black",
            shade=False,
            facecolors=black_color,
            )

        ax.set_xlabel("i", labelpad=10)
        ax.set_ylabel("j", labelpad=10)
        ax.set_zlabel("z [m]", labelpad=10)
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
        ax.set_proj_type('persp', focal_length=0.35)  # FOV = 157.4 deg
        ax.set_title(self.params['focal_length'], fontsize=10)

        plt.plot(175,205,marker='.',color = 'red',markersize = 10)
        plt.plot(175,145,marker='.',color = 'pink',markersize = 10)
        plt.plot(115,145,marker='.',color = 'green',markersize = 10)
        plt.plot(115,205,marker='.',color = 'yellow',markersize = 10)
        

        
        if show_area:
            ## 目標範囲のインデックスを計算
            area_i_min, area_j_min = self.xy2ij(-Tw, 0, return_int=True)
            area_i_max, area_j_max = self.xy2ij(0, Th, return_int=True)
            
            ## 目標範囲の描画
            ax.bar3d( area_i_min, area_i_max,  0, area_i_max-area_i_min, area_j_max-area_j_min, 0, facecolor='green', edgecolor='white', linewidth=5, alpha=0)

            aspect_i_min = min(aspect_i_min, area_i_min)
            aspect_i_max = max(aspect_i_max, area_i_max)
            aspect_j_min = min(aspect_j_min, area_j_min)
            aspect_j_max = max(aspect_j_max, area_j_max)

        ax.set_aspect('equal')
        ax.set_box_aspect((self.params['Md']*(aspect_i_max-aspect_i_min), self.params['Md']*(aspect_j_max-aspect_j_min), np.max(state)))


        ax.view_init(elev=self.params['view'][0], azim=self.params['view'][1], roll=self.params['view'][2])

        if colorbar:
            fig.colorbar(surf, ax=ax, label='z [m]', shrink=0.5)
        
        fig.tight_layout()

        if show:
            plt.show()

        return fig, ax

