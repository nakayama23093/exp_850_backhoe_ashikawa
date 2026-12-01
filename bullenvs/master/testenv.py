import gymnasium as gym


class TestEnv(gym.Env):
    def __init__(self):
        self.name = "TestEnv"
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Discrete(2)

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
        params['POy'] = -4.4  ## 土砂山配置y原点[m]

        params['training_pile_positions'] = [[0, 0]]  ## 学習時の土砂山配置オプション
        """
        params['training_pile_positions'] = [
            [-1, -1], [1, -1], 
            [0, 0], 
            [-1, 1], [1, 1]
            ]  ## 学習時の土砂山配置オプション
        """
        params['validation_pile_positions'] = [[0, 0]]  ## 学習時の土砂山配置オプション
        """
        params['validation_pile_positions'] = [
            [-1, -1], [0, -1], [1, -1], 
            [-1, 0], [0, 0], [1, 0], 
            [-1, 1], [0, 1], [1, 1]
            ]  ## 検証時の土砂山配置オプション[dx, dy]
        """

        """目標範囲パラメータ"""
        params['Tw'] = 12  ## 目標範囲幅[m]
        params['Th'] = 5.2  ## 目標範囲奥行[m]
        params['adaptive_Th'] = True  ## 土砂山体積に応じてThを書き換える


        """アクションパラメータ"""
        params['Ays'] = -10 #-12  ## 始点y座標[m]
        params['Aye'] = 8 #10   ## 終点y座標[m]
        params['Axmin'] = -12  ## 始点x座標最小値
        params['Axmax'] = 0   ## 始点x座標最大値

        params['symmetrical_action_space'] = True  ## アクション空間を原点対称にする

        params['Max_step'] = 8  ## 1エピソードの最大ステップ数
        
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
        
        params['R_range'] = [None, None, None, None]
        ## レンダリング範囲をxy座標(m)で指定。
        ## 空配列[] で全範囲。
        ## [x_min, x_max, y_min, y_max] で範囲指定。
        ## [None, None, None, None] で自動調整。


        ## パラメータの設定
        self.params = params


    def printname(self):
        print(f"name: {self.name}")
    
    def reset(self):
        return [0, 0], {}

    def step(self, action):
        return [0, 0], 0, False, False, {}
    
    def set_params(self, key, value):
        self.params[key] = value
    
    def set_render_mode(self, mode='off'):
        pass