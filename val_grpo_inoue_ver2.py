# from bullenv_config import Config
import gymnasium as gym
import pickle
import numpy as np
from stable_baselines3 import PPO
import math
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

#from tamura.bullenv.bullenv_config import Config
from bullenvs.hoeenv_exp_taniguchi.bullenv_config import Config
####################################################
"""
GRPO単独学習用のActor-onlyポリシー。
train_path_PPO.py / stable_baselines3への依存を持たない、素のPyTorch実装。
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


class TerrainActionExtractor(nn.Module):
    """Dict観測（terrain, prev_action）を1次元特徴ベクトルに変換する特徴抽出器。"""

    def __init__(self, observation_space):
        super().__init__()
        terrain_shape = observation_space.spaces["terrain"].shape
        prev_action_shape = observation_space.spaces["prev_action"].shape

        n_terrain = int(np.prod(terrain_shape))
        n_prev_action = int(np.prod(prev_action_shape))

        self.terrain_net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_terrain, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.prev_action_net = nn.Sequential(
            nn.Linear(n_prev_action, 64),
            nn.ReLU(),
        )
        self.features_dim = 256 + 64

    def forward(self, obs_dict):
        terrain_feat = self.terrain_net(obs_dict["terrain"])
        prev_action_feat = self.prev_action_net(obs_dict["prev_action"])
        return torch.cat([terrain_feat, prev_action_feat], dim=1)


class GRPOPolicyContinuous(nn.Module):
    """GRPO用のActor-only連続値方針。Criticは持たない。

    log_std は [log_std_min, log_std_max] にクランプする。
    学習が進んでグループ内の分散が完全に消えて advantage が機能しなくなる
    （収束済み方針にGRPOを当てたときに起きた問題）のを防ぐための下限。
    """

    def __init__(self, observation_space, action_space, log_std_init=1.0, log_std_min=-1.5, log_std_max=2.0):
        super().__init__()
        self.features_extractor = TerrainActionExtractor(observation_space)
        features_dim = self.features_extractor.features_dim

        self.mlp = nn.Sequential(
            nn.Linear(features_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        action_dim = action_space.shape[0]
        self.action_mu = nn.Linear(128, action_dim)
        self.action_log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def distribution(self, obs_dict):
        features = self.features_extractor(obs_dict)
        latent = self.mlp(features)
        mu = self.action_mu(latent)
        log_std = torch.clamp(self.action_log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std).expand_as(mu)
        return Normal(mu, std)

    def forward(self, obs_dict):
        return self.distribution(obs_dict)

    def predict(self, obs, deterministic=False, device="cpu"):
        """単一のDict観測（バッチ次元なし）から行動を1つ返す。評価スクリプト用。"""
        obs_tensor = {
            k: torch.as_tensor(np.expand_dims(np.asarray(v), 0), dtype=torch.float32, device=device)
            for k, v in obs.items()
        }
        with torch.no_grad():
            dist = self.distribution(obs_tensor)
            action = dist.mean if deterministic else dist.sample()
        return action.cpu().numpy()[0]


MODEL_PATH = "inoue/best_model4.pth"  # grpo_scratch_best_model_9.6310_9.5047.pth (2026_0907_1302_s1) のコピー
MAX_STEPS = 20
device = torch.device("cpu")

# 掘削動作の設定(実行結果のまとめにも記録される)
MODE = "inoue_arc"     # "inoue_arc": 測定地形に合わせた水平切削+円弧。"inoue"で従来の軌道に戻る(その場合 PITCH_S は 0 に戻す)
SCOOP_START_LEN = 2.4  # 救い上げを始める位置(mode="inoue"では使われず、2/3地点から巻き込みを始める。mode="inoue_arc"でも使われず、plan_arc_pathの計算値を使う)
PITCH_S = -35.5        # 掘削中のバケットの角度。-35.5: 開口面が垂直、0: 底板が水平
PITCH_E = 55           # 巻き込み後の角度。55: 開口面がほぼ水平(真上向き)
ARC_RADIUS = 2.0       # mode="inoue_arc"の円弧の半径 [シムm]
ARC_CUT_VOLUME = 0.8   # 切削量がこの値 [シムm^3] に達する地点から円弧に入る
ARC_BACK_OFF = 0.3     # 砂山に当たる地点のどれだけ手前から掘り始めるか [シムm]

PILE_POSITION = (0, 0)  # 砂山の位置。軌道を比較するため固定する。Noneで従来通り学習時の5か所からランダムに選ぶ
TEST_LIFT = 5.0         # 軌道全体をこの高さ [シムm] だけ持ち上げ、1ステップだけ空中で動かす(5.0で約136mm)。砂を掘るときは0にする


def load_grpo_model(model_path, simulator_env, device):
    """simulator_env の observation_space/action_space に合わせて GRPOPolicyContinuous を構築し、
    学習済みの state_dict を読み込む。log_std の範囲は学習時の variant.txt (2026_0907_1302_s1) と同じ値。
    """
    net = GRPOPolicyContinuous(
        simulator_env.observation_space,
        simulator_env.action_space,
        log_std_init=1.0,
        log_std_min=-1.5,
        log_std_max=2.0,
    ).to(device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()
    return net


def plan_arc_path(path, state, params):
    """測定地形(state)を経路に沿って調べ、mode="inoue_arc" の掘削開始点と円弧の開始距離を決める。
    シムが「バケット容量に達するまで水平に掘る」のと同じ考え方で、経路上の切削量を積算し、
    ARC_CUT_VOLUME に達する地点から円弧に入る(達しなければ砂山を抜ける地点から)。
    戻り値は (始点を砂山の手前へ移したpath, 新しい始点から円弧開始までの距離)。
    経路が地形に当たらなければ None を返す。"""
    Md, B_width = params['Md'], params['B_width']
    MOx, MOy = params['MOx'], params['MOy']
    xs, xe, ys, ye, z = path[0], path[1], path[2], path[3], path[4]

    length = math.hypot(xe - xs, ye - ys)
    ux, uy = (xe - xs) / length, (ye - ys) / length  # 経路方向の単位ベクトル
    n_width = int(round(B_width / Md))               # バケット幅のセル数

    cut_volume = 0.0
    first_touch, last_touch, reached = None, None, None
    for k in range(int(length / Md) + 1):
        dist = k * Md
        # 経路に直交する方向へバケット幅ぶん地形を見て、刃先より上にある土の平均高さを求める
        excess = 0.0
        for w in range(n_width):
            offset = (w - (n_width - 1) / 2) * Md
            i = int(round((xs + ux * dist - uy * offset + MOx) / Md))
            j = int(round((ys + uy * dist + ux * offset + MOy) / Md))
            excess += max(float(state[j, i]) - z, 0.0) / n_width
        cut_volume += excess * Md * B_width

        if excess > 0.05:  # 約1.4mm。地面付近のセンサーノイズを接触と判定しないため
            if first_touch is None:
                first_touch = dist
            last_touch = dist
        if reached is None and cut_volume >= ARC_CUT_VOLUME:
            reached = dist

    if first_touch is None:
        return None

    start = max(first_touch - ARC_BACK_OFF, 0.0)
    arc_at = reached if reached is not None else last_touch
    arc_at = min(arc_at, length - ARC_RADIUS)  # 円弧の終点が経路の終点を越えないようにする
    scoop_start_len = max(arc_at - start, Md)

    new_path = list(path)
    new_path[0], new_path[2] = xs + ux * start, ys + uy * start
    return new_path, scoop_start_len


def summarize_run(paths, volumes, volumes_pos, terrains, save_path=None, run_info="", moved_noise=0.3):
    """実行結果(各ステップの掘削開始位置・土砂量・掘削量)を見やすい表にまとめて表示し、save_pathにも保存する。
    volumes[0]が掘削前(step 0実行前)、volumes[i+1]がstep i実行後の土砂量。
    土砂量 = 地形(40x40)の高さの合計 x 0.2 x 0.2、volumes_pos は正の高さだけの合計。"""
    n = min(len(paths), len(volumes) - 1, len(terrains) - 1)
    if n <= 0:
        print("まとめ: 実行されたステップがありません")
        return
    removed_list = [volumes[i] - volumes[i + 1] for i in range(n)]
    moved_list = [float(np.abs(terrains[i + 1] - terrains[i]).sum()) * 0.2 * 0.2 for i in range(n)]

    L = ["=" * 80, f"実行結果のまとめ ({n}ステップ)", "=" * 80]
    if run_info:
        L.append(run_info)
    L.append(f"{'step':>5}{'x_start':>9}{'y_start':>9}{'z':>7}{'volume':>10}{'removed':>10}{'moved':>9}{'vol(+)':>9}  note")
    L.append(f"{'init':>5}{'':>9}{'':>9}{'':>7}{volumes[0]:10.3f}{'':>10}{'':>9}{volumes_pos[0]:9.3f}")
    for i in range(n):
        p = paths[i]
        note = "ほぼ変化なし(空振りの可能性)" if moved_list[i] < moved_noise else ""
        L.append(f"{i:>5}{p[0]:9.2f}{p[2]:9.2f}{p[4]:7.2f}{volumes[i + 1]:10.3f}"
                 f"{removed_list[i]:10.3f}{moved_list[i]:9.3f}{volumes_pos[i + 1]:9.3f}  {note}")

    total = volumes[0] - volumes[n]
    best = int(np.argmax(removed_list))
    n_idle = sum(1 for m in moved_list if m < moved_noise)
    L += [
        "-" * 80,
        f"初期土砂量(step 0実行前): {volumes[0]:.3f}  (正の部分のみ: {volumes_pos[0]:.3f})",
        f"終了後の土砂量(step {n - 1}実行後): {volumes[n]:.3f}  (正の部分のみ: {volumes_pos[n]:.3f})",
        f"総掘削量(土砂量の減少): {total:.3f}",
        f"1ステップあたりの平均掘削量: {total / n:.3f}",
        f"最も掘れたステップ: step {best} ({removed_list[best]:.3f})",
        f"ほぼ変化なしのステップ数: {n_idle}/{n}",
        "-" * 80,
        "volume: 土砂量(地形の高さの合計 x 0.2 x 0.2)。地面が負(約-0.1)に出るため絶対値は実際より低め。",
        "removed: 前ステップからの土砂量の減少(=掘削量)。差なので地面の負のずれの影響は受けにくい。",
        "moved: 窓内で動いた砂の量(高さ変化の絶対値の合計 x 0.04, センサーノイズ約0.2を含む)。",
        "vol(+): 正の高さだけを足した土砂量(参考値)。",
    ]
    text = "\n".join(L)
    print("\n" + text, flush=True)
    if save_path:
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"(このまとめを {save_path} に保存しました)", flush=True)


if __name__ == '__main__':

    ##実験装置を動かすための処理########################
    sensor_class = Astra2Functions()  # カメラ起動
    robot_actions = RobotActions(sensor_class)  # xArmに接続

    # シミュレータの生成
    simulator_env = Config(task='cut')

    # Azmin/Azmax は高さの値であり配置位置と無関係なので学習時(backhoe側デフォルト)に合わせる。
    simulator_env.params['Azmin'] = 0.0
    simulator_env.params['Azmax'] = 3.0

    # obs_crop_i/j は「実機で実際に砂山が置かれる場所(POx=-4, POy=-1)」を中心にする必要がある。
    # 学習時のPOx,POy(-6,-4)に合わせたクロップにすると、実機の砂山が窓の端に寄ってしまい
    # 学習時に見た配置と大きくズレる。taniguchi版のAxmin/Axmax/Ays/Aye(-8,0 / 3,-5)は
    # すでにPOx,POyを中心に設計されているので、それに一致するクロップ窓を使う
    # (val_grpo.py と同じ値。谷口版の既定値[132,172]/[149,189]は中心が0.6m/0.2mずれているため使わない)。
    simulator_env.params['obs_crop_i'] = [135, 175]
    simulator_env.params['obs_crop_j'] = [150, 190]

    env = gym.make('experiment', kwargs={'simulator_env': simulator_env, 'robot_actions': robot_actions})
    base_env = simulator_env.unwrapped

    robot_actions.safe_reset()
    net = load_grpo_model(MODEL_PATH, simulator_env, device)

    obs, info = env.reset(options=None if PILE_POSITION is None else {'pile_position': PILE_POSITION})

    # 地形測り直し250*250の高さデータ
    expanded_state = env.unwrapped.update_state()

    # その配列から40*40を切り出し、prev_actionと合わせる
    obs = simulator_env.state2obstamura(state=expanded_state)

    actions, paths, terrains = [], [], [obs["terrain"].copy()]  # index 0 = reset直後(掘削前)の地形
    exec_paths, scoop_start_lens = [], []  # 実際に実行した経路と円弧の開始距離

    # step 0実行前(掘削前)の土砂量を記録する。以降は各ステップ実行後の土砂量を volumes に追加していく。
    # 土砂量 = 地形(40x40)の高さの合計 x 0.2 x 0.2、volumes_pos は正の高さだけの合計(地面が負に出る分を除いた参考値)。
    volumes = [float(np.sum(obs["terrain"]) * 0.2 * 0.2)]
    volumes_pos = [float(np.sum(np.clip(obs["terrain"], 0, None)) * 0.2 * 0.2)]
    print(f"■ 初期土砂量(step 0実行前): {volumes[0]:.3f}  "
          f"(正の部分のみ: {volumes_pos[0]:.3f}, 地形max={obs['terrain'].max():.3f})")

    # 終了時(Ctrl+Cなどの途中終了でも)に、各ステップの結果を見やすい表にまとめて表示・保存する
    import atexit
    run_info = (f"実行開始: {time.strftime('%Y-%m-%d %H:%M:%S')}  model={MODEL_PATH}  mode={MODE}  "
                f"pitch_s={PITCH_S}  pitch_e={PITCH_E}  scoop_start_len={SCOOP_START_LEN}  "
                f"arc_radius={ARC_RADIUS}  arc_cut_volume={ARC_CUT_VOLUME}  arc_back_off={ARC_BACK_OFF}  "
                f"pile_position={PILE_POSITION}  test_lift={TEST_LIFT}")
    summary_path = f"eval_summary_inoue_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    atexit.register(summarize_run, paths, volumes, volumes_pos, terrains, summary_path, run_info)
    print(f"■ {run_info}")

    for step in range(1 if TEST_LIFT > 0 else MAX_STEPS):
        raw_action = net.predict(obs, deterministic=True, device=device)  # クリップ前の生の出力(飽和の程度を見るため)
        action = np.clip(raw_action, -1.0, 1.0)  # BackhoePolicyNet版のpredict()に合わせてクリップ
        path = base_env.action2path_cut_xyz(action)[0]  # 実際の座標に変換

        t = obs["terrain"]
        print(f"step {step}: raw_action={np.round(raw_action, 3)} action={np.round(action, 3)} "
              f"path={[round(v, 2) for v in path]}")
        print(f"  terrain stats: min={t.min():.3f} max={t.max():.3f} mean={t.mean():.3f} "
              f"nan_count={int(np.isnan(t).sum())} prev_action={np.round(obs['prev_action'], 3)}")

        # mode="inoue_arc"では測定地形から掘削開始点と円弧の開始距離を決める
        mode, exec_path, scoop_start_len = MODE, list(path), SCOOP_START_LEN
        if MODE == "inoue_arc":
            plan = plan_arc_path(path, expanded_state, base_env.params)
            if plan is None:
                mode = "inoue"
                print("  経路が地形に当たらないため mode=inoue で実行します")
            else:
                exec_path, scoop_start_len = plan
                print(f"  掘削開始(x={exec_path[0]:.2f}, y={exec_path[2]:.2f})  "
                      f"そこから{scoop_start_len:.2f}進んで半径{ARC_RADIUS}の円弧へ")
        exec_path[4] += TEST_LIFT  # 空中での動作確認用に軌道全体を持ち上げる

        # 実機で掘削
        robot_actions.auto_scoop_excavation_back(path=exec_path, scoop_start_len=scoop_start_len,
                                                 pitch_s=PITCH_S, pitch_e=PITCH_E, mode=mode, arc_radius=ARC_RADIUS)
        """
        scoop_start_len：救い上げを始める位置
        pitch_s：掘削中のバケットの角度
        pitch_e：巻き込み後の角度
        """
        robot_actions.safe_reset_shovel()  # 待機位置への復帰

        time.sleep(2)

        # 観測を更新
        expanded_state = env.unwrapped.update_state()
        base_env.prev_action = np.array(action, dtype=np.float32)  # 今回の行動を記録
        obs = simulator_env.state2obstamura(state=expanded_state)

        actions.append(action)
        paths.append(path)
        exec_paths.append(exec_path)
        scoop_start_lens.append(scoop_start_len)
        terrains.append(obs["terrain"].copy())  # 各ステップ後の地形を全て残す(地形が本当に更新されているか後で確認するため)
        volumes.append(float(np.sum(obs["terrain"]) * 0.2 * 0.2))
        volumes_pos.append(float(np.sum(np.clip(obs["terrain"], 0, None)) * 0.2 * 0.2))
        np.savez("eval_log_inoue.npz", actions=np.asarray(actions), paths=np.asarray(paths),
                 exec_paths=np.asarray(exec_paths), scoop_start_lens=np.asarray(scoop_start_lens),
                 terrains=np.asarray(terrains), volumes=np.asarray(volumes), volumes_pos=np.asarray(volumes_pos))

        volume = volumes[-1]
        print(f"sum:{volume}")
        # 直前ステップとの地形差分(掘削で本当に地形が変わったかの簡易チェック)
        if len(terrains) >= 2:
            diff = np.abs(terrains[-1] - terrains[-2]).sum()
            print(f"terrain diff from previous step: {diff:.4f}  (ほぼ0なら地形が更新されていない可能性)")
        # 人が見やすい1行まとめ(SDKの警告に埋もれないよう■を付けている)
        print(f"■ step {step}: 開始(x={path[0]:.2f}, y={path[2]:.2f}, z={path[4]:.2f})  "
              f"土砂量 {volumes[-2]:.3f} → {volumes[-1]:.3f}  (掘削量 {volumes[-2] - volumes[-1]:.3f})")
