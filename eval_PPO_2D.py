# from bullenv_config import Config
import faulthandler
faulthandler.enable()  # Segmentation fault 時に Python のトレースバックを出す

import _thread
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
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import warnings

##実験装置を動かすための処理########################
from bullenvs import *
from common import *

from common.robot_actions2 import RobotActions
from common.astra2_functions import Astra2Functions
####################################################

import ast
import os
import json
import csv
from pathlib import Path
from diagnose_ppo2d_alignment import save_snapshot, write_report

# from exp_connection_remote import Remote


DEFAULT_2D_EVALUATION_PARAMS = {
    "use_scoop_from_tip_function": True,
    "scoop_initial_pitch_angle": -35.0,
    "scoop_final_pitch_angle": 60.0,
    "scoop_wrist_travel_distance": 1.0,
    "scoop_step_forward_mode": "hybrid",
    "As": 45.0,
    "S_dist": 0.4,
    "bucket_capture_ratio": 0.5,
    "Bucket_volume": 1.0,
    "hybrid_continue_pushing_after_bucket_full": True,
    "scoop_slopup_each_substep": True,
    "push_forward_grid_offset": 1,
    "Ns": 10,
    "Nw": 1000,
    "Azmin": 0.0,
    "Azmax": 2.0,
    "Max_step": 20,
    "cut_fixed_horizon": False,
    "relative_scaling_mode": False,
    "constant_z_mode": True,
    "use_polar_action": False,
    "use_level_scoop": True,
}


def _find_variant_file(model_path):
    """モデルの親ディレクトリを遡り、最も近いvariant.txtを返す。"""
    for directory in Path(model_path).expanduser().resolve().parents:
        candidate = directory / "variant.txt"
        if candidate.is_file():
            return candidate
    return None


def _read_variant_file(variant_path):
    """train_scoop_path.pyが保存したkey: value形式を辞書へ戻す。"""
    values = {}
    for line in variant_path.read_text(encoding="utf8").splitlines():
        if ":" not in line:
            continue
        key, raw_value = line.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if not key or not raw_value or key == "Notes":
            continue
        try:
            value = ast.literal_eval(raw_value)
        except (SyntaxError, ValueError):
            value = raw_value
        values[key] = value
    return values


def build_evaluation_env_params(model_path):
    """保存runの設定を優先して2D評価環境パラメータを構築する。"""
    env_params = dict(DEFAULT_2D_EVALUATION_PARAMS)
    variant_path = _find_variant_file(model_path)

    if variant_path is not None:
        saved_params = _read_variant_file(variant_path)
        saved_env_params = saved_params.get("scoop_env_params")
        if isinstance(saved_env_params, dict):
            env_params.update(saved_env_params)
        for key in DEFAULT_2D_EVALUATION_PARAMS:
            if key in saved_params:
                env_params[key] = saved_params[key]

    if env_params.get("constant_z_mode") is not True:
        raise ValueError(
            "This evaluator accepts only 2D checkpoints with "
            "constant_z_mode=True."
        )
    if env_params.get("relative_scaling_mode") is not False:
        raise ValueError(
            "2D evaluation requires relative_scaling_mode=False."
        )
    if env_params.get("use_polar_action", False):
        raise ValueError("2D evaluation does not support polar actions.")

    return env_params, variant_path

def gen_obs(sim_env, state, prev_action):
    obs = state
    previous_collision = np.zeros(1, dtype=np.float32)

    # パラメータに基づいて観測範囲を切り出す
    j_min, j_max = sim_env.unwrapped.params.get('obs_crop_j', [0, obs.shape[0]])
    i_min, i_max = sim_env.unwrapped.params.get('obs_crop_i', [0, obs.shape[1]])
    obs = obs[j_min:j_max, i_min:i_max]

    if sim_env.unwrapped.observation_space.dtype == np.uint8:
        # CnnPolicy向けの処理: uint8の画像形式に変換
        # パラメータで指定された最大高さで正規化し、[0, 255]にスケーリング
        max_height = sim_env.unwrapped.params.get('obs_max_height', 3.0)
        # 負の値も0にクリップしてから正規化
        obs_normalized = np.clip(obs, 0.0, max_height) / max_height
        obs_scaled = (obs_normalized * 255).astype(np.uint8)
        # チャンネルの次元を追加 (高さ, 幅, 1)
        obs_reshaped = np.expand_dims(obs_scaled, axis=-1)
        return obs_reshaped
    else:
    #     # MLPポリシー向けの処理: float32のまま返す
        # 切り出した観測範囲 obs の中だけで最高地点を探索
        peak_idx = np.unravel_index(
            np.nanargmax(obs),
            obs.shape
        )

        # obs はすでに切り出し後なので、そのままローカル座標
        local_peak_j = peak_idx[0]
        local_peak_i = peak_idx[1]

        peak_info = np.array(
            [
                local_peak_i,
                local_peak_j,
                obs[peak_idx]
            ],
            dtype=np.float32
)

        return {
        "terrain": obs.astype(np.float32),  # 地形データ
        "peak_info": peak_info,             # 現在の最高高度地点の (i, j, z)
        "prev_action": prev_action,     # 前回の行動
        "previous_collision": previous_collision  # 前回の衝突状況
    }

# --- 共通の評価ループ関数 ---
def run_evaluation_loop(env, sim_env, robot_actions, model, positions, save_dir, model_path, csv_path, file_prefix):
    """
    指定された初期位置リストに基づいて評価ループを実行し、ログとGIFを保存する共通関数。
    """
    step_count_log = []
    total_reward_log = []
    total_volume_log = []
    mesh_width_m = float(sim_env.unwrapped.params['Md'])
    if not np.isfinite(mesh_width_m) or mesh_width_m <= 0:
        raise ValueError(f"Invalid terrain mesh width Md: {mesh_width_m}")
    cell_area_m2 = mesh_width_m ** 2
    max_physical_actions_raw = os.environ.get("PPO2D_MAX_PHYSICAL_ACTIONS")
    max_physical_actions = None
    if max_physical_actions_raw is not None:
        try:
            max_physical_actions = int(max_physical_actions_raw)
        except ValueError as exc:
            raise ValueError("PPO2D_MAX_PHYSICAL_ACTIONS must be a positive integer") from exc
        if max_physical_actions <= 0:
            raise ValueError("PPO2D_MAX_PHYSICAL_ACTIONS must be a positive integer")

    def terrain_integral_sim_m3(observation):
        """観測窓の標高積分。地表のオフセットも含むため、単体では土砂量ではない。"""
        terrain = np.asarray(observation['terrain'], dtype=np.float64)
        if terrain.size == 0 or not np.isfinite(terrain).all():
            raise ValueError("Terrain observation is empty or contains NaN/Inf; volume cannot be estimated")
        return float(np.sum(terrain, dtype=np.float64) * cell_area_m2)

    def print_terrain_integral(volume_sim_m3):
        print(f"Terrain height sum [sim m]: {volume_sim_m3 / cell_area_m2:.6f}")
        print(f"Terrain integral [sim m^3, ground offset included]: {volume_sim_m3:.6f}")

    diagnostic_dir = (
        Path(save_dir) / "alignment_diagnostics" /
        f"{Path(model_path).parent.name}_"
        f"{datetime.now(timezone.utc).astimezone(ZoneInfo('Asia/Tokyo')).strftime('%Y%m%d_%H%M%S_%f')}"
    )
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    print(f"掘削直前の座標診断データを保存します: {diagnostic_dir}")
    
    # ファイル名用のモデル名を取得
    model_name_for_file = os.path.basename(os.path.dirname(model_path))

    for i, pos in enumerate(positions):
        print(f"\n--- エピソード {i+1}/{len(positions)} (初期位置: {pos}) ---")

        # 環境のリセット
        # obs, info = env.reset(options={'pile_position': pos})
        obs, info = env.reset(options={'pile_position': pos})
        wrapper_sim_env = getattr(env.unwrapped, 'simulator_env', None)
        shared_simulator = getattr(wrapper_sim_env, 'unwrapped', None) is sim_env.unwrapped
        print(f"Reset uses shared simulator: {shared_simulator}; "
              f"pile_volume={sim_env.unwrapped.pile_volume!r}")
        if not shared_simulator:
            raise RuntimeError(
                "The experiment wrapper and evaluator refer to different simulator environments."
            )
        # 実機の掘削前に、70%終了判定で使う初期土砂量を検証する。
        # DEMの標高積分には床面オフセットが含まれるため、代用しない。
        pile_volume = sim_env.unwrapped.pile_volume
        try:
            pile_volume = float(pile_volume)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "sim_env.pile_volume is not initialized after env.reset; "
                "check that the experiment wrapper resets the same simulator_env "
                "before physical excavation."
            ) from exc
        if not np.isfinite(pile_volume) or pile_volume <= 0:
            raise RuntimeError(
                "sim_env.pile_volume must be a positive finite value after "
                f"env.reset, got {pile_volume!r}."
            )
        print(f"Termination pile_volume [sim m^3]: {pile_volume:.6f}; "
              f"70% target: {pile_volume * 0.70:.6f}")
        expanded_state = env.unwrapped.update_state()

        expanded_state = env.unwrapped.update_state()
        prev_action = np.zeros(2, dtype=np.float32)
        obs = gen_obs(sim_env=sim_env, state=expanded_state, prev_action=prev_action)

        print_terrain_integral(terrain_integral_sim_m3(obs))
        print("Peak info:", obs['peak_info'])
        
        done = False
        truncated = False
        total_reward = 0.0
        total_volume = 0.0
        step_count = 0
        physical_action_count = 0

        while not (done or truncated):
            before_integral_sim_m3 = terrain_integral_sim_m3(obs)
            # 行動の決定
            action, _states = model.predict(obs, deterministic=True)
            action = np.asarray(action, dtype=np.float32).reshape(-1)
            if action.shape != (2,):
                raise ValueError(
                    "The evaluation policy must output shape (2,), "
                    f"got {action.shape}."
                )

            paths = sim_env.unwrapped.action2path_cut_xyz(action)
            path = paths[0]

            # 掘削に使った観測・経路・Z参照元を、実機指令の前に同時保存する。
            # physical_action_count は実動作番号を示す。
            physical_action_count += 1
            snapshot_path = diagnostic_dir / f"episode_{i+1:02d}_action_{physical_action_count:03d}.npz"
            save_snapshot(
                snapshot_path,
                terrain=obs["terrain"],
                full_state=sim_env.unwrapped.state,
                peak_info=obs["peak_info"],
                action=action,
                path=path,
                params=sim_env.unwrapped.params,
                robot_frame={
                    "X_origin": robot_actions.X_origin,
                    "Y_origin": robot_actions.Y_origin,
                    "Z_origin": robot_actions.Z_origin,
                    "scale": robot_actions.scale,
                },
                pile_position=pos,
            )
            report_path, plot_path, _report = write_report(snapshot_path)
            print(f"掘削前の座標図: {plot_path}")
            print(f"掘削前の数値表: {report_path}")
            if os.environ.get("PPO2D_ALIGNMENT_CAPTURE_ONLY") == "1":
                print("座標診断用の観測を保存しました。掘削動作は実行しません。")
                return step_count_log, total_reward_log, total_volume_log

            # robot_actions.auto_scoop_excavation(path = path, 
            # scoop_start_len=sim_env.unwrapped.params.get('level_scoop_straight_distance', 0),
            # pitch_s = sim_env.unwrapped.params.get('scoop_initial_pitch_angle', 0), 
            # pitch_e = sim_env.unwrapped.params.get('bucket_max_pitch_angle', 0), mode = "level_scoop")

            robot_actions.auto_scoop_excavation(path = path, 
            scoop_start_len=2.0,
            pitch_s = 0, 
            pitch_e = sim_env.unwrapped.params.get('bucket_max_pitch_angle', 0), mode = "level_scoop")

            robot_actions.safe_reset_shovel()

            expanded_state = env.unwrapped.update_state()
            obs = gen_obs(sim_env=sim_env, state=expanded_state, prev_action=action)

            matplotlib.use('TkAgg')
            dem = np.squeeze(obs['terrain'])
            plt.imshow(dem)
            plt.show()

            # 同一観測窓の標高差にセル面積を掛け、実動作1回につき1回だけ加算する。
            # この差は見かけの正味減少量であり、バケットに入った実測量ではない。
            after_integral_sim_m3 = terrain_integral_sim_m3(obs)
            current_volume = before_integral_sim_m3 - after_integral_sim_m3
            total_volume += current_volume
            step_count += 1

            print(f"before_terrain_integral_sim_m3 = {before_integral_sim_m3:.6f}")
            print(f"estimated_net_decrease_sim_m3 = {current_volume:.6f}")
            print(f"total_estimated_net_decrease_sim_m3 = {total_volume:.6f}")


            reward = sim_env.unwrapped.reward_func_cut(step=step_count, cut_volume=current_volume, total_volume=total_volume)
            total_reward += reward
            
            done = sim_env.unwrapped.is_terminated_cut(total_volume)
            truncated = (
                step_count >= sim_env.unwrapped.params.get('Max_step', 20)
                or (max_physical_actions is not None
                    and physical_action_count >= max_physical_actions)
            )
            # 環境の更新
            # obs, reward, done, truncated, info = env.step(action)
            
            print_terrain_integral(after_integral_sim_m3)
            print("Peak info:", obs['peak_info'])
            
            # --- 【重要】infoの取得処理（DummyVecEnv対策） ---
            # infoがリスト（ベクトル環境）か辞書（通常環境）かを判別して正しく取り出す
            # if isinstance(info, list):
            #     actual_info = info[0]
            # else:
            #     actual_info = info
            
            print(
                f"Step {step_count}:"
                f"NormalizedAction=[x={action[0]:.2f}, y={action[1]:.2f}], "
                f"EstimatedCutVol={current_volume:.3f} sim_m3, "
                f"TotalEstimatedVol={total_volume:.3f} sim_m3, "
            )

        # --- エピソード終了後の処理 ---
        step_count_log.append(step_count)
        total_reward_log.append(total_reward)
        total_volume_log.append(total_volume)
        print(f"エピソード終了。総ステップ数: {step_count}, 総報酬: {total_reward:.2f}, "
              f"観測地形の推定正味減少量: {total_volume:.3f} sim_m3")
    
        # CSVファイルに結果を追記
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            model_name = os.path.basename(os.path.dirname(model_path))
            # エピソード番号識別子 (例: 0_1, 1_1)
            episode_id = f"{file_prefix}_{i+1}"
            writer.writerow([episode_id, model_name, pos[0], pos[1], f"{total_reward:.4f}", f"{total_volume:.4f}", step_count])

        # GIFアニメーションの保存
        gif_filename = f"{file_prefix}_episode_{i+1}_model_{model_name_for_file}_pos_{pos[0]}_{pos[1]}.gif"
        gif_path = os.path.join(save_dir, gif_filename)
        
        # save_animationはbullenv側のメソッド
        sim_env.unwrapped.save_animation(path=gif_path, video_length=16, save_frames=True)

    return step_count_log, total_reward_log, total_volume_log


# --- メインの評価関数 ---
def evaluate_and_save_gif(model_path, save_dir="evaluation_gifs_exp"):
    """
    2次元actionで学習したモデルを評価し、GIFアニメーションとして保存する。
    """
    # --- 1. 環境とモデルの準備 ---
    print(f"モデル {model_path} を読み込んでいます...")
    
    try:
        env_params, variant_path = build_evaluation_env_params(model_path)
    except (OSError, ValueError) as exc:
        print(f"評価設定の読み込み中にエラーが発生しました: {exc}")
        return

    if variant_path is None:
        print("variant.txtがないため、2D評価の既定値を使用します。")
    else:
        print(f"保存run設定を使用します: {variant_path}")
    
    ##実験装置を動かすための処理########################
    sensor_class = Astra2Functions()
    robot_actions = RobotActions(sensor_class)

    sim_env = gym.make(
        'hoeenv-taniguchi-2D',
        render_mode='bufferonly',
        params=env_params,
    )
    if sim_env.action_space.shape != (2,):
        sim_env.close()
        raise RuntimeError(
            f"2D evaluation requires action shape (2,), got "
            f"{sim_env.action_space.shape}."
        )
    exp_env = gym.make('experiment', kwargs={'simulator_env':sim_env, 'robot_actions': robot_actions})

    start = time.time()
    robot_actions.disable_tcp()
    robot_actions.safe_reset()

    # state = env.unwrapped.simulator_env.unwrapped.state
    # target = state[135:215, 110:180]#state[175:201, 115:175]
    # np.savetxt("./bullenvs/bullenv_exp_yamamoto/target.csv", target, delimiter=",")
    # robot_actions.safe_reset()
    # obs, info = env.reset(options ={'pile_position':(0,0)})
    
    #実機評価時
    # env = Remote(env)

    # --- 緑色の目標範囲枠を非表示にする ---
    sim_env.unwrapped.set_params('R_show_area', False)

    # --- 環境パラメータの確認 ---
    print("\n--- 評価に使用する環境パラメータ ---")
    params_to_check = [
        'constant_z_mode',
        'relative_scaling_mode',
        'bucket_capture_ratio',
        'Bucket_volume',
        'Max_step',
        'cut_fixed_horizon',
    ]
    for p_name in params_to_check:
        value = sim_env.unwrapped.params.get(p_name, 'N/A (Not Found)')
        print(f"  - {p_name}: {value}")
    print("------------------------------------")

    try:
        model = PPO.load(model_path, env=sim_env)
    except Exception as e:
        print(f"モデルの読み込み中にエラーが発生しました: {e}")
        exp_env.close()
        return

    if model.action_space.shape != (2,):
        print(
            "読み込んだモデルは2次元actionではありません: "
            f"{model.action_space.shape}"
        )
        exp_env.close()
        return

    os.makedirs(save_dir, exist_ok=True)
    print(f"GIFは {save_dir} ディレクトリに保存されます。")

    # --- CSVファイルの準備 ---
    # 旧CSVには面積換算前・二重加算の値が混在し得るため、別ファイルへ保存する。
    csv_path = os.path.join(save_dir, "evaluation_results_sim_m3.csv")
    csv_header = ["episode_id", "model_path", "initial_pos_x", "initial_pos_y", "total_reward", "estimated_net_terrain_decrease_sim_m3", "steps"]
    
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(csv_header)

    # --- 2. 評価用ポジションの定義 ---
    validation_positions_done = [[0, 0]]
    # validation_positions_done = env.unwrapped.params['training_pile_positions']
    # validation_positions_undone = [[0, -1], [-1, 0], [1, 0], [0, 1]]

    # --- 3. 学習位置における評価 (prefix: "0") ---
    print("\n=== 学習位置における評価を開始 ===")
    logs_done = run_evaluation_loop(
        exp_env, sim_env, robot_actions, model, validation_positions_done, save_dir, model_path, csv_path, file_prefix="0"
    )
    if os.environ.get("PPO2D_ALIGNMENT_CAPTURE_ONLY") == "1":
        sim_env.close()
        print("座標診断用の掘削前データを保存しました。")
        return
    
    # --- 4. 未学習位置における評価 (prefix: "1") ---
    # print("\n=== 未学習位置における評価を開始 ===")
    # logs_undone = run_evaluation_loop(
    #     env, model, validation_positions_undone, save_dir, model_path, csv_path, file_prefix="1"
    # )

    # --- 5. 最終結果の集計表示 ---
    sim_env.close()
    
    print("\n========== 評価完了 ==========")
    
    # 学習位置の集計
    step_log, reward_log, vol_log = logs_done
    print("\n[学習位置の結果]")
    for i in range(len(step_log)):
        print(f"  Pos {validation_positions_done[i]}: Step={step_log[i]}, Reward={reward_log[i]:.2f}, Vol={vol_log[i]:.2f}")
    if len(step_log) > 0:
        print(f"  >> 平均: Step={sum(step_log)/len(step_log):.2f}, Reward={sum(reward_log)/len(reward_log):.2f}, Vol={sum(vol_log)/len(vol_log):.2f}")

    # # 未学習位置の集計
    # step_log, reward_log, vol_log = logs_undone
    # print("\n[未学習位置の結果]")
    # for i in range(len(step_log)):
    #     print(f"  Pos {validation_positions_undone[i]}: Step={step_log[i]}, Reward={reward_log[i]:.2f}, Vol={vol_log[i]:.2f}")
    # if len(step_log) > 0:
    #     print(f"  >> 平均: Step={sum(step_log)/len(step_log):.2f}, Reward={sum(reward_log)/len(reward_log):.2f}, Vol={sum(vol_log)/len(vol_log):.2f}")


if __name__ == '__main__':
    # ここに評価したいモデルのパスを指定
    TARGET_MODEL_PATHS = [
        "taniguchi/models/2D_output/2026_1013_1917_s1/best_model_9681920_2.0236_7.1801/best_model.zip",
    ]

    # パスチェックと実行
    if not TARGET_MODEL_PATHS:
        print("評価する2次元モデルをTARGET_MODEL_PATHSへ指定してください。")
    elif not all(os.path.exists(p) for p in TARGET_MODEL_PATHS):
        print("エラー: TARGET_MODEL_PATHSリスト内の一つ以上のモデルファイルが見つかりません。")
    else:
        print(f"{len(TARGET_MODEL_PATHS)}個のモデルの評価を開始します。")
        for model_path in TARGET_MODEL_PATHS:
            if os.path.exists(model_path):
                evaluate_and_save_gif(model_path=model_path)
