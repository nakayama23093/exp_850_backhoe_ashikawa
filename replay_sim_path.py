# シミュレータ (backenv_hybrid) で選ばれた軌道 simulator_path.csv を、そのまま実機で再生するスクリプト
#
# ファイルの置き場所 (すべて tamura/ の下):
#   tamura/sim_paths/<pos_dx_dy_vol_...>/simulator_path.csv   再生する CSV (フォルダ名ごとコピーする)
#   tamura/replay_log/<日時>_<CSVのフォルダ名>/                 再生結果 (npz, 集計CSV, ステップごとの画像)
# 実行はこれまでどおり exp_850_backhoe_taniguchi/ で行う (common/, csv_config/ などを相対パスで読むため)
#
#   python replay_sim_path.py --dry-run              # 実機に接続せず、再生する経路だけ表示
#   python replay_sim_path.py                        # 実機で再生 (各ステップの前に Enter で確認)
#   python replay_sim_path.py --yes                  # 確認なしで連続再生
#   python replay_sim_path.py --csv <path> --start 3 --steps 5
#   python replay_sim_path.py --reset                # 最初に env.reset で地面をならし、土砂山を自動配置
#   python replay_sim_path.py --reset --pile-pos 0.5 -0.5   # 配置位置 (学習時の pile_position) を指定
#
# simulator_path.csv の列:
#   x, y, z, s       : 方策の出力 (正規化行動 [-1, 1])。backenv_hybrid の action2path で経路に変換する
#   curl_start_dist  : シミュレータで実際に巻き込みを始めた距離[m] (l_c をメッシュに丸めた値)
#   curl_trigger     : 'length' (巻き込みあり) / 'forced' (終点で巻き込み) / 'none' (掘削取り消し)
#   cut_volume, pushed_volume : シミュレータでの結果 (比較用に記録するだけ)
#   phi_final_deg    : backenv_hybrid の CSV にだけある列 (無くてもよい)
#
# 土砂山は学習時の pile_position に合わせて置く (pos_0_0 なら backenv_hybrid の (-4, 0) = 実機の (-4, -1))。
#
# 【backenv_posture_capacity 用の変更】
# - phi_final_deg 列が無い CSV (backenv_posture_capacity の学習 / make_sim_path.py が出力) も読める
# - 巻き込み半径を --scoop-radius で指定 (既定 1.288 = backenv_posture_capacity の Curl_R。backenv_hybrid は 1.3)
# - めり込み判定をシミュレータと揃える: 掘削前に測った地形で、始点の刃先高さ z が地表より --cancel-tol 以上低い
#   (または z<0) なら、そのステップは掘らずに飛ばす (シミュレータの掘削取り消しと同じ扱い)。--no-cancel-check で無効
#   飛ばしたステップも地形を記録するので、replay_log.npz の terrain/state は常に [初期, step0後, step1後, ...] と行動に対応する
# - CSV と同じフォルダに env_params.json (make_sim_path.py が出力) があれば replay_log へコピーする (compare_sim_real.py 用)
#
# 【土砂山への位置合わせ (既定で有効。--no-align で無効)】
# 手で置いた山は目標位置から少しずれるので、軌跡を山に合わせて平行移動してから再生する。
#   1. 再生前に測った実機の地形と、sim の同じステップの地形 (CSV と同じフォルダの sim_rollout.npz の states[start]) の
#      両方で、高さ重み付きの重心 (pile_center) を求める。同じ計算をするので、重心計算のクセ (窓の端など) は打ち消し合う
#      (sim_rollout.npz が無いときは、sim 側の重心を目標位置 (SIM_POX+dx, SIM_POY+dy) とする)
#   2. オフセット = 実機の重心 - sim の重心。Md (0.2 m) の倍数に丸める (比較スクリプトはセル単位でずらすため)
#   3. 全ステップの経路を同じオフセットでずらして再生する (途中で測り直さない)
#   オフセットは replay_log.npz の pile_offset に保存し、compare_sim_real.py / compare_push.py が戻して比べる。
#   --pile-offset DX DY で手で指定もできる (--start で続きから再生するとき、前回のオフセットを使う場合など)
import argparse
import csv
import datetime
import math
import os
import re
import shutil
import time

import numpy as np

TAMURA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tamura")
DEFAULT_CSV = os.path.join(TAMURA_DIR, "sim_paths", "pos_0_0_vol_9.1514", "simulator_path.csv")
LOG_ROOT = os.path.join(TAMURA_DIR, "replay_log")

# backenv_hybrid (backenv_config.py) の行動範囲
AXMIN, AXMAX = -8.0, 0.0
AYS, AYE = 4.0, -4.0
AZMIN, AZMAX = 0.0, 2.0
CURL_LEN_MIN = 0.0

# val_grpo_push.py と同じ座標変換・掘削パラメータ
FRAME_SHIFT = (0.0, -1.0)
Md = 0.2
PITCH_S, PITCH_E = 0, 55
SCOOP_RADIUS = 1.288  # backenv_posture_capacity の Curl_R (backenv_hybrid は 1.3。--scoop-radius で変更)
CANCEL_TOL = 0.05     # めり込み判定の許容 [m] (床の DEM のばらつき分。check_floor_height.py の tol と同じ)

# backenv_hybrid の土砂山配置原点 (POx, POy)。実機側 (hoeenv) は FRAME_SHIFT だけずれた (-4, -1)
SIM_POX, SIM_POY = -4.0, 0.0
PILE_TOL = 0.4  # 測った山の重心がこれ以上ずれていたら警告 [m]
ALIGN_MAX = 1.0  # 位置合わせのオフセットがこれより大きければ確認する (山を置き直すほうがよい) [m]


def action2path_hybrid(action):
    """backenv_hybrid の action2path と同じ変換 (x, y, z, s) -> path = [xs, xe, ys, ye, z, tilt, s], l_c[m]"""
    xs = np.interp(action[0], [-1, 1], [AXMIN, AXMAX])
    xe = (AXMIN + AXMAX) / 2
    ys = np.interp(action[1], [-1, 1], [AYS, AYE])
    ye = AYE
    z = np.interp(action[2], [-1, 1], [AZMIN, AZMAX])
    L = float(np.hypot(xe - xs, ye - ys))
    l_c = float(np.interp(action[3], [-1, 1], [CURL_LEN_MIN, L]))
    s = min(l_c / L, 1.0) if L > 1e-6 else 1.0
    return [float(xs), float(xe), float(ys), float(ye), float(z), 0, s], l_c


def shift_path(path, offset):
    """経路 [xs, xe, ys, ye, z, tilt, s] を水平に offset (dx, dy) [m] だけずらす"""
    dx, dy = offset
    xs, xe, ys, ye, z, tilt, s = path
    return [xs + dx, xe + dx, ys + dy, ye + dy, z, tilt, s]


def to_robot_path(path):
    return shift_path(path, FRAME_SHIFT)


def sim_reference_center(csv_dir, step, target_xy):
    """位置合わせの基準にする sim の土砂山の重心 (sim 座標)。
    sim_rollout.npz の states[step] (= step の直前の sim の地形) の観測窓に、実機と同じ pile_center をかける。
    return: (cx, cy, 出どころの説明)。どちらも無ければ (nan, nan, ...)"""
    rollout = os.path.join(csv_dir, "sim_rollout.npz")
    if os.path.exists(rollout):
        states = np.load(rollout)["states"]
        if step < len(states):
            cx, cy = pile_center(np.asarray(states[step])[155:195, 135:175])  # 観測窓 x -8~0, y -4~4
            return cx, cy, f"sim_rollout.npz の states[{step}]"
    if target_xy is not None:
        return target_xy[0], target_xy[1], "目標位置 (sim_rollout.npz が無いため)"
    return float("nan"), float("nan"), "なし"


def quantize(v, step=Md):
    return float(round(v / step) * step)


def out_of_action_range(path):
    """ずらした経路の始点が sim の行動範囲 (x AXMIN~AXMAX, y AYE~AYS) を出ているか。
    終点 (機体位置) は方策が選ぶ値ではなく、sim では常に範囲の端 (y=AYE) にあるので見ない"""
    xs, ys = path[0], path[2]
    eps = 1e-6
    return not (AXMIN - eps <= xs <= AXMAX + eps) or not (min(AYS, AYE) - eps <= ys <= max(AYS, AYE) + eps)


def pile_pos_from_path(csv_path):
    """フォルダ名の pos_<dx>_<dy>_vol_... から pile_position を読む (見つからなければ None)"""
    m = re.search(r"pos_(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)", csv_path)
    return (float(m.group(1)), float(m.group(2))) if m else None


def pile_center(terrain):
    """観測 (40x40) から土砂山の重心を backenv_hybrid 座標 [m] で返す (val_grpo_push.py と同じ)"""
    w = np.clip(terrain - np.median(terrain), 0, None)
    if w.sum() < 1e-6:
        return float("nan"), float("nan")
    rows, cols = np.indices(terrain.shape)
    x = -8.0 + (np.sum(w * cols) / w.sum() + 0.5) * Md
    y = -4.0 + (np.sum(w * rows) / w.sum() + 0.5) * Md
    return float(x), float(y)


def load_sim_path(csv_path):
    rows = []
    with open(csv_path, newline='') as f:
        for r in csv.DictReader(f):
            rows.append({
                'action': np.array([float(r['x']), float(r['y']), float(r['z']), float(r['s'])], dtype=np.float32),
                'curl_start_dist': float(r['curl_start_dist']) if r['curl_start_dist'] not in ('', 'nan') else float('nan'),
                'curl_trigger': r['curl_trigger'],
                'phi_final_deg': float(r['phi_final_deg']) if r.get('phi_final_deg') not in (None, '') else float('nan'),
                'cut_volume': float(r['cut_volume']),
                'pushed_volume': float(r['pushed_volume']),
            })
    return rows


def plan_step(row, offset=(0.0, 0.0)):
    """CSV の1行から、実機に送る経路と巻き込み開始距離を決める。
    return: path (sim の経路), path_aligned (山に合わせて offset だけずらした経路, sim 座標),
            path_robot (path_aligned の実機座標), l_c, l_c_policy, L"""
    path, l_c_policy = action2path_hybrid(row['action'])
    L = math.hypot(path[1] - path[0], path[3] - path[2])
    if row['curl_trigger'] == 'length' and not math.isnan(row['curl_start_dist']):
        l_c = row['curl_start_dist']  # シミュレータで実際に使われた値
    else:
        l_c = L                       # 巻き込みなし (経路の終点まで直線)
    path_aligned = shift_path(path, offset)
    return path, path_aligned, to_robot_path(path_aligned), l_c, l_c_policy, L


def path_polyline(path, l_c):
    """刃先の水平軌跡 (始点, 巻き込み開始点, 巻き込み終了点) を sim 座標で返す。
    巻き込みの前進量は backenv_hybrid と同じく R*sin(90°)=R (機体位置は越えない)"""
    xs, xe, ys, ye = path[0], path[1], path[2], path[3]
    L = math.hypot(xe - xs, ye - ys)
    ux, uy = (xe - xs) / L, (ye - ys) / L
    d_curl = l_c + min(SCOOP_RADIUS, max(L - l_c, 0.0))
    return (xs, ys), (xs + ux * l_c, ys + uy * l_c), (xs + ux * d_curl, ys + uy * d_curl)


def save_step_image(filename, title, before, after=None, path=None, l_c=None):
    """観測窓 (40x40) の 掘削前 / 掘削後 / 差分 を png 保存。path があれば刃先の軌跡を重ねる (実線=直線部, 破線=巻き込み)"""
    from matplotlib.figure import Figure  # pyplot を使わない (実験中の他のウィンドウに影響させない)
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    extent = [-8.0, 0.0, -4.0, 4.0]  # 観測窓の範囲 (backenv_hybrid 座標)
    vmax = max(float(np.nanmax(before)), 0.1)
    panels = [("before", before, 'Oranges', 0, vmax)]
    if after is not None:
        diff = after - before
        lim = max(float(np.nanmax(np.abs(diff))), 0.05)
        panels += [("after", after, 'Oranges', 0, vmax), ("after - before", diff, 'coolwarm', -lim, lim)]

    fig = Figure(figsize=(4.2 * len(panels), 4.4))
    FigureCanvasAgg(fig)
    for n, (name, img, cmap, lo, hi) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), n + 1)
        im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, origin='lower', extent=extent)
        fig.colorbar(im, ax=ax, fraction=0.046)
        if path is not None:
            p0, p1, p2 = path_polyline(path, l_c)
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], 'k-', lw=1.5)
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'k--', lw=1.5)
            ax.plot(*p0, 'ko', ms=4)
        ax.set_title(name)
        ax.set_xlabel("x [m] (sim)")
        ax.set_ylabel("y [m] (sim)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=110)


def check_cancel(terrain, path, tol):
    """シミュレータのめり込み判定 (backenv_base.step) と同じ: 始点の刃先 z が地表より低い、または z<0 なら取り消し。
    terrain は観測窓 (40x40, sim 座標)。DEM のばらつきを tol だけ許す。return: (取り消すか, 始点の地表高)"""
    xs, ys, z = path[0], path[2], path[4]
    i = int((xs + 35.0) / Md) - 135  # env の xy2ij(return_int=True) と同じ切り捨て - 観測窓の左端
    j = int((ys + 35.0) / Md) - 155
    h = float(terrain[j, i]) if (0 <= j < terrain.shape[0] and 0 <= i < terrain.shape[1]) else float('nan')
    return bool(z < 0.0 or (h == h and z < h - tol)), h


def print_step(k, row, path, path_aligned, path_robot, l_c, l_c_policy, L):
    print(f"step {k}: action={np.round(row['action'], 3)}")
    print(f"   sim   start=({path[0]:+.2f}, {path[2]:+.2f}) end=({path[1]:+.2f}, {path[3]:+.2f}) z={path[4]:.2f}")
    if path_aligned[:4] != path[:4]:
        print(f"   align start=({path_aligned[0]:+.2f}, {path_aligned[2]:+.2f}) "
              f"end=({path_aligned[1]:+.2f}, {path_aligned[3]:+.2f})  (山に合わせてずらした経路, sim 座標)"
              + ("  ※ sim の行動範囲の外" if out_of_action_range(path_aligned) else ""))
    print(f"   robot start=({path_robot[0]:+.2f}, {path_robot[2]:+.2f}) end=({path_robot[1]:+.2f}, {path_robot[3]:+.2f})")
    print(f"   L={L:.2f}  l_c={l_c:.3f} (方策の指定 {l_c_policy:.3f}, trigger={row['curl_trigger']})  "
          f"sim結果: cut={row['cut_volume']:.3f} push={row['pushed_volume']:.3f}"
          + (f" phi_final={row['phi_final_deg']:.1f}" if row['phi_final_deg'] == row['phi_final_deg'] else ""))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default=DEFAULT_CSV, help='simulator_path.csv のパス')
    parser.add_argument('--start', type=int, default=0, help='何ステップ目から再生するか (0始まり)')
    parser.add_argument('--steps', type=int, default=None, help='再生するステップ数 (省略で最後まで)')
    parser.add_argument('--dry-run', action='store_true', help='実機・カメラに接続せず経路だけ表示')
    parser.add_argument('--yes', action='store_true', help='各ステップ前の確認をしない')
    parser.add_argument('--no-measure', action='store_true', help='掘削前後の地形を測らない')
    parser.add_argument('--sleep', type=float, default=2.0, help='掘削後、計測までの待ち時間 [s]')
    parser.add_argument('--reset', action='store_true',
                        help='再生前に env.reset で地面をならし、土砂山をロボットで自動配置する')
    parser.add_argument('--pile-pos', type=float, nargs=2, metavar=('DX', 'DY'), default=None,
                        help='土砂山の pile_position (原点からのずれ[m])。省略時は CSV のフォルダ名 pos_<dx>_<dy> から読む')
    parser.add_argument('--scoop-radius', type=float, default=SCOOP_RADIUS,
                        help=f'巻き込み半径 [m] (既定 {SCOOP_RADIUS} = backenv_posture_capacity の Curl_R。backenv_hybrid は 1.3)')
    parser.add_argument('--cancel-tol', type=float, default=CANCEL_TOL,
                        help='めり込み判定の許容 [m]。始点の z が地表 - これ より低ければ掘らない')
    parser.add_argument('--no-cancel-check', action='store_true', help='めり込み判定をせず、すべてのステップを掘る')
    parser.add_argument('--no-align', action='store_true',
                        help='土砂山への位置合わせをしない (sim の経路をそのまま再生する。これまでの動作)')
    parser.add_argument('--pile-offset', type=float, nargs=2, metavar=('DX', 'DY'), default=None,
                        help='位置合わせのオフセット [m] (sim 座標) を手で指定する (測った重心から求めない)')
    parser.add_argument('--align-max', type=float, default=ALIGN_MAX,
                        help=f'オフセットがこれより大きければ確認する [m] (既定 {ALIGN_MAX})')
    args = parser.parse_args()
    SCOOP_RADIUS = args.scoop_radius

    rows = load_sim_path(args.csv)
    end = len(rows) if args.steps is None else min(len(rows), args.start + args.steps)
    targets = list(range(args.start, end))
    print(f"[replay] {args.csv}")
    print(f"[replay] 全 {len(rows)} ステップ中 {args.start}〜{end - 1} を再生 / FRAME_SHIFT={FRAME_SHIFT} / "
          f"scoop_radius={SCOOP_RADIUS}")

    pile_pos = tuple(args.pile_pos) if args.pile_pos is not None else pile_pos_from_path(args.csv)
    if pile_pos is None:
        if args.reset:
            raise SystemExit("[replay] pile_position が分かりません。--pile-pos DX DY で指定してください")
        target_xy = None
    else:
        target_xy = (SIM_POX + pile_pos[0], SIM_POY + pile_pos[1])
        print(f"[replay] pile_position={pile_pos} -> 土砂山の中心 sim({target_xy[0]:+.2f}, {target_xy[1]:+.2f}) "
              f"= 実機({target_xy[0] + FRAME_SHIFT[0]:+.2f}, {target_xy[1] + FRAME_SHIFT[1]:+.2f})"
              f"{'  [--reset で自動配置]' if args.reset else '  [手動で配置]'}")
    if args.start > 0 and args.reset:
        print("[replay] 注意: --start > 0 で --reset すると、途中のステップを初期地形から再生することになります")
    print()

    csv_dir = os.path.dirname(os.path.abspath(args.csv))
    if args.no_align:
        print("[replay] 位置合わせ: しない (--no-align)")
    elif args.pile_offset is not None:
        print(f"[replay] 位置合わせ: --pile-offset で指定 ({args.pile_offset[0]:+.2f}, {args.pile_offset[1]:+.2f}) m")
    else:
        ref_cx, ref_cy, ref_src = sim_reference_center(csv_dir, args.start, target_xy)
        print(f"[replay] 位置合わせ: 再生前に測った山の重心を sim の重心 ({ref_cx:+.2f}, {ref_cy:+.2f}) [{ref_src}] に合わせる")

    if args.dry_run:
        off = tuple(args.pile_offset) if (args.pile_offset is not None and not args.no_align) else (0.0, 0.0)
        if off == (0.0, 0.0) and not args.no_align and args.pile_offset is None:
            print("[replay] --dry-run では地形を測らないので、オフセット 0 で表示します")
        for k in targets:
            print_step(k, rows[k], *plan_step(rows[k], off))
        raise SystemExit

    ##実験装置を動かすための処理########################
    import gymnasium as gym
    from bullenvs import *
    from common import *
    from common.robot_actions2 import RobotActions
    from common.astra2_functions import Astra2Functions
    from bullenvs.hoeenv_exp_taniguchi.bullenv_config import Config
    ####################################################

    sensor_class = Astra2Functions()  # カメラ起動
    robot_actions = RobotActions(sensor_class)  # xArmに接続

    simulator_env = Config(task='cut')
    simulator_env.params['Azmin'] = AZMIN
    simulator_env.params['Azmax'] = AZMAX
    di = int(round(FRAME_SHIFT[0] / Md))
    dj = int(round(FRAME_SHIFT[1] / Md))
    simulator_env.params['obs_crop_i'] = [135 + di, 175 + di]
    simulator_env.params['obs_crop_j'] = [155 + dj, 195 + dj]
    env = gym.make('experiment', kwargs={'simulator_env': simulator_env, 'robot_actions': robot_actions})
    simulator_env.unwrapped.prev_action = np.zeros(4, dtype=np.float32)

    # 実行ごとの保存先: tamura/replay_log/<日時>_<CSVのフォルダ名>/
    save_dir = os.path.join(LOG_ROOT, f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.path.basename(csv_dir)}")
    os.makedirs(save_dir, exist_ok=True)
    shutil.copy(args.csv, os.path.join(save_dir, "simulator_path.csv"))
    for extra in ("simulator_operation.png", "env_params.json", "sim_rollout.npz"):  # env_params.json は compare_sim_real.py が使う
        if os.path.exists(os.path.join(csv_dir, extra)):
            shutil.copy(os.path.join(csv_dir, extra), save_dir)
    summary_path = os.path.join(save_dir, "replay_summary.csv")
    with open(summary_path, 'w', newline='') as f:
        csv.writer(f).writerow(["step", "xs_robot", "ys_robot", "z", "l_c", "sim_cut_volume", "sim_pushed_volume",
                                "sim_phi_final_deg", "executed", "real_removed_volume", "real_pile_x", "real_pile_y"])
    print(f"[replay] 保存先: {save_dir}")

    def measure():
        state = env.unwrapped.update_state()
        obs = simulator_env.state2obstamura(state=state)
        return np.array(state), np.array(obs["terrain"])

    robot_actions.safe_reset()

    if args.reset:
        # 地面をならす → すり切りですくう → (POx+dx, POy+dy) に置く → 測定 (bullenv_wrapper.reset)
        if not args.yes:
            input(f"[replay] env.reset で地面をならし、土砂山を配置します。Enter で開始 ")
        env.reset(options={'pile_position': list(pile_pos)})
        robot_actions.safe_reset()

    pile_offset = (0.0, 0.0)
    if args.pile_offset is not None and not args.no_align:
        pile_offset = (quantize(args.pile_offset[0]), quantize(args.pile_offset[1]))
    real_center = (float('nan'), float('nan'))
    if not args.no_align and args.pile_offset is None and args.no_measure:
        print("[replay] 注意: --no-measure では山を測れないので、位置合わせはしません")

    log = {'step': [], 'action': [], 'path': [], 'path_aligned': [], 'path_robot': [], 'l_c': [], 'time': [],
           'sim_cut_volume': [], 'sim_pushed_volume': [], 'sim_phi_final_deg': [], 'sim_curl_trigger': [],
           'executed': [], 'tip_ground_height': [],
           'state': [], 'terrain': []}
    if not args.no_measure:
        state, terrain = measure()
        log['state'].append(state)
        log['terrain'].append(terrain)
        print(f"[replay] 初期地形 min/max/mean: {terrain.min():.3f}/{terrain.max():.3f}/{terrain.mean():.3f}")
        cx, cy = pile_center(terrain)
        real_center = (cx, cy)
        print(f"[replay] 測った土砂山の重心 sim({cx:+.2f}, {cy:+.2f})")
        save_step_image(os.path.join(save_dir, "step_init.png"),
                        f"initial  pile center ({cx:+.2f}, {cy:+.2f})", terrain)

        if not args.no_align and args.pile_offset is None:
            if cx == cx and ref_cx == ref_cx:
                raw = (cx - ref_cx, cy - ref_cy)
                pile_offset = (quantize(raw[0]), quantize(raw[1]))
                print(f"[replay] 位置合わせ: 実機 ({cx:+.2f}, {cy:+.2f}) - sim ({ref_cx:+.2f}, {ref_cy:+.2f}) "
                      f"= ({raw[0]:+.3f}, {raw[1]:+.3f}) m -> {Md} m に丸めて ({pile_offset[0]:+.2f}, {pile_offset[1]:+.2f}) m "
                      f"だけ全ステップの経路をずらす")
                if math.hypot(*pile_offset) > args.align_max:
                    print(f"[replay] 警告: オフセットが {args.align_max} m より大きいです (山を置き直すほうがよいかもしれません)")
                    if not args.yes and input("   このオフセットで続けますか? [y/N] ").strip().lower() != 'y':
                        raise SystemExit
            else:
                print("[replay] 警告: 重心が求まらないので位置合わせはしません (オフセット 0)")
            n_out = sum(out_of_action_range(plan_step(rows[k], pile_offset)[1]) for k in targets)
            if n_out:
                print(f"[replay] 注意: ずらすと {n_out} ステップの経路が sim の行動範囲の外に出ます "
                      f"(各ステップの表示で確認してください。ロボットの可動範囲に注意)")
        elif target_xy is not None:
            err = math.hypot(cx - target_xy[0], cy - target_xy[1])
            print(f"[replay] 目標 sim({target_xy[0]:+.2f}, {target_xy[1]:+.2f}) とのずれ {err:.2f} m")
            if not err <= PILE_TOL:
                print(f"[replay] 警告: 土砂山が目標から {PILE_TOL} m 以上ずれています")
                if not args.yes and input("   続けますか? [y/N] ").strip().lower() != 'y':
                    raise SystemExit

    for k in targets:
        row = rows[k]
        path, path_aligned, path_robot, l_c, l_c_policy, L = plan_step(row, pile_offset)
        print()
        print_step(k, row, path, path_aligned, path_robot, l_c, l_c_policy, L)

        # めり込み判定 (シミュレータと同じ): 直前に測った地形で、始点の刃先が地表より低ければ掘らない
        cancel, tip_h = False, float('nan')
        if not args.no_cancel_check and log['terrain']:
            cancel, tip_h = check_cancel(log['terrain'][-1], path_aligned, args.cancel_tol)  # 実際に掘る位置で判定
            print(f"   始点の地表高 {tip_h:.3f} / 刃先 z {path[4]:.3f}"
                  + ("  -> めり込みのため掘らない (シミュレータの掘削取り消しと同じ)" if cancel else ""))

        if not args.yes:
            ans = input("   実行しますか? [Enter=実行 / s=スキップ / q=終了] ").strip().lower()
            if ans == 'q':
                break
            if ans == 's':
                continue

        if not cancel:
            # l_c だけ水平に引いてから、半径 SCOOP_RADIUS の 1/4 円弧で PITCH_S -> PITCH_E まで巻き込む
            res = robot_actions.curl_excavation(path=path_robot, l_c=l_c, pitch_s=PITCH_S,
                                                opening_angle_deg=PITCH_E - PITCH_S, curl_R=SCOOP_RADIUS)
            if res is None:
                print("掘削動作に失敗したので終了します")
                break
            robot_actions.safe_reset_shovel()  # 排土 → 待機位置への復帰

        log['executed'].append(not cancel)
        log['tip_ground_height'].append(tip_h)
        log['sim_curl_trigger'].append(row['curl_trigger'])
        log['step'].append(k)
        log['action'].append(row['action'])
        log['path'].append(path)
        log['path_aligned'].append(path_aligned)
        log['path_robot'].append(path_robot)
        log['l_c'].append(l_c)
        log['time'].append(time.time())
        log['sim_cut_volume'].append(row['cut_volume'])
        log['sim_pushed_volume'].append(row['pushed_volume'])
        log['sim_phi_final_deg'].append(row['phi_final_deg'])

        if not args.no_measure:
            if cancel:  # 掘っていないので地形は変わらない (測り直さずに前の地形を使う)
                state, terrain = log['state'][-1].copy(), log['terrain'][-1].copy()
            else:
                time.sleep(args.sleep)
                state, terrain = measure()
            log['state'].append(state)
            log['terrain'].append(terrain)
            removed = (log['terrain'][-2] - terrain).clip(min=0).sum() * Md * Md
            cx, cy = pile_center(terrain)
            print(f"   実機: terrain min/max/mean {terrain.min():.3f}/{terrain.max():.3f}/{terrain.mean():.3f}, "
                  f"減った量(観測窓) {removed:.3f}  (sim cut {row['cut_volume']:.3f})")
            save_step_image(os.path.join(save_dir, f"step_{k:02d}.png"),
                            f"step {k}  real removed {removed:.3f} / sim cut {row['cut_volume']:.3f}, "
                            f"push {row['pushed_volume']:.3f}",
                            log['terrain'][-2], terrain, path_aligned, l_c)
        else:
            removed, cx, cy = float('nan'), float('nan'), float('nan')
        with open(summary_path, 'a', newline='') as f:
            csv.writer(f).writerow([k, f"{path_robot[0]:.3f}", f"{path_robot[2]:.3f}", f"{path[4]:.3f}", f"{l_c:.3f}",
                                    row['cut_volume'], row['pushed_volume'], row['phi_final_deg'], int(not cancel),
                                    f"{removed:.4f}", f"{cx:.3f}", f"{cy:.3f}"])

        # ステップごとに上書き保存 (途中で止まっても残る)
        # terrain/state は [初期, step後, step後, ...] の順
        np.savez(os.path.join(save_dir, "replay_log.npz"), csv_path=args.csv, frame_shift=np.array(FRAME_SHIFT),
                 pile_position=np.array(pile_pos if pile_pos is not None else (np.nan, np.nan)),
                 reset_done=args.reset,
                 pile_offset=np.array(pile_offset), real_pile_center=np.array(real_center),
                 sim_pile_center=np.array((ref_cx, ref_cy) if (not args.no_align and args.pile_offset is None)
                                          else (np.nan, np.nan)),
                 **{key: np.asarray(v) for key, v in log.items()})

    print(f"\n[replay] 終了。保存先: {save_dir}")
