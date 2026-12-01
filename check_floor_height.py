# 床面の高さ (Z オフセット) を確認するスクリプト
# 砂山を置かず、床を平らにならした状態で実行する。xArm には接続しない。
#
#   python check_floor_height.py                 # 1回測定して表示
#   python check_floor_height.py --repeat 5      # 5回測定してばらつきも確認
#   python check_floor_height.py --save floor    # floor.npz / floor.png に保存
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from common.astra2_functions import Astra2Functions
from bullenvs.hoeenv_exp_taniguchi.bullenv_config import Config

# val_grpo_push.py と同じ観測窓を使う (FRAME_SHIFT を変えたらここも合わせる)
FRAME_SHIFT = (0.0, -1.0)
Md = 0.2

# bullenv_wrapper.py の measure 範囲と同じ
MEASURE_XMIN, MEASURE_XMAX = -14, 5
MEASURE_YMIN, MEASURE_YMAX = -10, 10


def obs_window_in_dem(simulator_env):
    """観測窓 (obs_crop_i/j) を DEM 配列上のインデックス範囲に変換 (bullenv_wrapper.state_override と同じ対応)"""
    i0, j0 = simulator_env.unwrapped.xy2ij(MEASURE_XMIN, MEASURE_YMIN)
    ci = simulator_env.params['obs_crop_i']
    cj = simulator_env.params['obs_crop_j']
    return (ci[0] - i0, ci[1] - i0), (cj[0] - j0, cj[1] - j0)


def fit_plane(z):
    """z = a*i + b*j + c を最小二乗で当てはめ、傾き a, b [高さ/セル] と残差を返す"""
    rows, cols = np.indices(z.shape)
    A = np.column_stack([cols.ravel(), rows.ravel(), np.ones(z.size)])
    coef, *_ = np.linalg.lstsq(A, z.ravel(), rcond=None)
    resid = z.ravel() - A @ coef
    return coef, resid.reshape(z.shape)


def stats(name, z):
    print(f"  {name:<10} median={np.median(z):+.4f}  mean={z.mean():+.4f}  std={z.std():.4f}  "
          f"min={z.min():+.4f}  max={z.max():+.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeat', type=int, default=1, help='測定回数')
    parser.add_argument('--shutter', type=float, default=3.0, help='1回あたりの測定時間 [s]')
    parser.add_argument('--tol', type=float, default=0.05, help='床とみなす許容ずれ (DEM単位)')
    parser.add_argument('--save', type=str, default=None, help='保存ファイル名 (拡張子なし)')
    args = parser.parse_args()

    sensor = Astra2Functions()
    offset_z = sensor.csvconfig.get_param("astra2_offset_Z")

    simulator_env = Config(task='cut')
    di = int(round(FRAME_SHIFT[0] / Md))
    dj = int(round(FRAME_SHIFT[1] / Md))
    simulator_env.params['obs_crop_i'] = [135 + di, 175 + di]
    simulator_env.params['obs_crop_j'] = [155 + dj, 195 + dj]
    (wi0, wi1), (wj0, wj1) = obs_window_in_dem(simulator_env)

    dems = []
    for k in range(args.repeat):
        dem = sensor.measure_sand_astra2(Md, MEASURE_XMIN, MEASURE_XMAX, MEASURE_YMIN, MEASURE_YMAX,
                                         shutter_speed=args.shutter, close_pipeline=(k == args.repeat - 1))
        dems.append(dem)
        print(f"[{k+1}/{args.repeat}] 観測窓 median={np.median(dem[wj0:wj1, wi0:wi1]):+.4f}")
    dems = np.array(dems)
    dem = dems.mean(axis=0)
    win = dem[wj0:wj1, wi0:wi1]

    print("\n===== 床面の高さ =====")
    print(f"現在の astra2_offset_Z = {offset_z}")
    print(f"DEM 全体: {dem.shape}, 観測窓: i[{wi0}:{wi1}] j[{wj0}:{wj1}] -> {win.shape}")
    stats("DEM全体", dem)
    stats("観測窓", win)
    if args.repeat > 1:
        print(f"  測定ごとのばらつき (観測窓, セルごとの std の平均) = {dems[:, wj0:wj1, wi0:wi1].std(axis=0).mean():.4f}")

    (a, b, c), resid = fit_plane(win)
    print(f"\n観測窓の平面当てはめ: 傾き x方向 {a / Md:+.4f}/m, y方向 {b / Md:+.4f}/m "
          f"(窓の端から端で x {a * win.shape[1]:+.3f}, y {b * win.shape[0]:+.3f})")
    print(f"平面からの残差 std = {resid.std():.4f}  (うねり・ノイズ)")

    bias = float(np.median(win))
    print("\n===== 判定 =====")
    if abs(bias) <= args.tol:
        print(f"OK: 床の高さのずれ {bias:+.4f} は許容範囲 (±{args.tol}) 内")
    else:
        print(f"NG: 床が {bias:+.4f} ずれている -> astra2_offset_Z を {offset_z} から "
              f"{offset_z - bias:.4f} に変更 (csv_config/experiment_parameters.csv)")
    tilt = max(abs(a * win.shape[1]), abs(b * win.shape[0]))
    if tilt > args.tol or resid.std() > args.tol:
        print("NG: 窓内で傾き/うねりが大きい -> 床をならして save_offset_array() を取り直す "
              "(改善しなければ position_calibration())")

    if args.save:
        np.savez(f"{args.save}.npz", dem=dem, dems=dems, window=win,
                 window_idx=np.array([wi0, wi1, wj0, wj1]), astra2_offset_Z=offset_z)
        print(f"保存: {args.save}.npz")

    # 図: DEM全体 (観測窓を枠で表示) / 観測窓 / 高さヒストグラム
    lim = max(args.tol * 2, np.percentile(np.abs(win), 99))
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    im0 = ax[0].imshow(dem, cmap='coolwarm', vmin=-lim, vmax=lim, origin='lower')
    ax[0].add_patch(Rectangle((wi0 - 0.5, wj0 - 0.5), wi1 - wi0, wj1 - wj0, fill=False, ec='k', lw=2))
    ax[0].set_title("DEM (whole) / box = obs window")
    fig.colorbar(im0, ax=ax[0])
    im1 = ax[1].imshow(win, cmap='coolwarm', vmin=-lim, vmax=lim, origin='lower')
    ax[1].set_title(f"obs window  median={bias:+.3f}")
    fig.colorbar(im1, ax=ax[1])
    ax[2].hist(win.ravel(), bins=50)
    ax[2].axvline(0, color='k', ls='--')
    ax[2].axvline(bias, color='r')
    ax[2].set_title("height histogram (obs window)")
    plt.tight_layout()
    if args.save:
        plt.savefig(f"{args.save}.png", dpi=120)
    plt.show()
