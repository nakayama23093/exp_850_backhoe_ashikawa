"""
BullEnv 2024 Utils MASTER
created      : 2024/09/21 by Nakayama Tatsuya 
forked from  : nfs/nakayama/inherit/bullenv_2024/bullenv_2024_master_1003/

final update : 2024/10/01 by *

2024/09/21 BullEnv Base から一部関数を分離。

2024/09/22 params['notrh_on_top']を削除。北固定。
2024/09/22 pathのレンダリングを追加。
2024/09/22 レンダリング範囲をパラメータに基づき設定するように。
2024/09/22 show_state_3d関数を追加。

2024/10/01 show_state_3d()のaspect比が正常に設定されない問題を修正。
"""

import numpy as np
import math
import os
import matplotlib
# matplotlib.use('Agg') # GUIなし環境(Docker等)での描画クラッシュを防ぐ
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from copy import deepcopy

from PIL import Image
import cv2

## C++自作ライブラリ
from .cpplib import cip


class Utils():
    def __init__(self, params, **kwargs):
        self.params = params
        self.animation_buffer = []  ## レンダリング用の画像を保存しておくリスト
        self.render_mode = None



    """座標変換関数"""
    def xy2ij(self, x, y, return_int=True, cip_direction=0):
        """
        座標(x, y)をグリッドインデックス(j, i)に変換
        x, y : 変換前座標[m]
        return_int : Trueで整数値を返す
        cip_direction : CIP回転角[deg]
        """
        MOx = self.params['MOx']
        MOy = self.params['MOy']
        Md = self.params['Md']
        
        i = (x + MOx) / Md
        j = (y + MOy) / Md
    
        if cip_direction != 0:
            i, j = self.rotate_ij(i, j, cip_direction)
        
        if return_int:
            return int(i), int(j)  ## int()は切り捨て
        
        return i, j


    def rotate_ij(self, i, j, deg):
        """(i, j)をdeg[deg]回転"""
        Mx = self.params['Mx']
        My = self.params['My']
        Md = self.params['Md']

        rad = math.radians(deg)
        ## di, dj : state中心を原点としたときの座標
        di = i - Mx/Md/2
        dj = j - My/Md/2
        i = di*math.cos(-rad) - dj*math.sin(-rad) + Mx/Md/2
        j = di*math.sin(-rad) + dj*math.cos(-rad) + My/Md/2

        return i, j



    """レンダリング関数"""
    def render(self):
        V_length = self.params['R_length']
        if len(self.animation_buffer) != 0:
            duration = int(V_length/len(self.animation_buffer)*1e3)
            self.save_animation(path='./.render_temp.gif', video_length=None)
            cap = cv2.VideoCapture('./.render_temp.gif')
            
            while(cap.isOpened()):
                # Naming a window 
                cv2.namedWindow("BullEnv Render", cv2.WINDOW_NORMAL) 
                # Using resizeWindow() 
                cv2.resizeWindow("BullEnv Render", 640, 480)
                ret, frame = cap.read() 
                if ret:
                    cv2.imshow("BullEnv Render", frame)
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if (cv2.waitKey(duration) & 0xFF==ord('q')) or cv2.getWindowProperty('BullEnv Render', cv2.WND_PROP_VISIBLE)<=0:
                    break

            cap.release()
            cv2.destroyAllWindows()
        else:
            print("[BullEnv Utils] No animation buffer. Please set 'render_mode' except 'off'.")


    def save_animation(self, path, video_length, save_frames=False, image_list=None):
        if video_length==None:
            V_length = len(self.animation_buffer) * 100 * 1e-3
        elif video_length==-1:
            V_length = self.params['R_length']
        else:
            V_length = video_length

        if len(self.animation_buffer) != 0:
            print(f"[BullEnv Utils] Saving animation to {path}.")
            buffer = deepcopy(self.animation_buffer)
            duration = V_length/len(self.animation_buffer)*1e3
            if video_length != None:
                buffer=buffer[::max(int(100/duration), 1)]
                duration = max(100, duration)
            buffer[0].save(path, save_all=True, 
                        append_images=buffer[1:], optimize=False, duration=duration, loop=0)
            
            # --- フレーム画像の保存処理を追加 ---
            if save_frames and image_list is not None:
                # GIFのファイル名から拡張子を除いた部分をディレクトリ名にする
                frame_save_dir = os.path.splitext(path)[0]
                os.makedirs(frame_save_dir, exist_ok=True)
                print(f"[BullEnv Utils] Saving frames to {frame_save_dir}/")
                for i, frame_img in enumerate(image_list):
                    frame_path = os.path.join(frame_save_dir, f"frame_{i:04d}.png")
                    frame_img.save(frame_path)
            elif save_frames:
                print("[BullEnv Utils] Warning: 'save_frames' is True, but 'image_list' was not provided.")

            del buffer
        else:
            print("[BullEnv Utils] No animation buffer. Please set 'render_mode' except 'off'.")


    def show_state_in_step(self, _state, cip_direction, blade_position, information={}):
        """
        push関数内でのstate表示。
        """
        
        ## stateの逆cip
        animation_state = cip.cip(_state, -cip_direction)

        ## ブレード四隅の座標を計算
        i_min, i_max = blade_position['i_min'], blade_position['i_max']
        j_min, j = blade_position['j_min'], blade_position['j']

        _LB = list(self.rotate_ij(i_min, j_min, deg=-cip_direction))
        _RB = list(self.rotate_ij(i_max, j_min, deg=-cip_direction))
        _RT = list(self.rotate_ij(i_max, j, deg=-cip_direction))
        _LT = list(self.rotate_ij(i_min, j, deg=-cip_direction))
        blade_position = [_LB, _RB, _RT, _LT]

        information['blade_position'] = blade_position
        
        if self.render_mode == 'realtime':
            self.show_state(state=animation_state, reverse=True, show=True, information=information)
        else:
            self.show_state(state=animation_state, reverse=True, show=False, information=information)


    def show_state(self, state, reverse=True, show=True, wait=False, information={}, buffer=True, return_img=False):
        """stateを表示"""
        cmap = self.params['R_sediment_cmap']
        
        # --- 描画ロジックの修正 ---
        # 1. 最初に図をクリア
        plt.clf()
        ax = plt.gca()
        plt.gcf().canvas.manager.set_window_title(f"BullEnv - {self.render_mode} render")
        # 2. 地形を描画
        im = plt.imshow(state, cmap=cmap, vmin=0, vmax=2)
        
        # カラーバーを追加
        # plt.colorbar(im, ax=ax, label='Height [m]', shrink=0.8)

        # --- 軸ラベルと目盛りの変更 ---
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")

        Md = self.params['Md']
        MOx = self.params['MOx']
        MOy = self.params['MOy']

        # インデックス(i, j)をメートル(x, y)に変換して表示するフォーマッター
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x * Md - MOx:.0f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{y * Md - MOy:.0f}"))
        # ---------------------------
        
        ## 描画範囲の決定
        range_xy = self.params['R_range']
        
        # if range_xy == []:
        #     pass
        # else:
        #     if None in range_xy:
        #         ## レンダリング範囲の自動調整
            
        #         ilim_min,jlim_min = 0,0
        #         ilim_max,jlim_max = state.shape[1],state.shape[0]

        #     plt.xlim(ilim_min, ilim_max)
        #     plt.ylim(jlim_max, jlim_min)
        if range_xy and len(range_xy) == 4 and None not in range_xy:
            # メートル単位の範囲 [x_min, x_max, y_min, y_max] をグリッド座標に変換
            x_min, x_max, y_min, y_max = range_xy
            i_min, j_min = self.xy2ij(x_min, y_min, return_int=True)
            i_max, j_max = self.xy2ij(x_max, y_max, return_int=True)
            
            # xlimとylimを設定
            plt.xlim(i_min, i_max)
            plt.ylim(j_max, j_min) # y軸は下が大きい値なのでj_max, j_minの順
        elif range_xy == []:
            # 空リストの場合は何もしない (matplotlibの自動調整に任せる)
            pass

        # 3. 地形の上にパスやバケットなどの要素を描画
        ## 目標範囲の描画
        if self.params['R_show_area']:
            if 'area_position' not in information:
                Tw = self.params['Tw']
                Th = self.params['Th']
                ## 目標範囲のインデックスを計算
                area_i_min, area_j_min = self.xy2ij(-Tw, 0, return_int=True)
                area_i_max, area_j_max = self.xy2ij(0, Th, return_int=True)
                information['area_position'] = [[area_i_min, area_j_min], [area_i_max, area_j_min], 
                                                [area_i_max, area_j_max], [area_i_min, area_j_max]]

            patch = plt.Polygon(information['area_position'], closed=True, 
                                fill=False, edgecolor='green', linewidth=0.5)
            plt.gca().add_patch(patch)

        ## pathの描画
        if 'paths_ij_history' in information and self.params['R_show_path']:
            for k in range(len(information['paths_ij_history'])):
                paths = information['paths_ij_history'][k]
                for path in paths:
                    plt.plot([path[0][0], path[1][0]], [path[0][1], path[1][1]], linewidth=1, alpha=0.4)

        ## ブレードの描画
        if 'blade_position' in information and self.params['R_show_blade']:
            patch = plt.Polygon(information['blade_position'], closed=True, fill=False, edgecolor='green')
            plt.gca().add_patch(patch)

        if reverse:
            plt.gca().invert_yaxis()

        if show:
            if wait:
                plt.show()
            else:
                plt.pause(0.01)
        
        if buffer:
            ## アニメーションの保存やrenderのためにfigureを保存しておく
            plt.gcf().canvas.draw()
            img = Image.frombytes("RGB", (plt.gcf().canvas.get_width_height()), plt.gcf().canvas.tostring_rgb(), "raw")
            self.animation_buffer.append(img)
        
        if return_img:
            return img
        else:
            return plt.gcf(), plt.gca()



    def show_state_3d(self, state, show, range_xy, show_area, cmap, adaptive_cmap, colorbar, view):
        """stateを3D表示（デバッグ用）"""
        
        Tw = self.params['Tw']
        Th = self.params['Th']
        Ft = self.params['Ft']

        if range_xy == None:
            i_min, j_min = self.xy2ij(-self.params['Fw']-1, -self.params['Fh']-1, return_int=True)
            i_max, j_max = self.xy2ij(1, self.params['Th']+4, return_int=True)
        else:
            i_min, j_min = self.xy2ij(range_xy[0], range_xy[2], return_int=True)
            i_max, j_max = self.xy2ij(range_xy[1], range_xy[3], return_int=True)

        state = state[j_min:j_max, i_min:i_max]
        
        Md = self.params['Md']
        MOx = self.params['MOx']
        MOy = self.params['MOy']

        # メートル単位の座標配列を作成
        x_range = np.arange(i_min, i_max) * Md - MOx
        y_range = np.arange(j_min, j_max) * Md - MOy
        
        aspect_x_min, aspect_x_max = x_range.min(), x_range.max()
        aspect_y_min, aspect_y_max = y_range.min(), y_range.max()

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d', computed_zorder=False)

        X, Y = np.meshgrid(x_range, y_range)

        # Plot the surface.
        if adaptive_cmap:
            vmin, vmax = np.min(state), np.max(state)
        else:
            vmin, vmax = 0, 2.2

        surf = ax.plot_surface(
            X, Y, state, cmap=cmap,
            linewidth=0.5,
            antialiased=True, 
            alpha=0.9,
            vmin=vmin,
            vmax=vmax,
            edgecolor="gray"
            )

        ax.set_xlabel("x [m]", labelpad=10)
        ax.set_ylabel("y [m]", labelpad=10)
        ax.set_zlabel("z [m]", labelpad=10)
        ax.set_zticks(np.arange(0, int(np.max(state))+1, 1))
        
        if show_area:
            ## 目標範囲の描画 (メートル座標で指定)
            # x: [-Tw, 0], y: [0, Th]
            ax.bar3d(-Tw, 0, 0, Tw, Th, Ft, facecolor='green', edgecolor='forestgreen', linewidth=0.6, alpha=0)

            aspect_x_min = min(aspect_x_min, -Tw)
            aspect_x_max = max(aspect_x_max, 0)
            aspect_y_min = min(aspect_y_min, 0)
            aspect_y_max = max(aspect_y_max, Th)

        ax.set_aspect('equalxz')
        ax.set_box_aspect((aspect_x_max - aspect_x_min, aspect_y_max - aspect_y_min, np.max(state)))


        ax.view_init(elev=view[0], azim=view[1], roll=view[2])

        if colorbar:
            fig.colorbar(surf, ax=ax, label='z [m]', shrink=0.5)
        
        fig.tight_layout()

        if show:
            plt.show()

        return fig, ax