import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.ticker as ticker

import threading

def projection(env):
    fig = plt.figure(figsize=(10.8,19.2))
    plt.tight_layout()
    ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
    plt.pause(0.1)
    thread = threading.Thread(target=update_projection(projection_fig=fig, projection_ax=ax), args=(env, projection_fig, projection_ax))
    thread.start()

def update_projection(env, projection_fig, projection_ax):
    while True:
        projection_fig, projection_ax = show_projection(env, projection_fig, projection_ax, env)
        

def show_projection(self, fig, ax, env):
    state=None
    show=True 
    range_xy= None
    show_area=True 
    cmap='plasma_r' 
    adaptive_cmap=False
    colorbar=None
    view=(45, 90, 0)
    focal_length = "'persp', focal_length=0.2"
    R_range = (-13, 1, -8, 5.2+1)

    ax.clear()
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
        state = self.simulator_env.unwrapped.state


    Tw = self.simulator_env.unwrapped.params['Tw']
    Th = self.simulator_env.unwrapped.params['Th']
    Ft = self.simulator_env.unwrapped.params['Ft']

    if range_xy == None:
        i_min, j_min = self.simulator_env.unwrapped.xy2ij(R_range[0], R_range[2], return_int=True)
        i_max, j_max = self.simulator_env.unwrapped.xy2ij(R_range[1], R_range[3], return_int=True)
    else:
        i_min, j_min = self.simulator_env.unwrapped.xy2ij(-self.simulator_env.unwrapped.params['Fw']-1, -self.simulator_env.unwrapped.params['Fh']-1, return_int=True)
        i_max, j_max = self.simulator_env.unwrapped.xy2ij(1, self.simulator_env.unwrapped.params['Th']+4, return_int=True)
        


    
    aspect_i_min, aspect_i_max = i_min, i_max
    aspect_j_min, aspect_j_max = j_min, j_max

    state = state[j_min:j_max, i_min:i_max]

    # fig = plt.figure(figsize=(10.8,19.2))
    # plt.tight_layout()
    fig.set_facecolor('black')

    
    # ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
    # ax = fig.add_axis((0,
    # 0,1,1), projection='3d', computed_zorder=False)
    ax.set_facecolor('green')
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


    # Set the perspective projection with strong y-axis perspective
    ax.set_proj_type('persp', focal_length=0.35)  # FOV = 157.4 deg
    ax.set_title(focal_length, fontsize=10)

    plt.plot(175,205,marker='.',color = 'red',markersize = 10)
    plt.plot(175,145,marker='.',color = 'pink',markersize = 10)
    plt.plot(115,145,marker='.',color = 'green',markersize = 10)
    plt.plot(115,205,marker='.',color = 'yellow',markersize = 10)
    

    
    if show_area:
        ## 目標範囲のインデックスを計算
        area_i_min, area_j_min = self.simulator_env.unwrapped.xy2ij(-Tw, 0, return_int=True)
        area_i_max, area_j_max = self.simulator_env.unwrapped.xy2ij(0, Th, return_int=True)
        
        ## 目標範囲の描画
        ax.bar3d( area_i_min, area_i_max,  0, area_i_max-area_i_min, area_j_max-area_j_min, 0, facecolor='green', edgecolor='white', linewidth=5, alpha=0)

        aspect_i_min = min(aspect_i_min, area_i_min)
        aspect_i_max = max(aspect_i_max, area_i_max)
        aspect_j_min = min(aspect_j_min, area_j_min)
        aspect_j_max = max(aspect_j_max, area_j_max)

    ax.set_aspect('equal')
    ax.set_box_aspect((self.simulator_env.unwrapped.params['Md']*(aspect_i_max-aspect_i_min), self.simulator_env.unwrapped.params['Md']*(aspect_j_max-aspect_j_min), np.max(state)))


    ax.view_init(elev=view[0], azim=view[1], roll=view[2])

    if colorbar:
        fig.colorbar(surf, ax=ax, label='z [m]', shrink=0.5)
    
    fig.tight_layout()

    if show:
        plt.show()

    return fig, ax

