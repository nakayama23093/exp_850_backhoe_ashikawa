import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import Axes3D
import math


if __name__ == '__main__':
    csvpath = './dem.csv'
    
    dem_grid = 0.2
    xmin = -13
    xmax = 1
    ymin = -1
    ymax = 6.2

    axmin = -12
    axmax = 0
    aymin = 0
    aymax = 5.2

    mound_height = 0.4


    # Load the data
    with open(csvpath, 'r') as f:
        reader = csv.reader(f)
        data = list(reader)
    dem = np.array(data, dtype=np.float32)
    print("loaded dem data: ", dem.shape, csvpath)
    
    def calc_mean(dem, imin, imax, jmin, jmax):
        mean_pool = []
        for j in range(jmin, jmax):
            for i in range(imin, imax):
                #print(dem[j, i])
                mean_pool.append(dem[j, i])
        mean_pool = sorted(mean_pool)
        cut_range = 0.4  # *100%の外れ値をカット
        return np.mean(mean_pool[math.floor(len(mean_pool)*cut_range):math.floor(len(mean_pool)*(1-cut_range))])
    

    # オフセット処理
    ground_level = calc_mean(dem, 0, 70, 35, 36)
    dem = dem - ground_level
    np.savetxt(fname=f'dem_offset-{ground_level:.03f}.csv', X=dem, delimiter=',')
    print("ground level: ", ground_level)

    
    #area loop
    irange = range(math.floor((axmin-xmin)/dem_grid), math.floor((axmax-xmin)/dem_grid))
    jrange = range(math.floor((aymin-ymin)/dem_grid), math.floor((aymax-ymin)/dem_grid))

    fr_len = []
    for j in jrange:
        for i in irange:
            if dem[j, i] > 0:
                fr_len.append(min(dem[j, i], mound_height)/mound_height)
                #print("filling rate: ", min(dem[j, i], mound_height)/mound_height)
            else:
                fr_len.append(0)
    filling_rate = np.mean(fr_len)
    print("filling rate: ", filling_rate)


    # ヒートマップを作成
    fig, ax = plt.subplots(nrows=1, ncols=1) # 図の設定
    heatmap = ax.imshow(dem, cmap="Oranges") # ヒートマップ

    ax.set_aspect('equal')
    #ax.invert_yaxis()  # y軸を反転

    ax.set_xticks(np.arange(0, dem.shape[1]+0.01, 2/dem_grid), np.arange(xmin, xmax+0.01, 2))  # x軸目盛のラベル
    ax.set_yticks(np.arange(0, dem.shape[0]+0.01, 2/dem_grid), np.arange(ymin, ymax+0.01, 2))  # y軸目盛のラベル

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    fig.colorbar(heatmap, ax=ax, label='z [m]', shrink=0.5)

    # マウンドの描画
    area = patches.Rectangle(
        xy=((axmin-xmin)/dem_grid, (aymin-ymin)/dem_grid), 
        width=(axmax-axmin)/dem_grid, 
        height=(aymax-aymin)/dem_grid,
        ec='forestgreen', 
        fill=False, 
        alpha=1)
    ax.add_patch(area)
    plt.pause(0.01)
    plt.savefig(f'dem_cmap_{filling_rate:.05f}.jpeg', dpi=400)


fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

X = np.arange(xmin, xmax, dem_grid)
Y = np.arange(ymin, ymax, dem_grid)
X, Y = np.meshgrid(X, Y)

# Plot the surface.
surf = ax.plot_surface(X, Y, dem, cmap="Oranges",
                       linewidth=0,
                       antialiased=True, 
                       alpha=0.7)

ax.set_xlabel("x [m]", labelpad=10)
ax.set_ylabel("y [m]", labelpad=10)
ax.set_zlabel("z [m]")
ax.set_zticks(np.arange(0, np.max(dem)+0.01, 0.2))
ax.set_aspect('equalxy')
ax.set_box_aspect((xmax-xmin,ymax-ymin,np.max(dem)-np.min(dem)*50))

ax.bar3d( axmin, aymin,  0, axmax-axmin, aymax-aymin, mound_height, facecolor='green', edgecolor='forestgreen', linewidth=0.6, alpha=0)

ax.view_init(elev=30, azim=40, roll=0)

fig.colorbar(surf, ax=ax, label='z [m]', shrink=0.5)

plt.savefig(f'dem_surf_{filling_rate:.05f}.jpeg', dpi=400)

plt.pause(0.01)
plt.show()


