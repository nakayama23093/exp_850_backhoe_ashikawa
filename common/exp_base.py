import os
import sys
import time
#import pandas as pd
import numpy as np
import open3d as o3d
import socket
import math
import pickle
import datetime
import pytz
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from decimal import Decimal, ROUND_HALF_UP

import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), '../../..'))

from common.csv_config import CsvConfig
from common.controller_functions import ControllerFunctions

try:
    import estimate_heights
except:
    print("[ExpBase2] WARNING could not import estimate_heights. ")


class ExpBase2:
    """
    多数のクラスに継承されることを想定。
    パラメータと単純入出力の関数をまとめたクラス。
    init時以外で内部値を保存し共有は必要な用途ではCsvConfigを使う。
    """

    def __init__(self):

        """======================================================="""
        """関数の定義"""
        self.HOST = '192.168.1.216'
        self.csvconfig = CsvConfig(csvpath = r"./csv_config/experiment_parameters.csv")

        """======================================================="""
        """座標変換パラメータ"""

        """xarm座標系はXYZ(大文字，単位はmm)，
        シミュレータ座標系はxyz(小文字，単位はm)で表す。"""
    
        self.mound_height = 0.4 #撒き出し厚さ[m]
        self.blade_width = 4.5  #ブレードの幅[m]
        self.big_blade_width = 8  #リセット用デカブレードの幅[m]

        ## シミュレーション座標系原点座標[mm]
        self.X_origin = 588 #500
        self.Y_origin = -100 #120
        self.Z_origin = 115+30

        ## 実験/シミュレーション スケール
        # self.scale = 1/50 #scale for bulldozer
        self.scale = 1/36.8
        self.motion_scale = 1/50  ## ブルドーザ環境の動作をそのまま使用するため
        
        ## xarmヘッドを原点としたときのブレード先端の座標[mm]
        self.blade_X_offset = 0
        self.blade_Y_offset = 0
        self.blade_Z_offset = -213

        self.big_blade_X_offset = 0
        self.big_blade_Y_offset = 0
        self.big_blade_Z_offset = -183

        self.blade_tick = 5 ##[mm]
        self.big_blade_tick = 3 ##[mm]

        ## xarmヘッドを原点としたときのレーザーセンサーカメラ中心の座標[mm]
        self.sensor_X_offset = -34.3 + 0.4*(10**3)*self.scale
        self.sensor_Y_offset = -81.0 + 4
        self.sensor_Z_offset = -38 + (0.065 * (10**3) * self.scale)

        ## レーザーセンサーカメラから測定原点までの距離[mm]
        self.sensor_Z_dist = 100

        ## xarmヘッドを原点としたときのrealsense原点の座標[mm]
        self.realsense_X_offset = 73
        self.realsense_Y_offset = 4
        self.realsense_Z_offset = -22.9

        ## xarmヘッドを原点としたときの漏斗先端の座標[mm]
        self.funnel_X_offset = +98
        self.funnel_Y_offset = -32
        self.funnel_Z_offset = -73

        ## xarmヘッドを原点としたバケットの先端座標
        self.bucket_blade_X_offset = -25.0
        self.bucket_blade_Y_offset = 0
        # self.bucket_blade_Z_offset = -155.63
        self.bucket_blade_Z_offset = -157.0


        ## xarmヘッドを原点としたバケット手首の座標
        self.bucket_wrist_X_offset = 0
        self.bucket_wrist_Y_offset = 0
        # self.bucket_wrist_Z_offset = -120.63
        self.bucket_wrist_Z_offset = -122.0

        # self.bucket_wrist_Z_offset = -117.63

        """======================================================="""
        """レーザー & realsenseの測定用"""

        self.voxel_size = 1  ## voxel grid filter のサイズ[mm] 
        self.SCAN_WIDTH = 17 ## xarm環境におけるレーザスキャンの幅[mm]
        self.scan_width = self.SCAN_WIDTH / (1000 * self.scale) ## シミュレーション座標系におけるレーザスキャンの幅[mm]
        self.dem_grid = 0.2 ## demのグリッドサイズ[m]
        self.point_cloud_fig, self.point_cloud_ax = None, None

        """======================================================="""
        """ログ保存用"""

        now = datetime.datetime.now(pytz.timezone('Asia/Tokyo'))
        date = "{:04}_{:02}{:02}_{:02}{:02}".format(now.year, now.month, now.day, now.hour, now.minute)
        self.save_dir = f'log/{date}/'
        self.log_text = []


    """======================================================="""
    """座標変換に使用する関数"""

    def corrd_xyz2XYZ(self, x, y, z):
        """
        シミュレーション座標系からxarm座標系に変換する
        """
        X = self.X_origin + y*1000*self.scale 
        Y = self.Y_origin - x*1000*self.scale
        Z = self.Z_origin + z*1000*self.scale
        return X, Y, Z
    
    def corrd_XYZ2xyz(self, X, Y, Z):
        """
        実験座標系からシミュレーション座標系に変換する
        """
        x = (Y - self.Y_origin) / (1000 * self.scale)
        y = (-X + self.X_origin) / (1000 * self.scale)
        z = (Z - self.Z_origin) / (1000 * self.scale)
        return x, y, z
    
    def corrd_xyz2XYZ_old(self, x, y, z):
        """
        bull環境の動作を使用するための処理。wipeなどはこれを使用
        """
        X = self.X_origin + y*1000*self.motion_scale 
        Y = self.Y_origin - x*1000*self.motion_scale
        Z = self.Z_origin + z*1000*self.motion_scale
        return X, Y, Z
    
    def corrd_XYZ2xyz_old(self, X, Y, Z):
        """
        bull環境の動作を使用するための処理。wipeなどはこれを使用
        """
        x = (Y - self.Y_origin) / (1000 * self.motion_scale)
        y = (-X + self.X_origin) / (1000 * self.motion_scale)
        z = (Z - self.Z_origin) / (1000 * self.motion_scale)
        return x, y, z

    def corrd_blade2headXYZ(self, blade_X, blade_Y, blade_Z):
        """
        ブレード先端座標 -> そのときのヘッド座標
        """
        hX = blade_X - self.blade_X_offset
        hY = blade_Y - self.blade_Y_offset
        hZ = blade_Z - self.blade_Z_offset
        return hX, hY, hZ
    
    def corrd_headXYZ2blade(self, hX, hY, hZ):
        """
        ヘッド座標 -> そのときのブレード先端座標
        """
        blade_X = hX + self.blade_X_offset
        blade_Y = hY + self.blade_Y_offset
        blade_Z = hZ + self.blade_Z_offset
        return blade_X, blade_Y, blade_Z
    
    def corrd_headXYZ2bucket(self, hX, hY, hZ):
        """
        ヘッド座標 -> そのときのバケット先端座標
        """
        bucket_tip_X = hX + self.bucket_blade_X_offset
        bucket_tip_Y = hY + self.bucket_blade_Y_offset
        bucket_tip_Z = hZ + self.bucket_blade_Z_offset
        return bucket_tip_X, bucket_tip_Y, bucket_tip_Z
        
    def corrd_big_blade2headXYZ(self, big_blade_X, big_blade_Y, big_blade_Z):
        """
        デカブレード先端座標 -> そのときのヘッド座標
        """
        hX = big_blade_X - self.big_blade_X_offset
        hY = big_blade_Y - self.big_blade_Y_offset
        hZ = big_blade_Z - self.big_blade_Z_offset
        return hX, hY, hZ
    
    def corrd_headXYZ2big_blade(self, hX, hY, hZ):
        """
        ヘッド座標 -> そのときのデカブレード先端座標
        """
        big_blade_X = hX + self.big_blade_X_offset
        big_blade_Y = hY + self.big_blade_Y_offset
        big_blade_Z = hZ + self.big_blade_Z_offset
        return big_blade_X, big_blade_Y, big_blade_Z

    def corrd_sensor2XYZ(self, sensor_dx, sensor_dy, hX, hY, hZ):
        """
        センサデータ -> xarm座標系に変換する
        """
        X = hX + self.sensor_X_offset
        Y = hY + self.sensor_Y_offset + sensor_dx
        Z = hZ + self.sensor_Z_offset - self.sensor_Z_dist + sensor_dy
        return X, Y, Z

    def corrd_sendor2headXYZ(self, sensor_OX, sensor_OY, sensor_OZ):
        """
        任意のレーザーセンサー原点座標 -> そのときのヘッド座標
        """
        hX = sensor_OX - self.sensor_X_offset
        hY = sensor_OY - self.sensor_Y_offset
        hZ = sensor_OZ - self.sensor_Z_offset + self.sensor_Z_dist
        return hX, hY, hZ
    
    def corrd_realsense2headXYZ(self, realsense_X, realsense_Y, realsense_Z):
        """
        任意のrealsense原点座標 -> そのときのヘッド座標
        """
        RX = realsense_X - self.realsense_X_offset
        RY = realsense_Y - self.realsense_Y_offset
        RZ = realsense_Z - self.realsense_Z_offset
        return RX, RY, RZ

    def corrd_funnel2headXYZ(self, funnel_X, funnel_Y, funnel_Z):
        """
        任意の漏斗座標 -> そのときのヘッド座標
        """
        hX = funnel_X - self.funnel_X_offset
        hY = funnel_Y - self.funnel_Y_offset
        hZ = funnel_Z - self.funnel_Z_offset
        return hX, hY, hZ
    
    def corrd_bucket2headXYZ(self, bucket_X, bucket_Y, bucket_Z):
        """
        任意のバケット座標からヘッド座標
        """
        hX = bucket_X - self.bucket_blade_X_offset
        hY = bucket_Y - self.bucket_blade_Y_offset
        hZ = bucket_Z - self.bucket_blade_Z_offset
        return hX, hY, hZ

    def corrd_bucket2wristxyz(self, current_pitch, angle):
        """
        バケット手首から先端のオフセットを計算
        """
        theta = np.deg2rad(current_pitch)
        phi = np.deg2rad(angle)

        #掘削平面オフセット
        dX = -self.bucket_blade_X_offset * np.cos(theta)- (self.bucket_blade_Z_offset - self.bucket_wrist_Z_offset) * np.sin(theta)
        dY = 0
        dZ = self.bucket_blade_X_offset * np.sin(theta)-(self.bucket_blade_Z_offset - self.bucket_wrist_Z_offset) * np.cos(theta)
        
        #進行方向（ヨー）のオフセット
        dX = dX * np.cos(phi)
        dY = dX *np.sin(phi)
        dZ = dZ

        # print(dZ)

        dx = dY/self.scale/1000
        dy = dX/self.scale/1000
        dz = dZ/self.scale/1000

        return dx, dy ,dz
    
    def enable_bucket_blade_tcp(self):
        """
        バケットの先端座標を基準に動かすためにTCPをセット
        """
        bucket_tcp_X = self.bucket_blade_X_offset
        bucket_tcp_Y = self.bucket_blade_Y_offset
        bucket_tcp_Z = -(self.bucket_blade_Z_offset)

        self.arm_api.set_tcp_offset([bucket_tcp_X, bucket_tcp_Y, bucket_tcp_Z, 0, 0, 0])
        self.arm_api.set_state(0)
        time.sleep(0.5)
    
    def enable_bucket_wrist_tcp(self):
        """
        バケットの手首を基準に動かすためにTCPをセット
        """
        bucket_tcp_X = self.bucket_wrist_X_offset
        bucket_tcp_Y = self.bucket_wrist_Y_offset
        bucket_tcp_Z = -(self.bucket_wrist_Z_offset)

        self.arm_api.set_tcp_offset([bucket_tcp_X, bucket_tcp_Y, bucket_tcp_Z, 0, 0, 0])
        self.arm_api.set_state(0)
        time.sleep(0.5)

    def disable_bucket_tcp(self):
        """
        バケットのTCPを解除
        """
        self.arm_api.set_tcp_offset([0, 0, 0, 0, 0, 0])
        self.arm_api.set_state(0)
        time.sleep(0.5)
    
    """============================================================="""
    """realseanseによる測定のために使用する関数"""

        

    """============================================================="""
    """demの作成に使用する関数"""

    def make_dem(self, raw_x, raw_y, raw_z, xmin, xmax, ymin, ymax):
        """
        点群データからDEMを作成する
        点群データのx方向(=Y方向)の間隔がDEMのグリッドサイズに対して半分以下に小さいことを想定。.
        """

        print("estimazing heights...")
        start_time = time.time()
        estimated_Z = self.estimate_z(x, y, z, X_targets, Y_targets, k=4)
        print("estimizing completed!")
        print(f"点の数(X × Y): {len(np.arange(start_X, Xmax, DEM_GRID))} × {len(np.arange(start_Y, Ymax, DEM_GRID))} = {len(X_targets)}")
        print(f"\nelapsed time: {time.time() - start_time} sec")

        #demを作成
        X_length = len(np.arange(start_X, Xmax, DEM_GRID))
        DEM = self.process_array(estimated_Z, X_length)
        DEM = np.array(DEM)

        #demを保存
        self.save_mat('dem.csv', DEM)
        self.save_pkl('dem.pkl', X_targets, Y_targets, estimated_Z)
        self.show_state_2d(DEM, xmin, xmax, ymin, ymax, )

        return DEM


    def _make_dem_fast(self, raw_x, raw_y, raw_z, xmin, xmax, ymin, ymax):
        """
        点群データからDEMを作成する
        点群データのx方向の間隔がDEMのグリッドサイズに対して半分以下に小さいことを想定。
        """

        print("estimazing heights...")
        start = time.time()

        #各グリッドの座標を計算
        pool = np.array([[[xmin+i*self.dem_grid, ymin+k*self.dem_grid] for i  in range(int(Decimal(str((xmax-xmin)/self.dem_grid)).quantize(Decimal('0'), ROUND_HALF_UP)))] for k in range(int(Decimal(str((ymax-ymin)/self.dem_grid)).quantize(Decimal('0'), ROUND_HALF_UP)))])
        dem = np.zeros((pool.shape[0], pool.shape[1]))

        #点群をシミュレーション座標に変換
        points = []
        for p in range(len(raw_x)):
            X = raw_x[p]
            Y = raw_y[p]
            Z = raw_z[p]
            x, y, z = self.corrd_XYZ2xyz(X, Y, Z)
            points.append([x, y, z])
        points = np.array(points)
        points = points[np.argsort(points[:, 0])]    #x座標でソート
        
        #近傍4点を探索
        for yi in tqdm.tqdm(range(len(pool))):      
            xidx_min = 0
            ty = pool[yi][0][1]
            dy = [(points[i][1] - ty) for i in range(len(points))]

            for xi in range(len(pool[0])):
                tx = pool[yi][xi][0]

                #4つの象限に分けてそれぞれの最も近い点を記録
                point_pp = None
                dist_pp2 = 1000000
                point_pm = None
                dist_pm2 = 1000000
                point_mm = None
                dist_mm2 = 1000000
                point_mp = None
                dist_mp2 = 1000000

                xidx = xidx_min  #しゃくとり法 探索開始index
                cnt = 0
                while True:
                    cnt += 1
                    p = points[xidx]
                    dx = (p[0] - tx)

                    if dx > 0.5*self.dem_grid:  #しゃくとり法 探索終了条件
                        xidx_min = xidx
                        break

                    dist2 = dx**2 + (dy[xidx])**2

                    if dx >= 0 and dy[xidx] >= 0:
                        if dist2 < dist_pp2:
                            dist_pp2 = dist2
                            point_pp = p
                    elif dx >= 0 and dy[xidx] < 0:
                        if dist2 < dist_pm2:
                            dist_pm2 = dist2
                            point_pm = p
                    elif dx < 0 and dy[xidx] < 0:
                        if dist2 < dist_mm2:
                            dist_mm2 = dist2
                            point_mm = p
                    elif dx < 0 and dy[xidx] >= 0:
                        if dist2 < dist_mp2:
                            dist_mp2 = dist2
                            point_mp = p

                    xidx += 1
                    if xidx == points.shape[0]:
                        break
                
                #４点から重み付き平均で高さを推定
                bunshi = 0
                bunbo = 0
                if point_pp is not None:
                    bunshi += 1/(math.sqrt(dist_pp2)+0.05) * point_pp[2]
                    bunbo += 1/(math.sqrt(dist_pp2)+0.05)
                if point_pm is not None:
                    bunshi += 1/(math.sqrt(dist_pm2)+0.05) * point_pm[2]
                    bunbo += 1/(math.sqrt(dist_pm2)+0.05)
                if point_mm is not None:
                    bunshi += 1/(math.sqrt(dist_mm2)+0.05) * point_mm[2]
                    bunbo += 1/(math.sqrt(dist_mm2)+0.05)
                if point_mp is not None:
                    bunshi += 1/(math.sqrt(dist_mp2)+0.05) * point_mp[2]
                    bunbo += 1/(math.sqrt(dist_mp2)+0.05)
                dem[yi][xi] = bunshi / bunbo
        
                
        print(f"estimizing completed!  ({time.time()-start:.02f} sec)")
        print(f"点の数(X × Y): {dem.shape[1]} × {dem.shape[0]} = {dem.size}")

        #demを保存
        self.save_mat('dem.csv', dem)

        return dem


    def voxel_grid_filter(self, x_raw, y_raw, z_raw):
        """
        生データに対して、voxel grid filterを適用する
        param:
            x_raw, y_raw, z_raw: 生データ
            self.voxel_size: voxel grid filterのサイズ[mm]
        return:
            x_filtered, y_filtered, z_filtered: フィルター後のデータ
        """
        points = np.vstack((x_raw, y_raw, z_raw)).T
        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = o3d.utility.Vector3dVector(points)
        downsampled_point_cloud = point_cloud.voxel_down_sample(self.voxel_size)
        downsampled_points = np.asarray(downsampled_point_cloud.points)
        x_filtered, y_filtered, z_filtered = downsampled_points[:, 0], downsampled_points[:, 1], downsampled_points[:, 2]
        
        return x_filtered, y_filtered, z_filtered


    def estimate_z(self, x, y, z, x_targets, y_targets, k=4):
        z_estimates = []
        z = np.squeeze(z)
        for x_target, y_target in zip(x_targets, y_targets):
            distances = np.sqrt((x - x_target)**2 + (y - y_target)**2)
            indices = np.argsort(distances)[:k]
            weights = 1 / (distances[indices] + 0.00001)
            z_estimate = np.sum(weights * z[indices]) / np.sum(weights)
            print(f"X_target, Y_target, Z_estimate: {x_target, y_target, z_estimate}")
            z_estimates.append(z_estimate)
        return z_estimates
    

    def process_array(self, z, x_length):
        """
        3次元配列の処理を行う
        param:
            z: 高さデータ
            x_length: x方向の要素の数
        return:
            dem: demデータ
        """

        dem = []
        while len(z) > 0:  # 配列zに要素がなくなるまで繰り返し
            yline_data = []
            for _ in range(x_length):  # m回繰り返し
                if len(z) == 0:  # 配列zが空になったらbreak
                    break
                height = z[:1]  # 先頭から1個の要素を取得
                z = z[1:]  # 取得した分を配列zから削除
                yline_data.append(height)  # y座標のデータ
            yline_data = yline_data[::-1] 
            
            if len(dem) == 0:
                dem = yline_data
            else:
                for i in range(min(len(dem), len(yline_data))):
                    dem[i].extend(yline_data[i])
        
        return dem
    


    def show_point_cloud(self, x, y, z, xmin, xmax, ymin, ymax, mabiki=False, filename="./fig.png"):
        """
        3次元データを表示する
        """
        norm = Normalize(vmin=min(z), vmax=max(z))
        if mabiki:
            array = np.arange(0, len(x))
            idx = np.random.choice(array, size=min(array.size, 2000), replace=False)
            x = np.array(x)
            x = x[idx]
            y = np.array(y)
            y = y[idx]
            z = np.array(z)
            z = z[idx]
        # プロットの準備
        if self.point_cloud_fig==None and self.point_cloud_ax==None:
            #print("Fig is None")
            # plt.clf()
            # plt.close()
            self.point_cloud_fig = plt.figure()

        Xmin, Ymin, _ = self.corrd_xyz2XYZ(xmin, ymin, 0)
        Xmax, Ymax, _ = self.corrd_xyz2XYZ(xmax, ymax, 0)

        self.point_cloud_ax = self.point_cloud_fig.add_subplot(111, projection='3d')
        
        # 点群をプロット
        scatter = self.point_cloud_ax.scatter(x, -y, z, s=5, c=z, cmap="viridis", norm=norm)
        # 軸ラベルの設定
        self.point_cloud_ax.set_xlabel('X')
        self.point_cloud_ax.set_ylabel('Y')
        self.point_cloud_ax.set_zlabel('Z')

        self.point_cloud_ax.view_init(elev=25, azim=60)
        #self.point_cloud_ax.legend() # 凡例を表示

        # カラーバーの追加
        if max(y) > Ymax:
            cbar = self.point_cloud_fig.colorbar(scatter, ax=self.point_cloud_ax, shrink=0.5, aspect=5)
            cbar.set_label('elevation [mm]')
        self.point_cloud_ax.set_box_aspect([104,240,40])  # ボックスのアスペクト比の設定

        plt.xlim(Xmin, Xmax)
        plt.ylim(Ymin, Ymax)

        # プロットの表示(表示したまま次の処理に進むためにblock=False)
        plt.savefig(f"{filename}")
        #plt.pause(0.001)



    def show_state_2d(self, state, xmin, xmax, ymin, ymax): #state: 2D np.array
        #ax = sns.heatmap(state, cmap="Oranges")
        #ax.invert_yaxis()
        #ax.set_aspect('equal')

        # ヒートマップを作成
        fig, ax = plt.subplots(nrows=1, ncols=1) # 図の設定
        heatmap = ax.pcolor(state) # ヒートマップ

        ax.set_aspect('equal')
        #ax.invert_yaxis()  # y軸を反転

        ax.set_xticks(np.arange(0, state.shape[1]+0.01, 2/self.dem_grid), np.arange(xmin, xmax+0.01, 2))  # x軸目盛のラベル
        ax.set_yticks(np.arange(0, state.shape[0]+0.01, 2/self.dem_grid), np.arange(ymin, ymax+0.01, 2))  # y軸目盛のラベル

        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")

        fig.colorbar(heatmap, ax=ax, label='z [m]') # カラーバー
        #plt.pause(0.001)


    def save_pkl(self, filename, x ,y, z):
        """
        3次元配列をpklファイルとして保存する
        """
        data = {'x': x, 'y': y, 'z': z}
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
            

    def save_mat(self, filename, m: np.ndarray):
        np.savetxt(f"{filename}", m, delimiter=",")


    """============================================================="""
    """撒き出しに使う関数"""


    def read_csv(self, filepath):
        """csvファイルを読み込み、`execute_path_csv()`に渡すroute_listを返す
        filepath: str
        route_list: list
        """
        ## ファイルの読み込み
        path_np = np.loadtxt(filepath, delimiter=",")
        route_list = []
        for i in range(int(path_np.shape[0]/2)):
            row = 2*i
            route = [path_np[row, 1], path_np[row+1, 1], path_np[row, 0], path_np[row+1, 0], path_np[row, 2], path_np[row+1, 2]]
            route_list.append(route)
            route.insert(0, i+1)

        return route_list


    def calc_arccos(self, A, B):
        """
        辺ABと辺BCのなす角を計算する関数
        斜辺がAB、底辺がBCの三角形ABCにおいて、角Bを求める

                点B(終点)
                   / |
                  /  |
                 /   |
                /    |
               /     |            
              /      |
             /       |
            /        |    
            ---------
        点A(始点)      点C

        """
        C = np.array([B[0], A[1], A[2]])

        # 各辺の長さを計算
        BA = np.linalg.norm(A - B)
        AC = np.linalg.norm(C - A)

        vec_AC = C - A
        vec_AB = B - A

        # ベクトルの内積を計算
        dot_product = np.dot(vec_AC, vec_AB)

        # 底辺と斜辺の長さを使ってcosθを計算
        cos_theta = dot_product / (AC * BA)

        # arccosを使って角度をラジアンで求める
        theta_radians = np.arccos(cos_theta)

        # 角度を度数法で表示
        theta_degrees = np.degrees(theta_radians)

        return theta_degrees

    """============================================================="""
    """レーザー距離計による測定に使用する関数"""

    def define_scan_speed(self):
        """
        レーザー距離計の値を取得するのにかかる時間からアームの速度を算出
        """
        sensor_interval_time = self.sensor.get_interval_time()
        self.log(f"sensor interval time: {sensor_interval_time} sec\n")
        scan_speed = math.floor((4 / sensor_interval_time) / 2)

        return scan_speed
    
    
    def within_target(self, current_pos, target_pos):
        return all(abs(current_pos[i] - target_pos[i]) < 1 for i in range(3))
    

    def measure_sand(self, xmin, xmax, ymin, ymax, measure_z, y_padding, z_padding, X, Y, Z, scan_speed, sensor_delay):
        """
        指定範囲の土砂高さを測定する動き
        param:
            xmin, xmax, ymin, ymax: 測定範囲
            measure_z: 測定高さ
            y_padding: y軸方向の拡張
            z_padding: 測定高さをあげる分
            X, Y, Z: 測定点群を保存するリスト
            scan_speed: スキャンの速度
        """
        measure = True
        direction = 1

        scan_target_x = xmin
        scan_target_y = ymax + y_padding
        measure_z += z_padding

        ## 測定開始位置にアームを移動
        target_pos = self.move_arm(anchor="sensor", x=xmin, y=ymin-y_padding, z=measure_z, roll=0, speed=100, wait=True) 

        ## 最初の列の測定
        target_pos = self.move_arm(anchor="sensor", x=scan_target_x, y=scan_target_y, z=measure_z, roll=0, speed=scan_speed, wait=False)

        while True:
            _, current_pos = self.arm_api.get_position()

            ## 測定経路の終点に達したら、レーザースキャンの幅分だけy軸プラス方向に移動して次の列へ
            if self.within_target(current_pos, target_pos) and measure:
                measure = False
                ## 測定範囲を超えたら終了
                if scan_target_x >= xmax:
                    break
                ## 測定幅分だけx軸プラス方向に移動
                scan_target_x += self.scan_width
                ## 次の列へ移動
                target_pos = self.move_arm(anchor="sensor", x=scan_target_x, y=scan_target_y, z=measure_z, roll=0, speed=100, wait=True)
                direction *= -1  # 走査方向を反転

            elif self.within_target(current_pos, target_pos) and not measure: #次の列への移動が完了したら、計測を開始
                measure = True
                if scan_target_y == ymin - y_padding:
                    scan_target_y = ymax + y_padding
                else:
                    scan_target_y = ymin - y_padding
                target_pos = self.move_arm(anchor="sensor", x=scan_target_x, y=scan_target_y, z=measure_z, roll=0, speed=scan_speed, wait=False)

            elif measure: ##計測中
                _, current_pos = self.arm_api.get_position()
                laser_Y, HEIGHTs = self.sensor.get_sensor_val()
                ## レーザー距離計の内部遅延を考慮してX座標を補正
                current_pos[0] = current_pos[0] + (sensor_delay * scan_speed) * direction
                ## センサの点群をXYZ座標に変換
                for lY, HEIGHT in zip(laser_Y, HEIGHTs):
                    current_X, current_Y, current_Z = self.corrd_sensor2XYZ(sensor_dx=lY, sensor_dy=HEIGHT, hX=current_pos[0], hY=current_pos[1], hZ=current_pos[2])
                    X.append(current_X)
                    Y.append(current_Y)
                    Z.append(current_Z)

        return X, Y, Z

    """============================================================="""
    """realseanseによる測定のために使用する関数"""


    def get_state_realsense(self, measure_x, measure_y, measure_z):
        """
        realsenseによる計測を行う
        """
        # RealSenseカメラを設定
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        pipeline.start(config)

        try:
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            if not depth_frame:
                raise RuntimeError("Could not retrieve depth frame.")

            state = self.get_3d_coord(depth_frame)
            x, y, z = self.process_realsense_state(state, measure_x, measure_y, measure_z)

            return x, y, z
        
        finally:
            pipeline.stop()


    def get_3d_coord(self, depth_frame):
        """
        realsenseで取得したframeの点群の3D座標を取得する
        """
        intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
        width, height = depth_frame.width, depth_frame.height
        coord_3d = np.zeros((height, width, 3), dtype=np.float32)  # X, Y, Z座標を格納するための配列

        for y in range(height):
            for x in range(width):
                dist = depth_frame.get_distance(x, y)
                if dist > 0:  # 無効なデータは無視
                    point = rs.rs2_deproject_pixel_to_point(intrinsics, [x, y], dist)
                    coord_3d[y, x] = point  # X, Y, Z座標

        return coord_3d
    

    def process_realsense_state(self, state, measure_x, measure_y, measure_z):
        """
        realsenseで取得した値を処理したのち，シミュレーション座標系に変換する
        """

        Y = state[:, :, 0].flatten()
        X = state[:, :, 1].flatten()
        Z = state[:, :, 2].flatten()

        # Xについて、上下10%の値を排除
        mask_X = (X > np.percentile(X, 10)) & (X < np.percentile(X, 90))
        # Yについて、上下20%の値を排除
        mask_Y = (Y > np.percentile(Y, 20)) & (Y < np.percentile(Y, 80))
        mask_Z = Z !=0
        mask = mask_X & mask_Y & mask_Z
        X = X[mask]
        Y = Y[mask]
        Z = Z[mask]

        ## 単位をmmに変換
        X = X*1000
        Y = Y*1000
        Z = Z*1000

        ## 測定した定点の座標を反映
        measure_X, measure_Y, measure_Z = self.corrd_xyz2XYZ(measure_x, measure_y, measure_z)
        X = -X
        Y = -Y
        X += measure_X
        Y += measure_Y

        # 基準面からの距離に補正
        Z = measure_Z - Z

        return X, Y, Z


    def calc_measure_z(self, xmin, xmax, ymin, ymax):
        """
        realsenseで測定する高さを決定する
        """
        horizontal_angle = 87  # Realsenseの水平方向の画角
        vertical_angle = 58  # Realsenseの垂直方向の画角
        # 欲しい範囲（mm）
        fov_desired_rectangle_horizontal = np.abs(ymax - ymin)
        fov_desired_rectangle_vertical = np.abs(xmax - xmin)

        # カメラの画角（ラジアンに変換）
        horizontal_angle_rad = math.radians(horizontal_angle / 2)
        vertical_angle_rad = math.radians(vertical_angle / 2)

        # 必要な高さの計算
        distance_rectangle_horizontal = fov_desired_rectangle_horizontal / (2 * math.tan(horizontal_angle_rad))
        distance_rectangle_vertical = fov_desired_rectangle_vertical / (2 * math.tan(vertical_angle_rad))

        # 大きい方を返す
        return max(distance_rectangle_horizontal, distance_rectangle_vertical)
    
    def calc_fov(self, z):
        """
        realsenseで測定できる範囲を計算する
        """
        horizontal_angle = 87
        vertical_angle = 58
        horizontal_angle_rad = math.radians(horizontal_angle / 2)
        vertical_angle_rad = math.radians(vertical_angle / 2)

        fov_horizontal = 2 * z * math.tan(horizontal_angle_rad)
        fov_vertical = 2 * z * math.tan(vertical_angle_rad)

        print(f"fov_horizontal: {fov_horizontal} [m]")
        print(f"fov_vertical  : {fov_vertical} [m]")

        return fov_horizontal, fov_vertical


    """============================================================="""
    """demの作成に使用する関数"""

    def make_dem_fast(self, raw_x, raw_y, raw_z, xmin, xmax, ymin, ymax):
        """
        点群データからDEMを作成する
        点群データのx方向(=Y方向)の間隔がDEMのグリッドサイズに対して半分以下に小さいことを想定。
        """

        # print("estimazing heights...")

        #各グリッドの座標を計算
        pool = np.array([[[xmin+i*self.dem_grid, ymin+k*self.dem_grid] for i  in range(int(Decimal(str((xmax-xmin)/self.dem_grid)).quantize(Decimal('0'), ROUND_HALF_UP)))] for k in range(int(Decimal(str((ymax-ymin)/self.dem_grid)).quantize(Decimal('0'), ROUND_HALF_UP)))])
        dem = np.zeros((pool.shape[0], pool.shape[1]))

        #点群をシミュレーション座標に変換
        points = []
        for p in range(len(raw_x)):
            X = raw_x[p]
            Y = raw_y[p]
            Z = raw_z[p]
            x, y, z = self.corrd_XYZ2xyz(X, Y, Z)
            points.append([x, y, z])
        points = np.array(points)
        points = points[np.argsort(points[:, 0])]    #x座標でソート
        
        # C++で高速化
        dem = estimate_heights.estimate_heights(pool, points, self.dem_grid)

        dem = np.array(dem)
        
        # print(f"estimizing completed!  ({time.time()-start:.02f} sec)")
        # print(f"downsampled: {len(raw_x)} -> {dem.size}")

        return dem

    def make_dem_fast_classic(self, raw_x, raw_y, raw_z, xmin, xmax, ymin, ymax):
        """
        点群データからDEMを作成する
        点群データのx方向(=Y方向)の間隔がDEMのグリッドサイズに対して半分以下に小さいことを想定。
        """

        print("estimazing heights...")
        start = time.time()

        #各グリッドの座標を計算
        pool = np.array([[[xmin+i*self.dem_grid, ymin+k*self.dem_grid] for i  in range(int((xmax-xmin)/self.dem_grid))] for k in range(int((ymax-ymin)/self.dem_grid))])
        dem = np.zeros((pool.shape[0], pool.shape[1]))

        #点群をシミュレーション座標に変換
        points = []
        for p in range(len(raw_x)):
            X = raw_x[p]
            Y = raw_y[p]
            Z = raw_z[p]
            x, y, z = self.corrd_XYZ2xyz(X, Y, Z)
            points.append([x, y, z])
        points = np.array(points)
        points = points[np.argsort(points[:, 0])]    #x座標でソート
        
        #近傍4点を探索
        for yi in tqdm.tqdm(range(len(pool))):
            xidx_min = 0
            ty = pool[yi][0][1]
            dy = [(points[i][1] - ty) for i in range(len(points))]

            for xi in range(len(pool[0])):
                tx = pool[yi][xi][0]

                #4つの象限に分けてそれぞれの最も近い点を記録
                point_pp = None
                dist_pp2 = 1000000
                point_pm = None
                dist_pm2 = 1000000
                point_mm = None
                dist_mm2 = 1000000
                point_mp = None
                dist_mp2 = 1000000

                xidx = xidx_min  #しゃくとり法 探索開始index
                cnt = 0
                while True:
                    cnt += 1
                    p = points[xidx]
                    dx = (p[0] - tx)

                    if dx > 0.5*self.dem_grid:  #しゃくとり法 探索終了条件
                        xidx_min = xidx
                        break

                    dist2 = dx**2 + (dy[xidx])**2

                    if dx >= 0 and dy[xidx] >= 0:
                        if dist2 < dist_pp2:
                            dist_pp2 = dist2
                            point_pp = p
                    elif dx >= 0 and dy[xidx] < 0:
                        if dist2 < dist_pm2:
                            dist_pm2 = dist2
                            point_pm = p
                    elif dx < 0 and dy[xidx] < 0:
                        if dist2 < dist_mm2:
                            dist_mm2 = dist2
                            point_mm = p
                    elif dx < 0 and dy[xidx] >= 0:
                        if dist2 < dist_mp2:
                            dist_mp2 = dist2
                            point_mp = p

                    xidx += 1
                    if xidx == points.shape[0]:
                        break
                
                #４点から重み付き平均で高さを推定
                bunshi = 0
                bunbo = 0
                if point_pp is not None:
                    bunshi += 1/(math.sqrt(dist_pp2)+0.05) * point_pp[2]
                    bunbo += 1/(math.sqrt(dist_pp2)+0.05)
                if point_pm is not None:
                    bunshi += 1/(math.sqrt(dist_pm2)+0.05) * point_pm[2]
                    bunbo += 1/(math.sqrt(dist_pm2)+0.05)
                if point_mm is not None:
                    bunshi += 1/(math.sqrt(dist_mm2)+0.05) * point_mm[2]
                    bunbo += 1/(math.sqrt(dist_mm2)+0.05)
                if point_mp is not None:
                    bunshi += 1/(math.sqrt(dist_mp2)+0.05) * point_mp[2]
                    bunbo += 1/(math.sqrt(dist_mp2)+0.05)
                dem[yi][xi] = bunshi / bunbo
        
                
        print(f"estimizing completed!  ({time.time()-start:.02f} sec)")
        print(f"downsampled: {len(raw_x)} -> {dem.size}")

        return dem


    def voxel_grid_filter(self, x_raw, y_raw, z_raw):
        """
        生データに対して、voxel grid filterを適用する
        param:
            x_raw, y_raw, z_raw: 生データ
            self.voxel_size: voxel grid filterのサイズ[mm]
        return:
            x_filtered, y_filtered, z_filtered: フィルター後のデータ
        """
        points = np.vstack((x_raw, y_raw, z_raw)).T
        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = o3d.utility.Vector3dVector(points)
        downsampled_point_cloud = point_cloud.voxel_down_sample(self.voxel_size)
        downsampled_points = np.asarray(downsampled_point_cloud.points)
        x_filtered, y_filtered, z_filtered = downsampled_points[:, 0], downsampled_points[:, 1], downsampled_points[:, 2]
        
        return x_filtered, y_filtered, z_filtered


    def show_point_cloud(self, x, y, z, xmin, xmax, ymin, ymax, filename="ponit_cloud.png"):
        """
        3次元データを表示する
        """
        # プロットの準備
        fig, ax = plt.subplots()
        ax = fig.add_subplot(111, projection='3d')
        ax.set_box_aspect([xmax-xmin, ymax-ymin, 10])  # ボックスのアスペクト比の設定
        norm = Normalize(vmin=min(z), vmax=max(z))
        scatter = ax.scatter(x, y, z, s=0.5, c=z, cmap="Oranges", norm=norm)
        ax.legend() # 凡例を表示

        # カラーバーの追加
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.5, aspect=5)
        cbar.set_label('elavation [mm]')

        # 軸ラベルの設定
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        plt.savefig(filename)
        plt.pause(0.001)



    def show_state_2d(self, state, xmin, xmax, ymin, ymax, filename="dem.png"): #state: 2D np.array
        #ax = sns.heatmap(state, cmap="Oranges")
        #ax.invert_yaxis()
        #ax.set_aspect('equal')

        # ヒートマップを作成
        fig, ax = plt.subplots(nrows=1, ncols=1) # 図の設定
        heatmap = ax.imshow(state, cmap="Oranges") # ヒートマップ

        ax.set_aspect('equal')
        ax.invert_yaxis()  # y軸を反転

        ax.set_xticks(np.arange(0, state.shape[1]+0.01, 2/self.dem_grid), np.arange(xmin, xmax+0.01, 2))  # x軸目盛のラベル
        ax.set_yticks(np.arange(0, state.shape[0]+0.01, 2/self.dem_grid), np.arange(ymin, ymax+0.01, 2))  # y軸目盛のラベル

        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")

        fig.colorbar(heatmap, ax=ax, label='z [m]') # カラーバー
        plt.savefig(filename)
        plt.pause(0.001)



    def save_pkl(self, filename, x ,y, z):
        """
        3次元配列をpklファイルとして保存する
        """
        data = {'x': x, 'y': y, 'z': z}
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
            

    def save_mat(self, filename, m: np.ndarray):
        np.savetxt(f"{filename}", m, delimiter=",")


    """============================================================="""
    """撒き出しに使う関数"""

    def calc_arccos(self, A, B):
        """
        辺ABと辺BCのなす角を計算する関数
        斜辺がAB、底辺がBCの三角形ABCにおいて、角Bを求める

                点B(終点)
                   / |
                  /  |
                 /   |
                /    |
               /     |            
              /      |
             /       |
            /        |    
            ---------
        点A(始点)      点C

        """
        B = np.array([B[0], B[1], A[2]])
        C = np.array([B[0], A[1], A[2]])

        # 各辺の長さを計算
        BA = np.linalg.norm(A - B)
        AC = np.linalg.norm(C - A)

        vec_AC = C - A
        vec_AB = B - A

        # ベクトルの内積を計算
        dot_product = np.dot(vec_AC, vec_AB)

        # 底辺と斜辺の長さを使ってcosθを計算
        cos_theta = dot_product / (AC * BA)

        # arccosを使って角度をラジアンで求める
        theta_radians = np.arccos(cos_theta)

        # 角度を度数法で表示
        theta_degrees = np.degrees(theta_radians)

        return theta_degrees

    """============================================================="""
    """utils"""

    def prepare_socket(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((self.HOST, self.PORT))
    
    def log(self, text):
        # print(text)
        self.log_text.append(text)

    def savelog(self, filename):
        with open(filename, "a") as file:
            for text in self.log_text:
                file.write(text + "\n")


    # def generate_env(self):
    #     """基礎マウンドと目標範囲を描画"""
    #     plt.clf()
    #     plt.close()

    #     ## デフォルト値の設定
    #     self.target_area_xmin = -12
    #     self.target_area_xmax = 0
    #     self.target_area_ymin = 0
    #     self.target_area_ymax = 5.2

    #     self.mound_width = 12

    #     if len(plt.get_fignums())==0:
    #         self.fig, self.ax = plt.subplots()
    #         self.fig.canvas.manager.set_window_title("Preview")
        
    #     self.ax.clear()

    #     area = patches.Rectangle(
    #         xy=(self.target_area_xmin, self.target_area_ymin), 
    #         width=self.target_area_xmax - self.target_area_xmin, 
    #         height=self.target_area_ymax - self.target_area_ymin, 
    #         ec='green', 
    #         fc='green',
    #         alpha=0.1
    #         )
        
    #     mound = patches.Polygon(
    #         xy=[(0, -12), (0, 0), (-self.mound_width, 0), (-self.mound_width, -12)], 
    #         closed=False,
    #         ec='orange',
    #         fc='orange',
    #         alpha=0.1 
    #         )
        
    #     self.ax.add_patch(mound)
    #     self.ax.add_patch(area)

    # def preview_path(self, route_list):
    #     """撒き出し経路を描画"""
    #     self.generate_env()

    #     index = []
    #     for i in range(len(route_list)):
    #         _, x0, x1, y0, y1, z0, z1 = route_list[i]
    #         self.ax.plot([x0, x1], [y0, y1], linestyle='-', marker='o', markersize=5)
    #         index.append(plt.text(x0-0.1, y0-2, f" {i+1} ", fontsize=8))
    #     adjust_text(index)

    #     self.ax.axis('tight')
    #     self.ax.set_aspect('equal')
    #     #plt.show(block=False)
    #     plt.pause(0.001)



