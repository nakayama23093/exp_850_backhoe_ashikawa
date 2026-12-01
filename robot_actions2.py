import os
import sys
import numpy as np
import math
#import open3d as o3d

import datetime
import pytz
import time

import matplotlib.pyplot as plt

#import pyrealsense2 as rs

sys.path.append(os.path.join(os.path.dirname(__file__), '../../..'))


from common.exp_base import ExpBase2
from common.controller_functions import ControllerFunctions

try:
    from xarm.wrapper import XArmAPI
except:
    print("[RobotActions] WARNING could not import XarmAPI. ")


class RobotActions(ExpBase2):
    def __init__(self, sensor_class=None) -> None:
        super().__init__()
        self.sensor = sensor_class
        self.arm_api = XArmAPI(self.HOST)
        self.initialize_xarm()

    """============================================================="""
    """アーム制御に使用する関数"""

    def initialize_xarm(self):

        self.arm_api.set_tcp_offset([0, 0, 0, 0, 0, 0])   # 前のプログラムの TCP が残っていても 0 に戻す

        print("[RobotActions] initialized XArmAPI")
        self.arm_api.motion_enable(enable=True)
        self.arm_api.set_allow_approx_motion(on_off=True)
        self.arm_api.set_mode(0)
        self.arm_api.set_state(0)

        #print(f"{self.arm_api.joint_speed_limit}") -> [0.05729578223448582, 50.0000002530119]

        #行動に制約を設定
        self.arm_api.set_reduced_mode(on=True)
        self.arm_api.set_reduced_max_joint_speed(speed=100)
        #joint_range = [-360.0, 360.0, -132.0, 132.0, -242.0, 3.5, -360.0, 360.0, -124.0, 124.0, -360.0, 360.0, 0.0, 0.0]
        joint_range = [-120.0, 120.0, -132.0, 132.0, -242.0, 3.5, -180.0, 180.0, -124.0, 124.0, -180.0, 180.0, 0.0, 0.0]
        self.arm_api.set_reduced_joint_range(joint_range)



    def safe_reset(self):
        """
        アームを安全に初期姿勢に戻す
        """
        self.goto_safe()
    
    def goto_safe(self):
        """
        アームの高さを少し上げる。特異点対策。
        """
        self.arm_api.set_position(200, -2.6, 450, -180, 0, 0, speed=150,wait=True)

    def safe_reset_shovel(self):
        """
        砂を保持して安全位置に移動。
        ↓
        保持した砂をサンドプールに下ろす。
        # """

        self.arm_api.set_position(580, 8.5, 462, 180, 60, 0, speed=100,wait=True)

        self.arm_api.set_position(234, 35, 354, 180, 60, 90, speed=150,wait=True,motion_type=2)

        self.arm_api.set_position(234, 35, 354, 180, -55, 90, speed=175,wait=True)

        self.arm_api.set_position(234, 35, 354, 180, 0, 90, speed=175,wait=True)
        
        self.safe_reset()



    def wait_arm_stop(self,t=0.1):
        """
        アームが停止するまで待機
        """
        is_moving = True
        while is_moving:
            is_moving = self.arm_api.get_is_moving()
            time.sleep(t)


    def move_arm(self, anchor, x, y, z, roll=0, speed=10, wait=True, pitch=0):
        """
        xarmを指定座標に移動させる
        入力はメートル単位のシミュレーション座標系
        anchor = "blade" or "bladeR" or bladeC or "sensor" or "funnel" or "head"
        "roll" is used only for "blade"
        """
        #print("move: ", x, y, z)
        if anchor=="head":
            """アームヘッドを指定座標に移動する"""
            X, Y, Z = self.corrd_xyz2XYZ(x, y, z)
            self.arm_api.set_position(*[X, Y, Z, -180, 0, 0], speed=speed, wait=wait)
        elif anchor=="blade" :
            """
            ブレード表面を指定位置に移動する
            rollによってはセンサが干渉するので注意
            """
            blade_X, blade_Y, blade_Z = self.corrd_xyz2XYZ(x, y, z)
            hX, hY, hZ = self.corrd_blade2headXYZ(blade_X, blade_Y, blade_Z)
            self.arm_api.set_position(*[hX, hY, hZ, -180, 0, roll], speed=speed, wait=wait)
        elif anchor=="bladeR":
            """
            ブレード裏面を指定位置に移動する
            rollによってはセンサが干渉するので注意
            """
            blade_X, blade_Y, blade_Z = self.corrd_xyz2XYZ(x, y, z)
            hX, hY, hZ = self.corrd_blade2headXYZ(blade_X, blade_Y, blade_Z)
            hX += self.blade_tick*math.cos(math.radians(roll))  #ブレード厚さの分ずらす
            hY += self.blade_tick*math.sin(math.radians(roll))
            self.arm_api.set_position(*[hX, hY, hZ, -180, 0, roll], speed=speed, wait=wait)
        
        elif anchor=="bladeC":
            """
            ブレード中心を指定位置に移動する
            rollによってはセンサが干渉するので注意
            """
            blade_X, blade_Y, blade_Z = self.corrd_xyz2XYZ(x, y, z)
            hX, hY, hZ = self.corrd_blade2headXYZ(blade_X, blade_Y, blade_Z)
            hX += self.blade_tick*math.cos(math.radians(roll))/2  #ブレード厚さの分ずらす
            hY += self.blade_tick*math.sin(math.radians(roll))/2
            self.arm_api.set_position(*[hX, hY, hZ, -180, 0, roll], speed=speed, wait=wait)
        elif anchor=="big_blade":
            """
            デカブレード表面を指定位置に移動する
            rollによってはセンサが干渉するので注意
            """
            blade_X, blade_Y, blade_Z = self.corrd_xyz2XYZ_old(x, y, z)
            hX, hY, hZ = self.corrd_big_blade2headXYZ(blade_X, blade_Y, blade_Z)
            self.arm_api.set_position(*[hX, hY, hZ, -180, 0, roll], speed=speed, wait=wait)

        elif anchor=="big_bladeR":
            """
            デカブレード裏面を指定位置に移動する
            rollによってはセンサが干渉するので注意
            """
            blade_X, blade_Y, blade_Z = self.corrd_xyz2XYZ_old(x, y, z)
            hX, hY, hZ = self.corrd_big_blade2headXYZ(blade_X, blade_Y, blade_Z)
            hX -= self.big_blade_tick*math.cos(math.radians(roll))  #ブレード厚さの分ずらす
            hY -= self.big_blade_tick*math.sin(math.radians(roll))
            self.arm_api.set_position(*[hX, hY, hZ, -180, 0, roll], speed=speed, wait=wait)

        elif anchor=="sensor":
            """センサー原点を指定位置に移動する"""
            sensor_OX, sensor_OY, sensor_OZ = self.corrd_xyz2XYZ(x, y, z)
            hX, hY, hZ = self.corrd_sendor2headXYZ(sensor_OX, sensor_OY, sensor_OZ)
            self.arm_api.set_position(*[hX, hY, hZ, -180, 0, 0], speed=speed, wait=wait)
            # xarm座標系に変換して返す
            return hX, hY, hZ
        
        elif anchor=="funnel":
            """漏斗先端を指定位置に移動する"""
            funnel_X, funnel_Y, funnel_Z = self.corrd_xyz2XYZ(x, y, z)
            hX, hY, hZ = self.corrd_funnel2headXYZ(funnel_X, funnel_Y, funnel_Z)
            self.arm_api.set_position(*[hX, hY, hZ, -180, 0, 0], speed=speed, wait=wait)
        
        elif anchor=="bucket":
            bucket_X, bucket_Y, bucket_Z = self.corrd_xyz2XYZ(x, y, z)
            hX, hY, hZ = self.corrd_bucket2headXYZ(bucket_X, bucket_Y, bucket_Z)
            self.arm_api.set_position(*[hX, hY, hZ, -180, pitch, roll], speed=speed, wait=wait)

    def set_tool(self, attachment=None):
        """
        所望のアタッチメントを取り付ける。
            1: もし既にそれが取り付けている場合、この関数は終了する。
            2: 何も取り付けていない場合、そのまま取り付ける。
            3: なにか取り付けられている場合、それを取り外してから、新たに取り付ける。
        """
        if self.attach_tool(attachment=attachment):
            pass
        elif attachment=="none":
            current_attachment = self.csvconfig.get_param("current_attachment")
            self.detach_tool(attachment=current_attachment, end_in_safe=True)
        else:
            current_attachment = self.csvconfig.get_param("current_attachment")
            self.detach_tool(attachment=current_attachment, end_in_safe=False)
            self.attach_tool(attachment=attachment, start_from_safe=False)


    def attach_tool(self, attachment=None, start_from_safe=True):
        currennt_attachment = self.csvconfig.get_param("current_attachment")
        if attachment==currennt_attachment:
            #print(f"Attachment '{attachment}' is already attached.")
            return True
        if currennt_attachment!="none":
            #print(f"Another attachment '{currennt_attachment}' may be attached. Can't continue.")
            return False

        if attachment=="bucket":
            pass
        elif attachment=="big_blade":
            pass
        elif attachment=="shovel":
            pass
        else:
            print(f"Attachment '{attachment}' is not expected. use 'bucket' or 'big_blade' or 'shovel'.")
            return False
        
        attach_X = self.csvconfig.get_param(f"{attachment}_attach_X")
        attach_Y = self.csvconfig.get_param(f"{attachment}_attach_Y")
        attach_Z = self.csvconfig.get_param(f"{attachment}_attach_Z")
        attach_yaw = self.csvconfig.get_param(f"{attachment}_attach_yaw")

        ap = [attach_X, attach_Y, attach_Z, attach_yaw]
        if start_from_safe:
            pos = [200, -2.6, ap[2]+80, -180, 0, ap[3]]  ## 高さを上げる
            self.arm_api.set_position(*pos, speed=200, wait=True)
        pos = [ap[0], ap[1], ap[2]+80, -180, 0, ap[3]-16]  ## 直上
        self.arm_api.set_position(*pos, speed=200, wait=True)
        pos = [ap[0], ap[1], ap[2]-4.5, -180, 0, ap[3]-16]  ##   プラグ挿入
        self.arm_api.set_position(*pos, speed=20, wait=True)
        pos = [ap[0], ap[1], ap[2]-4.5, -180, 0, ap[3]]  ## ひねる
        self.arm_api.set_position(*pos, speed=40, wait=True)
        pos = [ap[0], ap[1], ap[2], -180, 0, ap[3]]  ## 少し上げてロックかける
        self.arm_api.set_position(*pos, speed=10, wait=True)
        
        pos = [ap[0], ap[1]-100, ap[2], -180, 0, ap[3]]  ## ホルダーから引き抜く
        self.arm_api.set_position(*pos, speed=30, wait=True)
        pos = [ap[0], ap[1]-100, ap[2]+250, -180, 0, ap[3]]  ## 上に上げる
        self.arm_api.set_position(*pos, speed=200, wait=True)
        pos = [200, -2.6, ap[2]+250, -180, 0, ap[3]]  ## 中央に移動
        self.arm_api.set_position(*pos, speed=200, wait=True)
        self.goto_safe()
        self.csvconfig.overwritecsv(key="current_attachment", value=attachment)
        return True
    
    def detach_tool(self, attachment=None, end_in_safe=True):
        currennt_attachment = self.csvconfig.get_param("current_attachment")

        if attachment!="bucket" and attachment!="shovel" and attachment!="big_blade":
            #print(f"Attachment '{attachment}' is not expected. use 'blade' or 'big_blade' or 'shovel' .")
            return False
        
        if currennt_attachment=='none':
            #print("Attaciment is already detached.")
            return True

        if currennt_attachment!=attachment:
            #print(f"Does not match received:'{attachment}' and recorded:'{currennt_attachment}' attachment.")
            return False

        attach_X = self.csvconfig.get_param(f"{attachment}_attach_X")
        attach_Y = self.csvconfig.get_param(f"{attachment}_attach_Y")
        attach_Z = self.csvconfig.get_param(f"{attachment}_attach_Z")
        attach_yaw = self.csvconfig.get_param(f"{attachment}_attach_yaw")

        ap = [attach_X, attach_Y, attach_Z, attach_yaw]
        pos = [200, -2.6, ap[2]+250, -180, 0, ap[3]]  ## 中央に移動
        self.arm_api.set_position(*pos, speed=200, wait=True)
        pos = [ap[0], ap[1]-100, ap[2]+250, -180, 0, ap[3]]  ## ホルダー手前上空
        self.arm_api.set_position(*pos, speed=200, wait=True)        
        pos = [ap[0], ap[1]-100, ap[2], -180, 0, ap[3]]  ## ホルダー手前、高さを揃える
        self.arm_api.set_position(*pos, speed=200, wait=True)
        # quit()
        pos = [ap[0], ap[1], ap[2], -180, 0, ap[3]]  ## ホルダーにセット
        self.arm_api.set_position(*pos, speed=20, wait=True)
        pos = [ap[0], ap[1], ap[2]-4.5, -180, 0, ap[3]]  ## 押し込む
        self.arm_api.set_position(*pos, speed=20)
        pos = [ap[0], ap[1], ap[2]-4.5, -180, 0, ap[3]-16]  ## ひねる
        self.arm_api.set_position(*pos, speed=40, wait=True)
        pos = [ap[0], ap[1], ap[2]+80, -180, 0, ap[3]-16]  ## プラグ引き抜き
        self.arm_api.set_position(*pos, speed=20, wait=True)
        if end_in_safe:
            pos = [200, -2.6, ap[2]+80, -180, 0, ap[3]]  ## 安全なところに移動
            self.arm_api.set_position(*pos, speed=200, wait=True)
            self.goto_safe()
        self.csvconfig.overwritecsv(key="current_attachment", value="none")
        return True


    def manual_control(self):
        """
        ゲームコントローラーでアームを手動操作する
        """
        status = None
        self.controller = ControllerFunctions()
        self.controller.initialize_controller()
        self.initialize_xarm()
        #self.goto_safe()
        self.arm_api.set_mode(mode=5) #cartesian velocity control mode
        self.arm_api.set_state(0)

        status = None
        while True:
            status = self.controller.get_controller_status()
            Xv, Yv = np.sign(status['LY'])*(status['LY']**2), -1*np.sign(status['LX'])*(status['LX']**2)
            Zv = np.sign(-status['LT'] + status['RT'])*(-status['LT'] + status['RT'])**2

            rv, pv = np.sign(status['RX'])*(status['RX']**2)/2, np.sign(status['RY'])*(status['RY']**2)/2
            #rv, pv = -status['RX'], 0
            yv = status['LB'] - status['RB']

            

            if status['START'] and status['BACK']:
                """終了"""
                break

            elif status['BACK']:
                """SDKエラーを解消"""
                self.arm_api.set_allow_approx_motion(on_off=True)
                self.arm_api.set_mode(mode=5) #cartesian velocity control mode
                self.arm_api.set_state(0)
            
            elif status['START']:
                """アームを初期位置にリセット"""
                self.absolute_control(X=200, Y=-2.6, Z=450, roll=-180, pitch=0, yaw=0, speed_factor=2)

            elif status['LOGI']:
                """アームのX,Y,Z,R,P,Yをprint"""
                _, position = self.arm_api.get_position()
                print(position)
            
            elif status['B']:
                """角度のみリセット"""
                self.absolute_control(roll=-180, pitch=0, yaw=0, speed_factor=0.5)
            
            elif status['Y']:
                """ブレード先端をz=5mに設定"""
                _, _, blade_Z = self.corrd_xyz2XYZ(0, 0, 5)
                _, _, Z = self.corrd_blade2headXYZ(0, 0, blade_Z)
                self.absolute_control(Z=Z)

            elif status['X']:
                """ブレード先端を(マウンド高さ+浮かせる高さ)mに設定"""
                _, _, blade_Z = self.corrd_xyz2XYZ(0, 0, 0.6)
                _, _, Z = self.corrd_blade2headXYZ(0, 0, blade_Z)
                self.absolute_control(Z=Z)

            elif status['A']:
                """ブレード先端をz=(マウンド高さ)mに設定"""
                _, _, blade_Z = self.corrd_xyz2XYZ(0, 0, 0.4)
                _, _, Z = self.corrd_blade2headXYZ(0, 0, blade_Z)
                self.absolute_control(Z=Z)

            else:
                self.relative_control(Xv, Yv, Zv, rv, pv, yv)
            
            time.sleep(0.05)


        self.controller.close_window()
        self.arm_api.set_mode(mode=0)
        self.arm_api.set_state(0)
    

    def relative_control(self, Xv, Yv, Zv, rv, pv, yv):
        """
        方向ベクトルを指定して手動操作
        各成分は-1~1の範囲で入力
        """
        xyz_velocity_factor = 120
        rpy_velocity_factor = 20

        self.arm_api.vc_set_cartesian_velocity([
            Xv*xyz_velocity_factor, 
            Yv*xyz_velocity_factor, 
            Zv*xyz_velocity_factor, 
            rv*rpy_velocity_factor, 
            pv*rpy_velocity_factor, 
            yv*rpy_velocity_factor
            ])
        
    
    def absolute_control(self, X=None, Y=None, Z=None, roll=None, pitch=None, yaw=None, speed_factor=1):
        """
        絶対座標を指定してその姿勢に近づくように微小量だけ移動
        XYZはxarm座標[mm]!!!!
        """
        _, current_pos = self.arm_api.get_position()

        # speed係数：0~2くらい
        speed_factor = speed_factor

        # Point to Point処理
        p2p_factor = 1

        # この距離と角度以下では速度制御から位置制御に切り替える
        minimum_dist = 2 #[mm]
        minimum_deg = 1 #[deg]

        Xdiff, Ydiff, Zdiff, roll_diff, pitch_diff, yaw_diff = 0, 0, 0, 0, 0, 0

        if X==None:
            X = current_pos[0]
        Xdiff = X - current_pos[0]
        if abs(Xdiff)>minimum_dist:
            p2p_factor = min(p2p_factor, 1/abs(Xdiff))
        
        if Y==None:
            Y = current_pos[1]
        Ydiff = Y - current_pos[1]
        if abs(Ydiff)>minimum_dist:
            p2p_factor = min(p2p_factor, 1/abs(Ydiff))

        if Z==None:
            Z = current_pos[2]
        Zdiff = Z - current_pos[2]
        if abs(Zdiff)>minimum_dist:
            p2p_factor = min(p2p_factor, 1/abs(Zdiff))

        if roll==None:
            roll = current_pos[3]
        else:
            # roll値処理
            if roll*current_pos[3]<0:
                if roll>0:
                    roll_diff = (180-roll)+(current_pos[3]+180)
                else:
                    roll_diff = -(180+roll)-(current_pos[3]-180)
            else:
                roll_diff = roll - current_pos[3]
            
            if abs(roll_diff)>minimum_deg:
                p2p_factor = min(p2p_factor, 1/abs(roll_diff))
        #print(roll_diff)

        if pitch==None:
            pitch = current_pos[4]
        pitch_diff = pitch - current_pos[4]
        if abs(pitch_diff)>minimum_deg:
            p2p_factor = min(p2p_factor, 1/abs(pitch_diff))

        if yaw==None:
            yaw = current_pos[5]
        yaw_diff = yaw - current_pos[5]
        if abs(yaw_diff)>minimum_deg:
            p2p_factor = min(p2p_factor, 1/abs(yaw_diff))

        #print(current_pos)

        if p2p_factor==1:
            # 目標位置に近いときはset_posで移動
            #print("position control:", X, Y, Z, roll, pitch, yaw)
            self.arm_api.set_mode(mode=0)
            self.arm_api.set_state(0)
            self.arm_api.set_position(X, Y, Z, roll, pitch, yaw, speed = 20, wait=True)
            self.arm_api.set_mode(mode=5)
            self.arm_api.set_state(0)
        else:
            # 目標位置から遠いときは速度コントールで移動
            #print("velocity control:", p2p_factor, Xdiff*p2p_factor, Ydiff*p2p_factor, Zdiff*p2p_factor, roll_diff*p2p_factor, pitch_diff*p2p_factor, yaw_diff*p2p_factor)
            # 6倍で等速になる
            self.relative_control(
                Xv = Xdiff*p2p_factor/4*speed_factor, 
                Yv = Ydiff*p2p_factor/4*speed_factor, 
                Zv = Zdiff*p2p_factor/4*speed_factor, 
                rv = roll_diff*p2p_factor*speed_factor, 
                pv = pitch_diff*p2p_factor*speed_factor, 
                yv = yaw_diff*p2p_factor*speed_factor
                )



    def wipe_side(self, xs, xe, ys, ye, z, width, speed):
        """左右方向に土砂を押し出し成形する
        センサマウント部干渉の恐れがあるため慎重に"""

        mound_edge_offset_x = -self.csvconfig.get_param("mound_edge_offset_Y")/self.motion_scale*10**-3

        if ys<ye:
            y_len = np.arange(ys, ye, width)
        else:
            y_len = np.arange(ye, ys, width)[::-1]
        
        if xs<xe:
            roll = -90
        else:
            roll = 90
        
        for pos_y in y_len:
            ## 始点直上に移動
            self.move_arm(anchor="big_bladeR", x=xs+mound_edge_offset_x, y=pos_y, z=z+2, roll=roll, speed=150, wait=True)
            ## 始点へ移動
            self.move_arm(anchor="big_bladeR", x=xs+mound_edge_offset_x, y=pos_y, z=z, roll=roll, speed=100, wait=True)
            ## グラウンドを作成
            self.move_arm(anchor="big_bladeR", x=xe+mound_edge_offset_x, y=pos_y, z=z, roll=roll, speed=speed, wait=True)
            ## 直上に移動
            self.move_arm(anchor="big_bladeR", x=xe+mound_edge_offset_x, y=pos_y, z=z+2, roll=roll, speed=150, wait=True)
        
        self.move_arm(anchor="big_bladeR", x=xe+mound_edge_offset_x, y=pos_y, z=z+5, roll=0, speed=200, wait=True)

    def wipe_zengo(self, xs, xe, ys, ye, offset, width, speed, make_mound, mound_y=0,roll=0, reverse_x=False):
        """前後方向に土砂を押し出し成形する"""
        positions_x = np.arange(xs, xe, width)
        if reverse_x:
            positions_x = positions_x[::-1]

        if make_mound:
            # mound_edge_offset_y = 0.15 #[m]
            mound_edge_offset_y = self.csvconfig.get_param("mound_edge_offset_X")/self.motion_scale*10**-3
            # print("mound_edge_offset_y: ", mound_edge_offset_y)
            for pos_x in positions_x:
                ## 始点直上に移動
                self.move_arm(anchor="big_blade", x=pos_x, y=ys, z=2+offset, speed=200, wait=True)
                ## グラウンド高さに移動
                self.move_arm(anchor="big_blade", x=pos_x, y=ys, z=0+offset, speed=100, wait=True)
                ## グラウンドを作成
                self.move_arm(anchor="big_blade", x=pos_x, y=mound_y+mound_edge_offset_y, z=0+offset, speed=speed, wait=True)
                ## 基礎マウンド高さに移動
                self.move_arm(anchor="big_blade", x=pos_x, y=mound_y+mound_edge_offset_y, z=self.mound_height+offset, speed=100, wait=True)
                ## 基礎マウンドを作成
                self.move_arm(anchor="big_blade", x=pos_x, y=ye, z=self.mound_height+offset, speed=speed, wait=True)
                ## 直上に移動して終了
                self.move_arm(anchor="big_blade", x=pos_x, y=ye, z=2+offset, speed=120, wait=True)
            
        else:
            for pos_x in positions_x:
                ## 始点直上に移動
                self.move_arm(anchor="big_blade", x=pos_x, y=ys, z=2+offset, roll=roll, speed=150, wait=True)
                ## 始点に移動
                self.move_arm(anchor="big_blade", x=pos_x, y=ys, z=0+offset, roll=roll, speed=100, wait=True) 
                ## 平面を作成
                self.move_arm(anchor="big_blade", x=pos_x, y=ye, z=0+offset, roll=roll, speed=100, wait=True)
                ## 直上に移動して終了
                self.move_arm(anchor="big_blade", x=pos_x, y=ye, z=2+offset, roll=roll, speed=150, wait=True)
        
        self.move_arm(anchor="big_blade", x=pos_x, y=ye, z=6+offset, speed=120, wait=True)
    
    
    def wipe_forward(self, xs, xe, ys, ye, offset, width, speed, make_mound, roll=0):
        """奥に土砂を押し出しサブサンドの代替とする"""
        if make_mound:
            # mound_edge_offset_y = 0.15 #[m]
            mound_edge_offset_y = self.csvconfig.get_param("mound_edge_offset_X")/self.motion_scale*10**-3
            # print("mound_edge_offset_y: ", mound_edge_offset_y)
            for pos_x in np.arange(xs, xe, width):
                ## 始点直上に移動
                self.move_arm(anchor="big_blade", x=pos_x, y=ys, z=2+offset, speed=200, wait=True)
                ## マウンド高さに移動
                self.move_arm(anchor="big_blade", x=pos_x, y=ys, z=self.mound_height+offset, speed=100, wait=True)
                ## マウンドを作成
                self.move_arm(anchor="big_blade", x=pos_x, y=0+mound_edge_offset_y, z=self.mound_height+offset, speed=speed, wait=True)
                ## 基礎マウンド高さに移動
                self.move_arm(anchor="big_blade", x=pos_x, y=0+mound_edge_offset_y, z=0+offset, speed=100, wait=True)
                ## 基礎マウンドを作成
                self.move_arm(anchor="big_blade", x=pos_x, y=ye, z=0+offset, speed=speed, wait=True)
                ## 直上に移動して終了
                self.move_arm(anchor="big_blade", x=pos_x, y=ye, z=2+offset, speed=120, wait=True)
            self.move_arm(anchor="big_blade", x=pos_x, y=ye, z=6+offset, speed=120, wait=True)



    def make_mound_bull(self):
        """土砂マウンドを作成する"""

        self.set_tool(attachment="big_blade")
        #input("attach BIG BLADE, then press ENTER...")


        #基礎マウンドの土砂を撒き出し
        # wipe_zengo(xs=-11, xe=1, ys=-15, ye=8, offset=self.mound_height, width=self.big_blade_width*(np.cos(np.radians(20)))*(3/4), speed=100, make_mound=False, roll=-30)
        
        #マウンド右端
        #wipe_side(xs=0, xe=3, ys=2, ye=-14, z=0, width=self.big_blade_width*3/4, speed=100)
        #マウンド右端を一気に掃き出し
        #wipe_zengo(xs=0+self.big_blade_width*1/2, xe=1+self.big_blade_width*1/2, ys=-15, ye=10, offset=0, width=0.5, speed=150, make_mound=False, roll=-30)

        #へりと目標範囲を作る
        # wipe_zengo(xs=-12, xe=1, ys=0, ye=8, offset=0, width=self.big_blade_width/2, speed=150, make_mound=True)


        #へりと目標範囲を作る
        self.wipe_forward(xs=-12, xe=1, ys=-13, ye=8, offset=0, width=self.big_blade_width, speed=150, make_mound=True)
        self.wipe_zengo(xs=-12, xe=1, ys=11, ye=-13, offset=0, width=self.big_blade_width, speed=150, make_mound=True)
        self.wipe_zengo(xs=-12, xe=1, ys=11, ye=-13, offset=0, width=self.big_blade_width/2, speed=150, make_mound=True, reverse_x=True)
        #マウンド右端
        self.wipe_side(xs=0, xe=3, ys=2, ye=-9, z=0, width=self.big_blade_width*3/4, speed=100)
        # マウンド右端を一気に掃き出し
        self.wipe_zengo(xs=0+self.big_blade_width*1/2, xe=0.1+self.big_blade_width*1/2, ys=11, ye=-13, offset=0, width=0.5, speed=150, make_mound=False, roll=50)

        self.safe_reset()


    def wipe_out(self):
        """
        土砂をz=0ですべて掃き出す
        """
        self.set_tool(attachment="big_blade")
        self.wipe_zengo(xs=-12, xe=1, ys=9, ye=-13, offset=0, width=self.big_blade_width/2, speed=90, make_mound=False, reverse_x=True)
        self.safe_reset()

    def wipe_out_middle(self,offset=1.7):
        """
        土砂をz=middleで掃き出す
        """
        self.set_tool(attachment="big_blade")
        self.wipe_zengo(xs=-12, xe=1, ys=9, ye=-13, offset=offset, width=self.big_blade_width/2, speed=90, make_mound=False, reverse_x=True)
        self.safe_reset()

    def make_point(self, x, y):
        self.set_tool(attachment="blade")
        blade_tick=self.blade_tick*0.001/self.scale
        self.move_arm(anchor="bladeC", x=x, y=y, z=self.mound_height, speed=200, roll=45, wait=True)
        self.move_arm(anchor="bladeC", x=x, y=y, z=-0.4, speed=50, roll=45, wait=True)
        self.move_arm(anchor="bladeC", x=x, y=y, z=self.mound_height, speed=200, roll=45, wait=True)
        self.move_arm(anchor="bladeC", x=x, y=y, z=self.mound_height, speed=200, roll=-45, wait=True)
        self.move_arm(anchor="bladeC", x=x, y=y, z=-0.4, speed=50, roll=-45, wait=True)
        self.move_arm(anchor="bladeC", x=x, y=y, z=self.mound_height, speed=200, roll=-45, wait=True)
    
    def make_cross(self, x, y):
        self.set_tool(attachment="big_blade")
        
        self.move_arm(anchor="big_blade", x=x, y=y, z=self.mound_height, speed=200, roll=0, wait=True)
        self.move_arm(anchor="big_blade", x=x, y=y, z=-0.65, speed=30, roll=0, wait=True)
        self.move_arm(anchor="big_blade", x=x, y=y, z=self.mound_height, speed=30, roll=0, wait=True)
        
        self.move_arm(anchor="big_blade", x=x, y=y, z=self.mound_height, speed=200, roll=90, wait=True)
        self.move_arm(anchor="big_blade", x=x, y=y, z=-0.65, speed=30, roll=90, wait=True)
        self.move_arm(anchor="big_blade", x=x, y=y, z=self.mound_height, speed=30, roll=90, wait=True)


    def make_square(self, x1, y1, x2, y2):
        self.set_tool(attachment="blade")
        angle = np.degrees(np.arctan2(abs(y2-y1), abs(x2-x1)))
        print("angle:",angle)
        
        self.move_arm(anchor="bladeC", x=x1, y=y1, z=self.mound_height, speed=200, roll=angle, wait=True)
        self.move_arm(anchor="bladeC", x=x1, y=y1, z=-0.65, speed=50, roll=angle, wait=True)
        self.move_arm(anchor="bladeC", x=x2, y=y2, z=-0.65, speed=50, roll=angle, wait=True)
        self.move_arm(anchor="bladeC", x=x2, y=y2, z=self.mound_height, speed=200, roll=angle, wait=True)
        

    def setup_sand_pool(self):
        self.set_tool(attachment="big_blade")

        # ブレードの向きを設定
        self.arm_api.set_position(225, 0, 330, -180, 0, 90, speed=400,wait=True)
        # 始点に移動
        self.arm_api.set_position(225, 150, 330, -180, 0, 90, speed=150, wait=True)
        self.arm_api.set_position(225, 150, 200, -180, 0, 90, speed=50, wait=True)
        # 均しながら終点へ移動
        self.arm_api.set_position(225, 0, 240, -180, 0, 90, speed=50, wait=True)
        self.arm_api.set_position(225, 0, 350, -180, 0, 90, speed=150, wait=True)

        # 始点に移動
        self.arm_api.set_position(225, 140, 200, -180, 20, 90, speed=100, wait=True)
        # 均しながら終点へ移動
        self.arm_api.set_position(225, 130, 200, -180, 24, 90, speed=80, wait=True)
        self.arm_api.set_position(225, 118, 200, -180, 24, 90, speed=80, wait=True)
        self.arm_api.set_position(225, -20, 260, -180, 24, 90, speed=80, wait=True)

        # 体制を立て直す
        self.arm_api.set_position(225, 20, 330, -180, 0, 90, speed=80, wait=True)
        self.arm_api.set_position(225, 20, 330, -180, 0, 0, speed=400, wait=True)

        # # 始点に移動
        # self.arm_api.set_position(225, 130, 330, -180, 0, 90, speed=150, wait=True)
        # self.arm_api.set_position(225, 130, 220, -180, 0, 90, speed=50, wait=True)
        # # 均しながら終点へ移動
        # self.arm_api.set_position(225, 0, 220, -180, 0, 90, speed=50, wait=True)
        # self.arm_api.set_position(225, 0, 330, -180, 0, 90, speed=150, wait=True)


    def scoop_sand(self, surikiri=True):

        self.set_tool(attachment="shovel")

        self.arm_api.set_position(245, -3, 450, 180, 0, 0, speed=100, wait=True)
        self.arm_api.set_position(245, 45, 325, -140, 0, 0, speed=100, wait=True)

        # すくう
        self.arm_api.set_position(245, -35, 280, -140, 0, 0, speed=40, wait=True)
        self.arm_api.set_position(245, -20, 270, -150, 0, 0, speed=40, wait=True)
        self.arm_api.set_position(245, -40, 265, -160, 0, 0, speed=40, wait=True)
        self.arm_api.set_position(245, -40, 265, -170, 0, 0, speed=40, wait=True)
        self.arm_api.set_position(245, -40, 260, -180, 0, 0, speed=40, wait=True)
        self.arm_api.set_position(245, -10, 265, 140, 0, 0, speed=40, wait=True)

        if surikiri: # すりきり
            self.arm_api.set_position(227, 65, 294, 140, 0, 0, speed=10, wait=True)
            
            self.arm_api.set_position(227, -15, 294, 140, 0, 0, speed=20, wait=True)
            self.arm_api.set_position(227, -15, 275, 140, 0, 0, speed=100, wait=True)
        
        # 終了動作
        self.arm_api.set_position(265, 120, 275, 140, 0, 0, speed=150, wait=True)

    def place_sand(self, x=-6, y=-4.25):


        diff_x = x + 6.0
        diff_y = y + 4.25
        # print(f"diffx, diffy : {diff_x}, {diff_y}")

        diff_X = diff_y * 1000 * self.scale
        diff_Y = -diff_x * 1000 * self.scale
        # print(f"diff_X, diff_Y : {diff_X}, {diff_Y}")

        offset_X = self.csvconfig.get_param("pile_motion_offset_X")
        offset_Y = self.csvconfig.get_param("pile_motion_offset_Y")

        self.set_tool(attachment="shovel")  

        # 土砂山配置箇所へ移動
        # self.arm_api.set_position(450+diff_X+offset_X, 100+diff_Y+offset_Y, 350, 140, 0, 0, speed=150, wait=True)
        # self.arm_api.set_position(670+diff_X+offset_X, 170+diff_Y+offset_Y, 360, 140, 0, -4, speed=100, wait=True)

        # 置く
        # self.arm_api.set_position(265+diff_X+offset_X, 120+diff_Y+offset_Y, 275, 140, 0, 0, speed=200, wait=True)
        
        self.arm_api.set_position(580+diff_X+offset_X, 200+diff_Y+offset_Y, 380, 130, 0, 0, speed=140, wait=True)#配置座標上に移動
        self.arm_api.set_position(520+diff_X+offset_X, 220+diff_Y+offset_Y, 360, 145, 20, 2, speed=60, wait=True)#ちょっと傾ける
        self.arm_api.set_position(545+diff_X+offset_X, 220+diff_Y+offset_Y, 366, 155, 30, 5, speed=40, wait=True)#置く
        self.arm_api.set_position(588+diff_X+offset_X, 166+diff_Y+offset_Y, 422, -167, 35, 20, speed=40, wait=True)
        self.arm_api.set_position(595+diff_X+offset_X, 140+diff_Y+offset_Y, 437, -154, 32, 26, speed=40, wait=True)
        self.arm_api.set_position(595+diff_X+offset_X, 60+diff_Y+offset_Y, 457, -133, 20, 36, speed=40, wait=True)
        # # time.sleep(2)

        # safe_reset
        self.safe_reset()

    def place_sand_start(self, x, y):
        """土砂山を配置する。[x, y]の場所に漏斗を配置する"""
        print("PLACE SAND START")
        self.set_tool(attachment="none") 
        self.move_arm(anchor="funnel", x=x, y=y, z=4, roll=0, speed=100, wait=True)

    def place_sand_end(self, x, y):
        """土砂山を配置する。漏斗を元に戻す"""
        print("PLACE SAND END")
        self.safe_reset()

    def place_sub_sand(self):
        self.set_tool(attachment="shovel")
        #すくった土砂を一部落とすことで、毎回均一な量を確保（40-50ml）
        self.arm_api.set_position(265, 120+60, 400, -155, 0, 0, speed=40, wait=True)
        time.sleep(1)
        self.arm_api.set_position(265, 120+60, 400, 160, 0, 0, speed=50, wait=True)
        #始点に移動
        self.arm_api.set_position(700, 60+60, 400, 160, 0, 0, speed=100, wait=True)
        #傾き開始
        self.arm_api.set_position(710, -60+60, 420, -168, -33, -25, speed=50, wait=True)
        #傾きながら砂を落とす
        self.arm_api.set_position(710, 100+60, 420, -138, -16, -38, speed=50, wait=True)
        time.sleep(1)
        #姿勢を直して終了
        self.arm_api.set_position(680, 100+60, 420, 180, 0, 0, speed=100, wait=True)
        self.safe_reset()

    def execute_route(self, route):
        """
        routeに沿って撒き出しを実行する
        route: [xs, xe, ys, ye, z, tilt]
        !!! tilt未実装
        """
        print(route)
        self.set_tool(attachment="blade")

        ## 撒き出し方向に対してブレードが垂直になるように角度を算出
        s = np.array([route[0], route[2], route[4]]) ## 始点座標 x, y, z
        e = np.array([route[1], route[3], route[4]]) ## 終点座標 x, y, z

        if s[0] == e[0]: #xs = xe
            angle = 0
        elif s[0] > e[0]: #xs > xe
            angle = 90-self.calc_arccos(s, e)
        else:
            angle = self.calc_arccos(s, e)-90
        
        # print(route[0], s, e, angle)

        ## まず始点の3m(=60mm)直上に移動
        self.move_arm(anchor="bladeR", x=s[0], y=s[1], z=s[2]+5, roll=angle, speed=100, wait=True)
        ## 始点にスタンバイ
        self.move_arm(anchor="bladeR", x=s[0], y=s[1], z=s[2], roll=angle, speed=100, wait=True)
        ## 終点へ向けて撒き出し
        self.move_arm(anchor="bladeR", x=e[0], y=e[1], z=e[2], roll=angle, speed=50, wait=True)
        ## 終点の直上3m(=60mm)に移動して終了
        self.move_arm(anchor="bladeR", x=e[0], y=e[1], z=e[2]+5, roll=0, speed=100, wait=True)

    def move_bucket(self,  x, y, z, roll=0, speed=10, wait=True, pitch=0, radius = -1):
        bucket_X, bucket_Y, bucket_Z = self.corrd_xyz2XYZ(x, y, z)
        self.arm_api.set_position(*[bucket_X, bucket_Y, bucket_Z, -180, pitch, roll], speed=speed, wait=wait, radius = radius)

    def enable_tcp(self):
        self.enable_bucket_tcp() 
        self.wait_arm_stop()

    def disable_tcp(self):
        self.disable_bucket_tcp()
        self.wait_arm_stop()



    def trajectory_test(self, trajectory, speed=50):
        self.set_tool(attachment="bucket") 

        if not trajectory or len(trajectory) < 2:
            print("軌道データが不足しています")
            return
        
        if trajectory[0][0] == trajectory[-1][0]: #xs = xe
            angle = 0
        elif trajectory[0][0] > trajectory[-1][0]: #xs > xe
            angle = -(90-self.calc_arccos(np.array(trajectory[0]), np.array(trajectory[-1])))
        else:
            angle = -(self.calc_arccos(np.array(trajectory[0]), np.array(trajectory[-1]))-90)
        base_z = trajectory[0][2]

        wrist_trajectory = []

        self.move_arm(anchor='bucket', x=trajectory[0][0], y=trajectory[0][1]+0.5, z=trajectory[0][2]+5, roll=angle, speed=100, wait=True)
        self.enable_bucket_wrist_tcp() 

        for i, pt in enumerate(trajectory):
            x_tip, y_tip, z_tip = pt

            current_pitch = -3*(5-i)

            dx, dy, dz = self.corrd_bucket2wristxyz(current_pitch, angle)

            x_wrist = x_tip - dx
            y_wrist = y_tip - dy 
            z_wrist = z_tip + dz

            # print(z_wrist)

            wrist_trajectory.append({
                "x": x_wrist,
                "y": y_wrist,
                "z": z_wrist,
                "pitch": current_pitch
            })
            if i >5:
                break

        self.move_bucket(x=wrist_trajectory[0]["x"], y=wrist_trajectory[0]["y"]+1.5, z=wrist_trajectory[0]["z"]-0.8, roll=angle, pitch=wrist_trajectory[0]["pitch"], speed=50, radius=2,wait = True)
        self.wait_arm_stop()
        self.wait_arm_stop()

        # -0.826

        #2点間水平
        self.move_bucket(x=wrist_trajectory[0]["x"], y=wrist_trajectory[0]["y"]+1.1, z=wrist_trajectory[0]["z"]-0.8, roll=angle, pitch=wrist_trajectory[0]["pitch"], speed=20, radius=-1,wait = True)
        self.move_bucket(x=wrist_trajectory[-1]["x"], y=wrist_trajectory[-1]["y"]-0.5, z=wrist_trajectory[-1]["z"]-0.8, roll=angle, pitch=wrist_trajectory[-1]["pitch"], speed=20, radius=-1,wait = True)

        #巻き込み
        self.move_bucket(x=wrist_trajectory[-1]["x"], y=wrist_trajectory[-1]["y"]-0.5, z=wrist_trajectory[-1]["z"]-0.8, roll=angle, pitch=60, speed=120, radius=-1,wait = True)

        self.disable_tcp()
        self.move_arm(anchor='bucket', x=trajectory[-1][0], y=trajectory[-1][1], z=trajectory[-1][2]+5, roll=angle, pitch=60, speed=100, wait=True)
        self.wait_arm_stop()

        print("軌道の実行が完了しました。")
        time.sleep(1)



    def auto_scoop_excavation(self, path, scoop_start_len, pitch_s=None, pitch_e=None, mode = "level"):
        self.set_tool(attachment="bucket") 
        # mode = "scoop", "level"

        s = np.array([path[0], path[2], path[4]]) ## 始点座標 x, y, z
        e = np.array([path[1], path[3], path[4]]) ## 終点座標 x, y, z

        if s[0] == e[0]: #xs = xe
            angle = 0
        elif s[0] > e[0]: #xs > xe
            angle = -(90-self.calc_arccos(s, e))
        else:
            angle = -(self.calc_arccos(s, e)-90)

        d_angle = np.deg2rad(angle)

        if scoop_start_len == None:
            scoop_start_len = 1
        
        e_str = [(s[0] + scoop_start_len * np.sin(d_angle)), (s[1] - scoop_start_len * np.cos(d_angle)), path[4]]
        if pitch_s==None:
            pitch_s = -10
        if pitch_e==None:
            pitch_e = 60
        self.move_arm(anchor='bucket', x=s[0], y=s[1]+0.5, z=s[2]+5, roll=angle, speed=100, wait=True)

        # self.move_bucket(x=s[0], y=s[1]+0.5, z=s[2], roll=angle, pitch=pitch_s, speed=50, wait = True)
        self.wait_arm_stop(t=0.5)

        if mode == "tamura":
            self.penetrate(s, pitch_s, angle)
            self.enable_bucket_blade_tcp() 
            self.move_bucket(x=s[0], y=s[1], z=s[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            # self.move_bucket(x=e_str[0], y=e_str[1], z=e_str[2], roll=angle, pitch=0, speed=20, wait = True)
            self.move_bucket(x=e[0], y=e[1], z=e[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            pitch_now = pitch_s   

        #2点間水平
        if mode == "level":
            self.penetrate(s, pitch_s, angle)
            self.enable_bucket_blade_tcp() 
            self.move_bucket(x=s[0], y=s[1], z=s[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            # self.move_bucket(x=e_str[0], y=e_str[1], z=e_str[2], roll=angle, pitch=0, speed=20, wait = True)
            self.move_bucket(x=e[0], y=e[1], z=e[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            pitch_now = pitch_s

        #巻き込みのみ　※pathは手首の位置!!!
        if mode == "scoop":
            self.enable_bucket_wrist_tcp() 
            self.move_bucket(x=s[0], y=s[1], z=s[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            self.move_bucket(x=s[0], y=s[1]-1.5, z=s[2], roll=angle, pitch=pitch_e, speed=120, wait = True)
            pitch_now = pitch_e

        #水平→巻き込み
        if mode == "level_scoop":
            # 水平区間の終点では刃先が pitch_s の姿勢にある。手首中心は
            # この姿勢での刃先→手首オフセットから求め、巻き込み中は固定する。
            # 軸方向: 実機X←シミュレータy、実機Y←-シミュレータx。
            pitch_rad = np.deg2rad(pitch_s)
            blade_to_wrist_x_mm = self.bucket_wrist_X_offset - self.bucket_blade_X_offset
            blade_to_wrist_z_mm = self.bucket_wrist_Z_offset - self.bucket_blade_Z_offset
            wrist_back_mm = (blade_to_wrist_x_mm * np.cos(pitch_rad)
                             + blade_to_wrist_z_mm * np.sin(pitch_rad))
            wrist_up_mm = (blade_to_wrist_z_mm * np.cos(pitch_rad)
                           - blade_to_wrist_x_mm * np.sin(pitch_rad))
            wrist_back = wrist_back_mm / (1000 * self.scale)
            wrist_up = wrist_up_mm / (1000 * self.scale)
            wrist_x = e_str[0] - wrist_back * np.sin(d_angle)
            wrist_y = e_str[1] + wrist_back * np.cos(d_angle)
            wrist_z = e_str[2] + wrist_up

            def log_level_scoop_pose(stage, tcp, xyz, pitch):
                """停止後の実測姿勢を、現在有効なTCPを明示して表示する。"""
                target_xyz = np.asarray(self.corrd_xyz2XYZ(*xyz), dtype=float)
                target_rpy = np.array([-180.0, pitch, angle], dtype=float)
                fmt = lambda values: "[" + ", ".join(f"{value:.3f}" for value in values) + "]"

                print(f"[level_scoop/{stage}] tcp={tcp} "
                    f"target_sim_xyz_m={fmt(xyz)} "
                    f"target_arm_xyz_mm={fmt(target_xyz)} "
                    f"target_arm_rpy_deg={fmt(target_rpy)}")

                try:
                    code, position = self.arm_api.get_position(is_radian=False)
                    if code == 0 and position is not None and len(position) >= 6:
                        actual = np.asarray(position[:6], dtype=float)
                        print(f"[level_scoop/{stage}] actual_tcp_xyz_mm={fmt(actual[:3])} "
                            f"actual_tcp_rpy_deg={fmt(actual[3:6])} "
                            f"xyz_error_mm={fmt(actual[:3] - target_xyz)}")
                    else:
                        print(f"[level_scoop/{stage}] get_position failed: "
                            f"code={code}, data={position!r}")
                except Exception as exc:
                    print(f"[level_scoop/{stage}] get_position failed: {exc!r}")

                try:
                    # is_real=True で、指令関節角ではなく実関節状態を取得する。
                    code, joint_angles = self.arm_api.get_servo_angle(
                        is_radian=False, is_real=True)
                    if code == 0 and joint_angles is not None:
                        print(f"[level_scoop/{stage}] joint_angles_deg={fmt(joint_angles)}")
                    else:
                        print(f"[level_scoop/{stage}] get_servo_angle failed: "
                            f"code={code}, data={joint_angles!r}")
                except Exception as exc:
                    print(f"[level_scoop/{stage}] get_servo_angle failed: {exc!r}")

            self.enable_bucket_blade_tcp()
            self.move_bucket(x=s[0], y=s[1], z=s[2],
                            roll=angle, pitch=pitch_s, speed=20, wait=True)
            log_level_scoop_pose("start", "blade", s, pitch_s)
            # quit()
            self.move_bucket(x=e_str[0], y=e_str[1], z=e_str[2],
                            roll=angle, pitch=pitch_s, speed=20, wait=True)
            log_level_scoop_pose("straight_end", "blade", e_str, pitch_s)

            self.enable_bucket_wrist_tcp()
            self.move_bucket(x=wrist_x, y=wrist_y, z=wrist_z,
                            roll=angle, pitch=pitch_s, speed=20, wait=True)
            self.move_bucket(x=wrist_x, y=wrist_y, z=wrist_z,
                            roll=angle, pitch=pitch_e, speed=120, wait=True)
            log_level_scoop_pose("curl_end", "wrist",
                                (wrist_x, wrist_y, wrist_z), pitch_e)
            pitch_now = pitch_e

        # 持ち上げ
        self.disable_tcp()
        self.move_arm(anchor='bucket', x=e[0], y=e[1], z=4, roll=angle, pitch=pitch_now, speed=100, wait=True)
        self.wait_arm_stop(5)

        print("軌道の実行が完了しました。")
        time.sleep(1)

    def penetrate(self,s, pitch_s, angle):
        ## バケット差し込みの動作関数　経路の始点に手首の回転で移動。
        ## [注意]　auto_scoop_excavation内での使用を目的とする.座標系に注意
        y_wrist = -self.bucket_blade_X_offset/(1000*self.scale)
        z_wrist = -(self.bucket_blade_Z_offset - self.bucket_wrist_Z_offset)/(1000*self.scale)
        self.set_tool(attachment="bucket") 
        self.enable_bucket_blade_tcp() 
        self.move_bucket(x=s[0], y=s[1], z=s[2], roll=angle, pitch=pitch_s-5, speed=20, wait = True)
        self.move_bucket(x=s[0], y=s[1], z=s[2] , roll=angle, pitch=pitch_s, speed=80, wait = True)
        self.disable_tcp()

    def auto_scoop_excavation_back(self, path, scoop_start_len, pitch_s=None,pitch_mid = None, pitch_e=None, mode = "level_scoop", wrist_forward = 0.0,arc_radius = 2.0):
        self.set_tool(attachment="bucket") 
        # mode = "scoop", "level"

        s = np.array([path[0], path[2], path[4]]) ## 始点座標 x, y, z
        e = np.array([path[1], path[3], path[4]]) ## 終点座標 x, y, z

        if s[0] == e[0]: #xs = xe
            angle = 0
        elif s[0] > e[0]: #xs > xe
            angle = -(90-self.calc_arccos(s, e))
        else:
            angle = -(self.calc_arccos(s, e)-90)

        d_angle = np.deg2rad(angle)

        if scoop_start_len == None:
            scoop_start_len = 3
        
        e_str = [(s[0] + scoop_start_len * np.sin(d_angle)), (s[1] - scoop_start_len * np.cos(d_angle)), path[4]]
        if pitch_s==None:
            pitch_s = -10
        if pitch_e==None:
            pitch_e = 60
        if pitch_mid==None:
            pitch_mid = pitch_e-15
        y_wrist = -self.bucket_blade_X_offset/(1000*self.scale)
        z_wrist = -(self.bucket_blade_Z_offset - self.bucket_wrist_Z_offset)/(1000*self.scale)

        self.move_arm(anchor='bucket', x=s[0], y=s[1]+0.5, z=s[2]+5, roll=angle, speed=100, wait=True)

        # self.move_bucket(x=s[0], y=s[1]+0.5, z=s[2], roll=angle, pitch=pitch_s, speed=50, wait = True)
        self.wait_arm_stop(t=0.5)

        if mode == "tamura":
            self.penetrate(s, pitch_s, angle)
            self.enable_bucket_blade_tcp() 
            self.move_bucket(x=s[0], y=s[1], z=s[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            # self.move_bucket(x=e_str[0], y=e_str[1], z=e_str[2], roll=angle, pitch=0, speed=20, wait = True)
            self.move_bucket(x=e[0], y=e[1], z=e[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            pitch_now = pitch_s

        #2点間水平
        if mode == "level":
            self.penetrate(s, pitch_s, angle)
            self.enable_bucket_blade_tcp() 
            self.move_bucket(x=s[0], y=s[1], z=s[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            # self.move_bucket(x=e_str[0], y=e_str[1], z=e_str[2], roll=angle, pitch=0, speed=20, wait = True)
            self.move_bucket(x=e[0], y=e[1], z=e[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            pitch_now = pitch_s

        #巻き込みのみ　※pathは手首の位置!!!
        if mode == "scoop":
            self.enable_bucket_wrist_tcp() 
            self.move_bucket(x=s[0], y=s[1], z=s[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            time.sleep(0.5)
            self.move_bucket(x=s[0], y=s[1]-wrist_forward, z=s[2], roll=angle, pitch=pitch_e, speed=120, wait = True)
            pitch_now = pitch_e

        #水平→巻き込み
        if mode == "level_scoop":
            self.penetrate(s, pitch_s, angle)
            self.enable_bucket_blade_tcp() 
            self.move_bucket(x=s[0], y=s[1], z=s[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            self.move_bucket(x=e_str[0], y=e_str[1], z=s[2] , roll=angle, pitch=0, speed=20, wait = True)
            self.enable_bucket_wrist_tcp() 
            self.move_bucket(x=e_str[0], y=e_str[1]+y_wrist, z=e_str[2]+z_wrist, roll=angle, pitch=pitch_mid, speed=40, wait = True)
            self.move_bucket(x=e_str[0]-0.4*np.sin(d_angle), y=e_str[1]+y_wrist+0.4*np.cos(d_angle), z=e_str[2]+z_wrist, roll=angle, pitch=pitch_mid, speed=20, wait = True)
            self.move_bucket(x=e_str[0]-0.1*np.sin(d_angle), y=e_str[1]+y_wrist+0.1*np.cos(d_angle), z=e_str[2]+z_wrist+0.4, roll=angle, pitch=pitch_e-5, speed=20, wait = True)
            pitch_now = pitch_e
        
        if mode == "inoue":
            self.penetrate(s, pitch_s, angle)
            self.enable_bucket_blade_tcp()
            self.move_bucket(x=s[0], y=s[1], z=s[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            curl_start_x = s[0] + (2/3) * (e[0] - s[0])
            curl_start_y = s[1] + (2/3) * (e[1] - s[1])
            self.move_bucket(x=curl_start_x, y=curl_start_y, z=s[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            self.enable_bucket_wrist_tcp()
            self.move_bucket(x=e[0]+wrist_forward*np.sin(d_angle), y=e[1]+y_wrist-wrist_forward*np.cos(d_angle), z=e[2]+z_wrist+0.4, roll=angle, pitch=pitch_e, speed=40, wait = True)
            pitch_now = pitch_e

        if mode == "inoue_arc":
            self.penetrate(s, pitch_s, angle)
            self.enable_bucket_blade_tcp()
            self.move_bucket(x=s[0], y=s[1], z=s[2], roll=angle, pitch=pitch_s, speed=20, wait = True)
            self.move_bucket(x=e_str[0], y=e_str[1], z=s[2], roll=angle, pitch=pitch_s, speed=20, wait = False, radius=2)
            n_arc = 15
            for i in range(1, n_arc+1):
                phi = (np.pi/2) * i/n_arc
                forward = arc_radius * np.sin(phi)
                arc_x = e_str[0] + forward * np.sin(d_angle)
                arc_y = e_str[1] - forward * np.cos(d_angle)
                arc_z = s[2] + arc_radius * (1 - np.cos(phi))
                arc_pitch = pitch_s + (pitch_e - pitch_s) * i/n_arc
                is_last = (i == n_arc)
                self.move_bucket(x=arc_x, y=arc_y, z=arc_z, roll=angle, pitch=arc_pitch, speed=30, wait = is_last, radius=-1 if is_last else 2)
            pitch_now = pitch_e
            # 下の共通の持ち上げでヘッドが真上に動くよう、持ち上げ先eを円弧終点でのヘッドの位置に合わせる
            # (eが経路の終点のままだと、持ち上げながらバケットが機体側へ大きく水平移動する)
            pitch_e_rad = np.deg2rad(pitch_e)
            head_back = (-self.bucket_blade_X_offset*np.cos(pitch_e_rad) - self.bucket_blade_Z_offset*np.sin(pitch_e_rad))/(1000*self.scale)
            e = np.array([arc_x - head_back*np.sin(d_angle), arc_y + head_back*np.cos(d_angle) - y_wrist, s[2]])

        # 持ち上げ
        self.disable_tcp()
        self.move_arm(anchor='bucket', x=e[0], y=e[1], z=4, roll=angle, pitch=pitch_now, speed=40, wait=True)
        self.wait_arm_stop(5)

        print("軌道の実行が完了しました。")
        time.sleep(1)

    """
    直線→掬い取り
    （生成AI作成）
    """

    def curl_excavation(self, path, l_c, pitch_s=0, opening_angle_deg=55.0,
                        curl_R=1.3, curl_angle_deg=90.0, n_curl=10,
                        speed_line=60, speed_curl=100, lift_z=4.0, z_offset=0.0):

        self.set_tool(attachment="bucket")

        z = path[4] + z_offset
        s = np.array([path[0], path[2], z])  ## 始点 (刃先)
        e = np.array([path[1], path[3], z])  ## 終点 (機体位置)
        L = float(np.hypot(e[0] - s[0], e[1] - s[1]))
        if L < 1e-6:
            print("[curl_excavation] 経路長0のためスキップ")
            return None

        ## バケットの向き (auto_scoop_excavation_back と同じ式)
        if s[0] == e[0]:
            angle = 0
        elif s[0] > e[0]:
            angle = -(90 - self.calc_arccos(s, e))
        else:
            angle = -(self.calc_arccos(s, e) - 90)

        u = (e[:2] - s[:2]) / L            ## 進行方向の単位ベクトル
        lc = float(np.clip(l_c, 0.0, L))
        c = s[:2] + lc * u                 ## 巻き込み開始点 (刃先)
        remaining = L - lc                 ## 巻き込み開始点から機体位置までの距離

        ## 巻き込み部: 刃先の円弧とピッチ (同じ比率で進める)
        phi_end = math.radians(min(curl_angle_deg, 90.0))
        phis = np.linspace(0.0, phi_end, n_curl + 1)[1:]

        # advance = np.minimum(curl_R * np.sin(phis), remaining)
        # rise = curl_R * (1.0 - np.cos(phis))
        advance = np.minimum(curl_R * np.sin(phis) + 0 * phis / phi_end, remaining)   # +1.0 m 手前に引く
        rise = 1.0 * curl_R * (1.0 - np.cos(phis))   


        pitches = pitch_s + opening_angle_deg * phis / phi_end
        pitch_e = pitch_s + opening_angle_deg

        print(f"[curl_excavation] L={L:.2f} l_c={lc:.2f} remaining={remaining:.2f} "
              f"advance={advance[-1]:.2f} rise={rise[-1]:.2f} pitch {pitch_s}->{pitch_e:.1f}")

        ## 始点の手前上空へ
        a0 = s[:2] - 0.5 * u
        self.move_arm(anchor='bucket', x=a0[0], y=a0[1], z=z + 5, roll=angle, speed=100, wait=True)
        self.wait_arm_stop(t=0.5)

        ## 差し込み -> 直線掘削 (姿勢一定の平行移動)
        self.penetrate(s, pitch_s, angle)
        self.enable_bucket_blade_tcp()
        self.move_bucket(x=s[0], y=s[1], z=z, roll=angle, pitch=pitch_s, speed=speed_line, wait=True)
        # if lc > 1e-3:
        #     self.move_bucket(x=c[0], y=c[1], z=z, roll=angle, pitch=pitch_s, speed=speed_line, wait=True)

        if lc > 1e-3:
            self.move_bucket(x=c[0], y=c[1], z=z, roll=angle, pitch=pitch_s, speed=speed_line,
                             radius=5, wait=False)   # 止まらずに巻き込みへつなぐ

        ## 巻き込み (刃先円弧 + ピッチ回転)。途中点はブレンド(radius)でつなぐ
        for k in range(len(phis)):
            last = (k == len(phis) - 1)
            p = c + advance[k] * u
            self.move_bucket(x=p[0], y=p[1], z=z + rise[k], roll=angle, pitch=float(pitches[k]),
                             speed=speed_curl, radius=-1 if last else 2, wait=last)
        self.wait_arm_stop()

        ## 持ち上げ: 姿勢(開口部の角度)と水平位置を保ったまま、真上に相対移動
        code = self.arm_api.set_position(z=150, relative=True, speed=40, wait=True)   # +150 mm
        if code != 0:
            print(f"[curl_excavation] 持ち上げで失敗 (code={code})")
            return None
        self.disable_tcp()

        print("軌道の実行が完了しました。")
        time.sleep(1)
        return {"L": L, "l_c": lc, "pitch_e": float(pitch_e)}



    def execute_pitch_controlled_excavation(self, trajectory, speed=50):
        self.set_tool(attachment="bucket") 

        if not trajectory or len(trajectory) < 2:
            print("軌道データが不足しています")
            return
        
        if trajectory[0][0] == trajectory[-1][0]: #xs = xe
            angle = 0
        elif trajectory[0][0] > trajectory[-1][0]: #xs > xe
            angle = 90-self.calc_arccos(np.array(trajectory[0]), np.array(trajectory[-1]))
        else:
            angle = self.calc_arccos(np.array(trajectory[0]), np.array(trajectory[-1]))-90
        base_z = trajectory[0][2]
        total_points = len(trajectory)
        
        # 巻き込みを開始するインデックスを決定する
        curve_start_idx = total_points - 1 # 初期値は最後
        
        # 【追加設定】軌道の残り何ポイントになったら強制的に巻き込みを始めるか
        # 例：最後の5ポイント（軌道の長さによって調整してください）
        force_curl_remaining_pts = 2 
        
        for i, pt in enumerate(trajectory):
            # トリガーA: Z座標が上昇したか？（容量7割達成）
            z_rising = pt[2] > base_z
            
            # トリガーB: 軌道の終端に近づいたか？（強制終了ライン）
            approaching_end = (total_points - i) <= force_curl_remaining_pts
            
            if z_rising or approaching_end:
                curve_start_idx = i
                break
                
        print(f"全 {total_points} 点中、Index {curve_start_idx} から手首の巻き込みを開始します。")

        total_curve_steps = (total_points - 1) - curve_start_idx
        total_str_steps = (total_points - 1) - total_curve_steps
        if total_curve_steps <= 0:
            total_curve_steps = 1 

        wrist_trajectory = []

        self.move_arm(anchor='bucket', x=trajectory[0][0], y=trajectory[0][1]+0.5, z=trajectory[0][2]+5, roll=angle, speed=100, wait=True)
        self.enable_bucket_wrist_tcp() 

        for i, pt in enumerate(trajectory):
            x_tip, y_tip, z_tip = pt

            # ピッチ生成
            if i <= curve_start_idx:
                current_pitch = -5
            else:
                progress = (i - curve_start_idx)/ total_curve_steps
                current_pitch = -5+ (50.0 - (-5)) * progress

            # ==================================
            # 手首位置を計算
            # ==================================
            dx, dy, dz = self.corrd_bucket2wristxyz(current_pitch, angle)

            x_wrist = x_tip - dx
            y_wrist = y_tip - dy 
            z_wrist = z_tip + dz+2.0

            # print(z_wrist)

            is_last = (i == total_points - 1)
            current_radius = -1 if is_last else 15
            current_wait = is_last

            wrist_trajectory.append({
                "x": x_wrist,
                "y": y_wrist,
                "z": z_wrist,
                "pitch": current_pitch
            })
            # if i >8:
            #     xlast, ylast, zlast = x_wrist, y_wrist, z_wrist
            #     break

        self.move_bucket(x=wrist_trajectory[0]["x"], y=wrist_trajectory[0]["y"]+0.5, z=wrist_trajectory[0]["z"], roll=angle, pitch=wrist_trajectory[0]["pitch"], speed=50, radius=2,wait = False)
        self.wait_arm_stop()

        for wp in wrist_trajectory:
            self.move_bucket(x=wp["x"], y=wp["y"], z=wp["z"], roll=angle, pitch=wp["pitch"], speed=50, radius=2,wait = False)

        # self.move_bucket(x=xlast, y=ylast-0.5, z=zlast+1.5, roll=angle, pitch=45, speed=50, radius=-1,)

        self.disable_tcp()
        self.move_arm(anchor='bucket', x=trajectory[-1][0], y=trajectory[-1][1], z=trajectory[-1][2]+5, roll=angle, pitch=45, speed=100, wait=True)
        self.wait_arm_stop()

        print("軌道の実行が完了しました。")
        time.sleep(1)
    
    def shovel_along_trajectory(self, trajectory):

        self.set_tool(attachment="bucket") 

        if not trajectory or len(trajectory) < 2:
            print("軌道データが不足しています")
            return
        
        if trajectory[0][0] == trajectory[-1][0]: #xs = xe
            angle = 0
        elif trajectory[0][0] > trajectory[-1][0]: #xs > xe
            angle = 90-self.calc_arccos(np.array(trajectory[0]), np.array(trajectory[-1]))
        else:
            angle = self.calc_arccos(np.array(trajectory[0]), np.array(trajectory[-1]))-90
        base_z = trajectory[0][2]
        total_points = len(trajectory)
        
        # 巻き込みを開始するインデックスを決定する
        curve_start_idx = total_points - 1 # 初期値は最後
        
        # 【追加設定】軌道の残り何ポイントになったら強制的に巻き込みを始めるか
        # 例：最後の5ポイント（軌道の長さによって調整してください）
        force_curl_remaining_pts = 2 
        
        for i, pt in enumerate(trajectory):
            # トリガーA: Z座標が上昇したか？（容量7割達成）
            z_rising = pt[2] > base_z
            
            # トリガーB: 軌道の終端に近づいたか？（強制終了ライン）
            approaching_end = (total_points - i) <= force_curl_remaining_pts
            
            if z_rising or approaching_end:
                curve_start_idx = i
                break
                
        print(f"全 {total_points} 点中、Index {curve_start_idx} から手首の巻き込みを開始します。")

        total_curve_steps = (total_points - 1) - curve_start_idx
        total_str_steps = (total_points - 1) - total_curve_steps
        if total_curve_steps <= 0:
            total_curve_steps = 1 

        self.enable_bucket_blade_tcp() 

        self.move_bucket(x=trajectory[0][0], y=trajectory[0][1], z=trajectory[0][2]+5, roll=angle, speed=100, wait=True)

        # 2. ループで軌道を連続送信
        for i, pt in enumerate(trajectory):
            x, y, z = pt
            
            if i <= curve_start_idx:
                # 水平区間：土に突き刺すための前傾角度
                current_pitch = 20.0
            else:
                # 曲線区間（または終端強制巻き込み）：+45度 から -45度 へ線形補間
                progress = (i - curve_start_idx) / total_curve_steps 
                current_pitch = 45.0 + (-45.0 - 45.0) * progress
            
            is_last = (i == total_points - 1)
            current_radius = 2.0
            current_wait = True if is_last else False

            self.move_bucket(x=x, y=y, z=z, roll=angle, pitch=current_pitch,  speed=70, wait=False, radius = current_radius) #radius=current_radius, wait=current_wait)
            
            # print(f"送信中 - Index {i}: Z={z:.1f}, Pitch={current_pitch:.1f}°")

        self.move_bucket(x=trajectory[-1][0], y=trajectory[-1][1], z=trajectory[-1][2]+5, roll=angle, pitch=-50, speed=100, wait=True)
        self.wait_arm_stop()
        self.disable_tcp()

        print("軌道の実行が完了しました。")
        time.sleep(1)

    def shovel_route(self, route, tcp):
        """
        routeに沿って掘削を実行する
        route: [xs, xe, ys, ye, z, tilt]
        !!! tilt未実装
        """
        print(route)
        self.set_tool(attachment="bucket") 
        ## 撒き出し方向に対してブレードが垂直になるように角度を算出
        s = np.array([route[0], route[2], route[4]]) ## 始点座標 x, y, z
        e = np.array([route[1], route[3], route[4]]) ## 終点座標 x, y, z

        if s[0] == e[0]: #xs = xe
            angle = 0
        elif s[0] > e[0]: #xs > xe
            angle = 90-self.calc_arccos(s, e)
        else:
            angle = self.calc_arccos(s, e)-90
        
        # print(route[0], s, e, angle)

        if tcp:
            self.enable_bucket_tcp() 

            #直線（TCPあり）
            # ## まず始点の3m(=60mm)直上に移動
            # self.move_bucket(anchor="bucket", x=s[0], y=s[1], z=s[2]+5, roll=angle, speed=100, wait=True)
            # ## 始点にスタンバイ
            # self.move_bucket(anchor="bucket", x=s[0], y=s[1], z=s[2], roll=angle, speed=100, wait=True)
            # ## 終点へ向けて撒き出し
            # self.move_bucket(anchor="bucket", x=e[0], y=e[1], z=e[2], roll=angle, speed=50, wait=True, pitch=-30)
            # ## 終点の直上3m(=60mm)に移動して終了
            # self.move_bucket(anchor="bucket", x=e[0], y=e[1], z=e[2]+5, roll=0, speed=100, wait=True)


            #曲線（TCPあり）
            ## まず始点の3m(=60mm)直上に移動
            self.move_bucket(anchor="bucket", x=s[0], y=s[1], z=s[2]+5, roll=angle, speed=100, wait=True)
            # 始点にスタンバイ
            self.move_bucket(anchor="bucket", x=s[0], y=s[1], z=s[2], roll=angle, speed=100, wait=True)
            ## 終点へ向けて撒き出し
            self.move_bucket(anchor="bucket", x=e[0], y=e[1]+0.5, z=e[2], roll=angle, speed=25, wait=True)

            self.move_bucket(anchor="bucket", x=e[0], y=e[1]+1.5, z=e[2]+0.25, roll=angle, speed=30, wait=True, pitch=-20)

            self.move_bucket(anchor="bucket", x=e[0], y=e[1]+2.0, z=e[2]+0.75, roll=angle, speed=30, wait=True, pitch=-45)

            ## 終点の直上3m(=60mm)に移動して終了
            self.move_bucket(anchor="bucket", x=e[0], y=e[1], z=e[2]+5, roll=0, speed=100, wait=True, pitch=-45)

            self.wait_arm_stop()
            self.disable_bucket_tcp()
        
        else:
            #直線（TCPなし）
            # まず始点の3m(=60mm)直上に移動
            self.move_arm(anchor="bucket", x=s[0], y=s[1], z=s[2]+5, roll=angle, speed=100, wait=True)
            ## 始点にスタンバイ
            self.move_arm(anchor="bucket", x=s[0], y=s[1], z=s[2], roll=angle, speed=100, wait=True)
            ## 終点へ向けて撒き出し
            self.move_arm(anchor="bucket", x=e[0], y=e[1], z=e[2], roll=angle, speed=50, wait=True, pitch=-30)
            ## 終点の直上3m(=60mm)に移動して終了
            self.move_arm(anchor="bucket", x=e[0], y=e[1], z=e[2]+5, roll=0, speed=100, wait=True)

            #曲線（TCPなし）
            ## まず始点の3m(=60mm)直上に移動
            # self.move_arm(anchor="bucket", x=s[0], y=s[1], z=s[2]+5, roll=angle, speed=100, wait=True)
            # # 始点にスタンバイ
            # self.move_arm(anchor="bucket", x=s[0], y=s[1], z=s[2], roll=angle, speed=100, wait=True)
            # ## 終点へ向けて撒き出し
            # self.move_arm(anchor="bucket", x=e[0], y=e[1]-2, z=e[2], roll=angle, speed=25, wait=True)

            # self.move_arm(anchor="bucket", x=e[0], y=e[1]-1, z=e[2]+0.25, roll=angle, speed=25, wait=True)

            # self.move_arm(anchor="bucket", x=e[0], y=e[1], z=e[2]+0.75, roll=angle, speed=25, wait=True)

            # ## 終点の直上3m(=60mm)に移動して終了
            # self.move_arm(anchor="bucket", x=e[0], y=e[1], z=e[2]+5, roll=0, speed=100, wait=True)

            self.wait_arm_stop()

    def shovel_trajectory(self, route, tcp):
        """
        routeに沿って掘削を実行する
        route: [xs, xe, ys, ye, z, tilt]
        !!! tilt未実装
        """
        print(route)
        self.set_tool(attachment="bucket") 
        ## 撒き出し方向に対してブレードが垂直になるように角度を算出
        s = np.array([route[0], route[2], route[4]]) ## 始点座標 x, y, z
        e = np.array([route[1], route[3], route[4]]) ## 終点座標 x, y, z

        if s[0] == e[0]: #xs = xe
            angle = 0
        elif s[0] > e[0]: #xs > xe
            angle = 90-self.calc_arccos(s, e)
        else:
            angle = self.calc_arccos(s, e)-90
        
        # print(route[0], s, e, angle)

        if tcp:
            self.enable_bucket_tcp() 

            #直線（TCPあり）
            # ## まず始点の3m(=60mm)直上に移動
            # self.move_bucket(anchor="bucket", x=s[0], y=s[1], z=s[2]+5, roll=angle, speed=100, wait=True)
            # ## 始点にスタンバイ
            # self.move_bucket(anchor="bucket", x=s[0], y=s[1], z=s[2], roll=angle, speed=100, wait=True)
            # ## 終点へ向けて撒き出し
            # self.move_bucket(anchor="bucket", x=e[0], y=e[1], z=e[2], roll=angle, speed=50, wait=True, pitch=-30)
            # ## 終点の直上3m(=60mm)に移動して終了
            # self.move_bucket(anchor="bucket", x=e[0], y=e[1], z=e[2]+5, roll=0, speed=100, wait=True)


            #曲線（TCPあり）
            ## まず始点の3m(=60mm)直上に移動
            self.move_bucket(anchor="bucket", x=s[0], y=s[1], z=s[2]+5, roll=angle, speed=100, wait=True)
            # 始点にスタンバイ
            self.move_bucket(anchor="bucket", x=s[0], y=s[1], z=s[2], roll=angle, speed=100, wait=True)
            ## 終点へ向けて撒き出し
            self.move_bucket(anchor="bucket", x=e[0], y=e[1]+0.5, z=e[2], roll=angle, speed=25, wait=True)

            self.move_bucket(anchor="bucket", x=e[0], y=e[1]+1.5, z=e[2]+0.25, roll=angle, speed=30, wait=True, pitch=-20)

            self.move_bucket(anchor="bucket", x=e[0], y=e[1]+2.0, z=e[2]+0.75, roll=angle, speed=30, wait=True, pitch=-45)

            ## 終点の直上3m(=60mm)に移動して終了
            self.move_bucket(anchor="bucket", x=e[0], y=e[1], z=e[2]+5, roll=0, speed=100, wait=True, pitch=-45)

            self.wait_arm_stop()
            self.disable_bucket_tcp()
        
        else:
            #直線（TCPなし）
            # まず始点の3m(=60mm)直上に移動
            self.move_arm(anchor="bucket", x=s[0], y=s[1], z=s[2]+5, roll=angle, speed=100, wait=True)
            ## 始点にスタンバイ
            self.move_arm(anchor="bucket", x=s[0], y=s[1], z=s[2], roll=angle, speed=100, wait=True)
            ## 終点へ向けて撒き出し
            self.move_arm(anchor="bucket", x=e[0], y=e[1], z=e[2], roll=angle, speed=50, wait=True, pitch=-30)
            ## 終点の直上3m(=60mm)に移動して終了
            self.move_arm(anchor="bucket", x=e[0], y=e[1], z=e[2]+5, roll=0, speed=100, wait=True)

            #曲線（TCPなし）
            ## まず始点の3m(=60mm)直上に移動
            # self.move_arm(anchor="bucket", x=s[0], y=s[1], z=s[2]+5, roll=angle, speed=100, wait=True)
            # # 始点にスタンバイ
            # self.move_arm(anchor="bucket", x=s[0], y=s[1], z=s[2], roll=angle, speed=100, wait=True)
            # ## 終点へ向けて撒き出し
            # self.move_arm(anchor="bucket", x=e[0], y=e[1]-2, z=e[2], roll=angle, speed=25, wait=True)

            # self.move_arm(anchor="bucket", x=e[0], y=e[1]-1, z=e[2]+0.25, roll=angle, speed=25, wait=True)

            # self.move_arm(anchor="bucket", x=e[0], y=e[1], z=e[2]+0.75, roll=angle, speed=25, wait=True)

            # ## 終点の直上3m(=60mm)に移動して終了
            # self.move_arm(anchor="bucket", x=e[0], y=e[1], z=e[2]+5, roll=0, speed=100, wait=True)

            self.wait_arm_stop()

    def measure_sand_laser(self, xmin, xmax, ymin, ymax, save_dir, sensor_delay, filename=None):
        """
        レーザーセンサで土砂形状を測定する
        save_dirは末尾に"/"あり
        """
        # plt.clf()
        # plt.close()
        self.set_tool(attachment="none")

        # os.makedirs(self.save_dir, exist_ok=True)
        now = datetime.datetime.now(pytz.timezone('Asia/Tokyo'))
        current_time = "{:02}{:02}".format(now.hour, now.minute)
        # log_dir = f'{self.save_dir}{current_time}/'
        # os.makedirs(log_dir, exist_ok=True)
        self.sensor.initialize_sensor()

        ## 測定速度を設定
        scan_speed = self.define_scan_speed()

        self.log(f"\n計測範囲: {xmin} <= x <= {xmax}, {ymin} <= y <= {ymax} ({ymax - ymin}m × {xmax - xmin}m)")
        self.log(f"計測速度: {scan_speed} mm/s")

        X,Y,Z = [],[],[]
        y_padding = 0.5  #[m] y方向拡張長さ
        z_padding = 0    #[m] z方向拡張長さ

        ## 土砂山の頂点を定義（とりあえずdiff=0）
        # sand_x = -6
        # sand_y = -4.25

        ## 測定高さを設定
        _, _, measure_z = self.corrd_XYZ2xyz(0, 0, self.Z_origin+25)  #測定高さ

        # print(measure_z)

        ## 計測を行う
        X,Y,Z = self.measure_sand(xmin, xmax, ymin, ymax, measure_z, y_padding, z_padding, X, Y, Z, scan_speed, sensor_delay)

        """
        ##　もし土砂山の頂点を含む場合は，二周目の測定を行う
        if xmin <= sand_x <= xmax and ymin <= sand_y <= ymax:
            z_padding += 2.5 ## 測定高さを2.5m上に設定
            ## 計測範囲は土砂山の頂点の3m四方に拡張
            X,Y,Z = self.measure_sand(
                xmin=sand_x-2, xmax=sand_x+2, ymin=sand_y-2, ymax=sand_y+2, measure_z=measure_z, 
                y_padding=y_padding, z_padding=z_padding, 
                X=X, Y=Y, Z=Z, 
                scan_speed=scan_speed, 
                sensor_delay=sensor_delay)
        """
        ## 計測した生点群データを表示・保存
        #self.show_point_cloud(np.array(X), np.array(Y), np.array(Z), xmin, xmax, ymin, ymax)
        os.makedirs(save_dir, exist_ok=True)
        if filename == None:
            filename = f"dem_{xmin}m_{xmax}m_{ymin}m_{ymax}m_{current_time}"
        self.save_pkl(f"{save_dir}{filename}.pkl", X, Y, Z)
        ## シミュレーション環境座標に変換したstateからDEMを作成・表示・保存
        state = self.make_dem_fast(X, Y, Z, xmin, xmax, ymin, ymax)
        #self.show_state_2d(state, xmin, xmax, ymin, ymax)
        self.save_mat(f"{save_dir}{filename}.csv", state)

        ## xarmを初期化
        self.safe_reset()

        self.point_cloud_fig, self.point_cloud_ax = None, None

        return state
    

    def measure_sand_realsense(self, xmin, xmax, ymin, ymax, save_dir):
        """
        RealSenseで土砂形状を測定する
        save_dirは末尾に"/"あり
        """
        self.set_tool(attachment="none")
        
        os.makedirs(self.save_dir, exist_ok=True)
        now = datetime.datetime.now(pytz.timezone('Asia/Tokyo'))
        date = "{:02}{:02}".format(now.hour, now.minute)
        log_dir = f'{self.save_dir}{date}/'
        os.makedirs(log_dir, exist_ok=True)

        ## FoVから，シミュレーション環境における地表からの測定高さを計算
        ## measure_z = self.calc_measure_z(xmin, xmax, ymin, ymax)

        ## 測定時の地面からの高さを定義[m]
        measure_z = 6.5
        ## 一回の測定での視野角を計算
        fov_x, fov_y = self.calc_fov(measure_z)
        ## 水平方向の撮影範囲は半分のみを使用
        fov_x = fov_x * 0.5
        ## 何回に分けて測定するか計算
        n_measure_y = math.ceil((ymax-ymin)/fov_y)
        n_measure_x = math.ceil((xmax-xmin)/fov_x)

        X,Y,Z = [],[],[]

        for i in np.arange(1, n_measure_y*2, 2):
            # print("mound_edge_offset_y: ", mound_edge_offset_y)

            measure_x = xmax - (xmax-xmin)*(j/(n_measure_x*2))
            measure_y = ymax - (ymax-ymin)*(i/(n_measure_y*2))

            self.move_arm(anchor="realsense", x=measure_x, y=measure_y, z=measure_z, roll=0, speed=100, wait=True)

            ## realsenseで点群データを取得
            X_temp,Y_temp,Z_temp = self.get_state_realsense(measure_x, measure_y, measure_z)

            X.extend(X_temp)
            Y.extend(Y_temp)
            Z.extend(Z_temp)
            #self.show_point_cloud(X_temp, Y_temp, Z_temp, xmin, xmax, ymin, ymax, filename=f"{log_dir}point_cloud_rs.png")

        ## 計測した生点群データを表示・保存
        #self.show_point_cloud(X, Y, Z, xmin, xmax, ymin, ymax, filename=f"{log_dir}point_cloud_rs.png")
        self.save_pkl(f"{log_dir}raw_rs.pkl", X, Y, Z)

        ## シミュレーション環境座標に変換したstateからDEMを作成・表示・保存
        state = self.make_dem_fast(X, Y, Z, xmin, xmax, ymin, ymax)
        self.show_state_2d(state, xmin, xmax, ymin, ymax, filename=f"{log_dir}dem_rs.png")
        self.save_mat(f"{log_dir}dem_rs.csv", state)

        ## xarmを初期化
        self.safe_reset()
        self.arm_api.disconnect()

        return state




    """============================================================="""
    """レーザー距離計による測定に使用する関数"""

    def define_scan_speed(self):
        """
        レーザー距離計の値を取得するのにかかる時間からアームの速度を算出
        """
        start = time.time()
        for _ in range(10):
            X_raw, Y_raw = self.sensor.get_sensor_val()
        sensor_interval_time = (time.time() - start) / 10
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
                target_pos = self.move_arm(anchor="sensor", x=scan_target_x, y=scan_target_y, z=measure_z, roll=0, speed=100, wait=False)
                #self.show_point_cloud(X, Y, Z, xmin, xmax, ymin, ymax, mabiki=True)
                self.wait_arm_stop()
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

    def make_mound_for_projecter(self):
        """土砂マウンドを作成する"""

        self.set_tool(attachment="big_blade")
        #input("attach BIG BLADE, then press ENTER...")


        #基礎マウンドの土砂を撒き出し
        # wipe_zengo(xs=-11, xe=1, ys=-15, ye=8, offset=self.mound_height, width=self.big_blade_width*(np.cos(np.radians(20)))*(3/4), speed=100, make_mound=False, roll=-30)
        
        #マウンド右端
        #wipe_side(xs=0, xe=3, ys=2, ye=-14, z=0, width=self.big_blade_width*3/4, speed=100)
        #マウンド右端を一気に掃き出し
        #wipe_zengo(xs=0+self.big_blade_width*1/2, xe=1+self.big_blade_width*1/2, ys=-15, ye=10, offset=0, width=0.5, speed=150, make_mound=False, roll=-30)

        #へりと目標範囲を作る
        # wipe_zengo(xs=-12, xe=1, ys=0, ye=8, offset=0, width=self.big_blade_width/2, speed=150, make_mound=True)


        #へりと目標範囲を作る
        #self.wipe_forward(xs=-12, xe=1, ys=-12, ye=12, offset=0, width=self.big_blade_width, speed=150, make_mound=True)
        self.wipe_zengo(xs=-12, xe=1, ys=12, ye=-12, offset=0, mound_y=9, width=self.big_blade_width, speed=150, make_mound=True)
        self.wipe_zengo(xs=-12, xe=1, ys=12, ye=-12, offset=0, mound_y=9, width=self.big_blade_width/2, speed=150, make_mound=True, reverse_x=True)
        #マウンド右端
        #self.wipe_side(xs=0, xe=3, ys=2, ye=-8, z=0, width=self.big_blade_width*3/4, speed=100)
        # マウンド右端を一気に掃き出し
        #self.wipe_zengo(xs=0+self.big_blade_width*1/2, xe=0.1+self.big_blade_width*1/2, ys=12, ye=-10, offset=0, width=0.5, speed=150, make_mound=False, roll=45)

        self.safe_reset()

if __name__ == '__main__':

    robot_actions = RobotActions("")
    robot_actions.initialize_xarm()

    robot_actions.place_sand(-6, -4.4)    
    #robot_actions.safe_reset()
    # robot_actions.set_tool(attachment="blade")
    # robot_actions.move_arm("bladeC", -2, 0, 0, roll=-45, speed=100, wait=True)

    
