
from math import ceil
from math import floor
from typing import List
import serial
import serial.tools.list_ports
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
from copy import deepcopy

from pyorbbecsdk import Config
from pyorbbecsdk import OBSensorType
from pyorbbecsdk import Pipeline
from pyorbbecsdk import OBFormat

from pyorbbecsdk import Context
from pyorbbecsdk import OBPropertyID
from pyorbbecsdk import OBPermissionType
from pyorbbecsdk import OBDepthPrecisionLevel

#from set_depth_unit import main as set_depth_unit

from common.exp_base import ExpBase2

ESC_KEY = 27
PRINT_INTERVAL = 1  # seconds
MIN_DEPTH = 20  # 20mm
MAX_DEPTH = 10000  # 10000mm


class TemporalFilter:
    def __init__(self, alpha):
        self.alpha = alpha
        self.previous_frame = None

    def process(self, frame):
        if self.previous_frame is None:
            result = frame
        else:
            result = cv2.addWeighted(frame, self.alpha, self.previous_frame, 1 - self.alpha, 0)
        self.previous_frame = result
        return result


class Astra2Functions(ExpBase2):
    def __init__(self) -> None:
        super().__init__()
        self.AoV_H = 58.2  ## 横画角
        self.AoV_V = 45.2  ## 縦画角

        self.warmup_time = 3.0  ## パイプライン開始後のウォームアップ時間
        self.default_shutter_speed = 5.0  ## データ測定時間[sec]

        self.precision_level = 4
        # 0 . 1mm
        # 1 . 0.8mm
        # 2 . 0.4mm
        # 3 . 0.2mm
        # 4 . 0.1mm

        self.target_points_pixel = np.array([[500, 300], [1100, 300], [1100, 900], [500, 900]], dtype=np.float32)
        self.target_points_sim = np.array([[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]], dtype=np.float32)

        self.config = Config()
        self.pipeline = Pipeline()
        self.pipeline_enabled = False
        temporal_filter = TemporalFilter(alpha=0.5)    
        
        ## キャリブレーション用データを読み込む
        try:
            self.PT_matrix = self.load_PT_matrix()
            print("PT_matrix: ", self.PT_matrix)
            self.flatten_parameters = self.load_flatten_parameters()
            print("flatten_parameters: ", self.flatten_parameters)
            self.offset_array = self.load_offset_array()
        except:
            self.PT_matrix = None
            self.flatten_parameters = None
            self.offset_array = None
            print("[Astra2 Functions] No calibration data found. Run save_offset_array() and position_calibration().")

        try:
            profile_list = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
            #set_depth_unit()
            assert profile_list is not None
            #depth_profile = profile_list.get_default_video_stream_profile()
            depth_profile = profile_list.get_video_stream_profile(1600, 1200, OBFormat.Y16, 5)
            assert depth_profile is not None
            print("depth profile: ", depth_profile)
            self.config.enable_stream(depth_profile)
            self.set_depth_unit()
        except Exception as e:
            # print(e)
            return
        
        self.start_pipeline()
        self.config.enable_stream(depth_profile)
        depth_image = self.get_depth_image()
        self.depth_image_V, self.depth_image_H = depth_image.shape
    
    def set_depth_unit(self):
        def get_precision_level(value):
            if value == OBDepthPrecisionLevel.ONE_MM:
                return "1mm"
            elif value == OBDepthPrecisionLevel.ZERO_POINT_EIGHT_MM:
                return "0.8mm"
            elif value == OBDepthPrecisionLevel.ZERO_POINT_FOUR_MM:
                return "0.4mm"
            elif value == OBDepthPrecisionLevel.ZERO_POINT_TWO_MM:
                return "0.2mm"
            elif value == OBDepthPrecisionLevel.ZERO_POINT_ONE_MM:
                return "0.1mm"
            else:
                return "Unknown"


        print("depth unint setting...")
        ctx = Context()
        device_list = ctx.query_devices()
        if device_list.get_count() == 0:
            print("No device connected")
            return False
        device = device_list.get_device_by_index(0)

        if device.is_property_supported(OBPropertyID.OB_PROP_DEPTH_PRECISION_LEVEL_INT,
                                        OBPermissionType.PERMISSION_READ_WRITE):
            
            level = device.get_int_property(OBPropertyID.OB_PROP_DEPTH_PRECISION_LEVEL_INT)
            print("Current depth precision level: ", get_precision_level(level))
            #  auto isHwD2DMode = device->getBoolProperty(OB_PROP_DISPARITY_TO_DEPTH_BOOL);
            is_hw_d2d_mode = device.get_bool_property(OBPropertyID.OB_PROP_DISPARITY_TO_DEPTH_BOOL)
            if is_hw_d2d_mode:
                print("Current depth unit is hardware disparity to depth mode.")
                return
            precision_support_list = device.get_depth_precision_support_list()
            """
            print("Supported depth precision level: ")
            for i in range(len(precision_support_list)):
                print("{} . {}".format(i, get_precision_level(precision_support_list[i])))

            index = int(input("Please input depth precision level index: "))
            if index < 0 or index >= len(precision_support_list):
                print("Invalid input!")
                return
            """
            index = self.precision_level
            device.set_int_property(OBPropertyID.OB_PROP_DEPTH_PRECISION_LEVEL_INT, precision_support_list[index])
            # get value after set
            level = device.get_int_property(OBPropertyID.OB_PROP_DEPTH_PRECISION_LEVEL_INT)
            print("Set depth precision level to {} success!".format(get_precision_level(level)))
            time.sleep(1)

            return True
        else:
            print("Current device not support depth unit setting!")


    def start_pipeline(self):
        if not self.pipeline_enabled:
            self.pipeline.start(self.config)
            self.pipeline_enabled = True
        # time.sleep(self.warmup_time)
    
    def stop_pipeline(self):
        if self.pipeline_enabled:
            self.pipeline.stop()
            self.pipeline_enabled = False

    def measure_sand_astra2(self, md, xmin, xmax, ymin, ymax, shutter_speed=None, close_pipeline=None):
        if shutter_speed is None:
            shutter_speed = self.default_shutter_speed
        if close_pipeline is None:
            if self.pipeline_enabled:
                close_pipeline = False
            else:
                close_pipeline = True
        depth_image = self.get_depth_image(shutter_speed=shutter_speed, close_pipeline=close_pipeline)
        depth_image = self.perspective_transform(depth_image)
        depth_image = self.flatten(depth_image)
        dem = self.generate_dem_with_offset(depth_image, md, xmin, xmax, ymin, ymax)
        dem += self.csvconfig.get_param("astra2_offset_Z")
        return dem
    

    def get_depth_image(self, close_pipeline=True, shutter_speed=0.0):
        if not self.pipeline_enabled:
            self.start_pipeline()
        else:
            close_pipeline = False
        
        start_time = None
        depth_data_list = []
        while True:
            try:
                frames = self.pipeline.wait_for_frames(50)
                depth_frame = frames.get_depth_frame()
                width = depth_frame.get_width()
                height = depth_frame.get_height()
                scale = depth_frame.get_depth_scale()

                # _depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
                _depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
                _depth_data = _depth_data.reshape((height, width))

                _depth_data = _depth_data.astype(np.float32) * scale
                _depth_data = np.where((_depth_data > MIN_DEPTH) & (_depth_data < MAX_DEPTH), _depth_data, 0)
                
                _depth_data = np.rot90(_depth_data, 2)
                depth_data_list.append(deepcopy(_depth_data))

                if start_time is None:
                    start_time = time.time()
                if start_time is not None:
                    if time.time() - start_time >= shutter_speed:
                        break
                    
            except:
                pass

        if close_pipeline:
            self.stop_pipeline()

        depth_data_list = np.array(depth_data_list)
        # print("depth_frames shape: ", depth_data_list.shape)
        depth_data = np.mean(depth_data_list, axis=0)
        # print("depth_data shape: ", depth_data.shape)
        return depth_data
    
    def generate_dem_with_offset(self, corrected_depth_image, md, xmin, xmax, ymin, ymax):
        dem = self.generate_dem(corrected_depth_image, md, xmin, xmax, ymin, ymax)
        offset_dem = self.generate_dem(self.offset_array, md, xmin, xmax, ymin, ymax)
        return dem - offset_dem

    def generate_dem(self, corrected_depth_image, md, xmin, xmax, ymin, ymax):
        corrected_depth_image = corrected_depth_image * -1.0  ## depth -> height
        corrected_depth_image = corrected_depth_image / self.scale / 1000  ## mm -> m
        corrected_depth_image = np.rot90(corrected_depth_image, 1)
        corrected_depth_image = corrected_depth_image[::-1, :]


        pix2xy_scale = 9/600  ## 1pixelあたりのXY座標のスケール
        # pix2xy_scale = 1/36.8
        image_center_X = -5.0  ## 画像の中心のX座標
        image_center_Y = 0.0  ## 画像の中心のY座標

        H, W = corrected_depth_image.shape

        dem = np.zeros((round((ymax-ymin)/md), round((xmax-xmin)/md)), dtype=corrected_depth_image.dtype)

        for j in range(dem.shape[0]):
            for i in range(dem.shape[1]):
                xs = xmin + (i-0.5)*md
                xe = xmin + (i+0.5)*md
                ys = ymin + (j-0.5)*md
                ye = ymin + (j+0.5)*md

                PXs = int(W/2 + (xs-image_center_X) / pix2xy_scale)
                PXe = int(W/2 + (xe-image_center_X) / pix2xy_scale)
                PYs = int(H/2 + (ys-image_center_Y) / pix2xy_scale)
                PYe = int(H/2 + (ye-image_center_Y) / pix2xy_scale)

                dem[j, i] = np.mean(corrected_depth_image[PYs:PYe, PXs:PXe])

        return dem

    def process_average(self, depth_data, kernel_size):
        # 中央値フィルタ
        height, width = depth_data.shape
        center_y = int(height / 2)
        center_x = int(width / 2)
        depth_data_top = np.max(depth_data[center_y-50:center_y+50, center_x-50:center_x+50])+100
        depth_data_bottom = np.min(depth_data[center_y-50:center_y+50, center_x-50:center_x+50])-100
        cv_depth = np.clip(depth_data, depth_data_bottom, depth_data_top)
        cv_depth = cv_depth - depth_data_bottom
        cv_depth = cv_depth/np.max(cv_depth)*255
        cv_depth = cv_depth.astype(np.uint8)
        median = cv2.medianBlur(cv_depth, kernel_size)
        median = median.astype(np.float32)
        median = median/255*(depth_data_top-depth_data_bottom)+depth_data_bottom

        return median

    def perspective_transform(self, depth_data):

        return cv2.warpPerspective(
            depth_data, 
            self.PT_matrix, 
            (depth_data.shape[1], depth_data.shape[0])
            )
    
    def flatten(self, depth_data):
        Xc = self.flatten_parameters['Xc']
        Yc = self.flatten_parameters['Yc']
        offset = self.flatten_parameters['offset']

        W = depth_data.shape[1]
        H = depth_data.shape[0]

        Xca = np.linspace(start=-W/2*Xc, stop=(W/2)*Xc, num=W, dtype=np.float32)
        Yca = np.linspace(start=-H/2*Yc, stop=(H/2)*Yc, num=H, dtype=np.float32)

        Xf, Yf = np.meshgrid(Xca, Yca)

        grad_array = Xf+Yf

        depth_data = depth_data - grad_array - offset

        return depth_data


    def check_depth_image(self):
        fig, ax = plt.subplots(2, 2, figsize=(6.4*2, 4.8*2))

        global break_flag
        break_flag = False

        def close(event):
            global break_flag
            break_flag = True

        close = fig.canvas.mpl_connect('close_event', close)

        while not break_flag:
            try:
                raw = self.get_depth_image(close_pipeline=False, shutter_speed=1)

                raw_center_depth = raw[int(raw.shape[0]/2), int(raw.shape[1]/2)]
                pt = self.perspective_transform(raw)
                pt_center_depth = pt[int(pt.shape[0]/2), int(pt.shape[1]/2)]
                flat = self.flatten(pt)
                flat_center_depth = flat[int(flat.shape[0]/2), int(flat.shape[1]/2)]
                dem = self.generate_dem_with_offset(flat, 0.2, -14, 2, -8, 8)

                ax[0, 0].clear()
                rawplot = ax[0, 0].imshow(raw, cmap='jet', vmin=raw_center_depth-10, vmax=raw_center_depth+10)
                ax[0, 0].set_title("Raw Depth Image")
                if 'rawcplorbar' in locals():
                    rawcplorbar.update_normal(rawplot)
                else:
                    rawcplorbar = fig.colorbar(rawplot, ax=ax[0, 0])

                ax[0, 1].clear()
                ptplot = ax[0, 1].imshow(pt, cmap='jet', vmin=pt_center_depth-10, vmax=pt_center_depth+10)
                ax[0, 1].set_title("Perspective Transformed Depth Image")
                if 'ptcolorbar' in locals():
                    ptcolorbar.update_normal(ptplot)
                else:
                    ptcolorbar = fig.colorbar(ptplot, ax=ax[0, 1])
                

                ax[1, 0].clear()
                flatplot = ax[1, 0].imshow(flat, cmap='jet', vmin=flat_center_depth-10, vmax=flat_center_depth+10)
                ax[1, 0].set_title("Flattened Depth Image")
                ax[1, 1].clear()
                if 'flatcolorbar' in locals():
                    flatcolorbar.update_normal(flatplot)
                else:
                    flatcolorbar = fig.colorbar(flatplot, ax=ax[1, 0])

                demplot = ax[1, 1].imshow(dem, cmap='jet')
                ax[1, 1].set_title("DEM")
                if 'demcolorbar' in locals():
                    demcolorbar.update_normal(demplot)
                else:
                    demcolorbar = fig.colorbar(demplot, ax=ax[1, 1])

                plt.pause(0.01)

            except KeyboardInterrupt:
                break
        
        fig.canvas.mpl_disconnect(close)
        plt.close(fig)
        self.stop_pipeline()
        del break_flag

        
    def show_depth_image_for_calibration(self, depth_data, fig, ax, cross_points=[], zoom_point=[]):
        ax.clear()

        for point in cross_points:
            ax.plot(point[0], point[1], '+', color='black', markersize=30)

        if zoom_point!=[]:
            center_y = int(zoom_point[0][1])
            center_x = int(zoom_point[0][0])
            center_distance = np.mean(depth_data[center_y-100:center_y+100, center_x-100:center_x+100])
            ax.imshow(depth_data, cmap='jet', vmin=center_distance-2, vmax=center_distance+5)
            ax.set_xlim(zoom_point[0][0]-100, zoom_point[0][0]+100)
            ax.set_ylim(zoom_point[0][1]+100, zoom_point[0][1]-100)
        else:
            height, width = depth_data.shape
            center_y = int(height / 2)
            center_x = int(width / 2)
            center_distance = np.mean(depth_data[center_y-100:center_y+100, center_x-100:center_x+100])
            ax.imshow(depth_data, cmap='jet', vmin=center_distance-20, vmax=center_distance+20)

        plt.pause(0.01)



    def position_calibration(self):
        if not self.pipeline_enabled:
            self.start_pipeline()

        fig, ax = plt.subplots()

        target_points = self.target_points_pixel

        PT = None
        cross_points = []
        zoom_point = []

        success = False

        global break_flag
        break_flag = False


        ## クリックで作動するイベント関数
        def onclick_select_cross(event):
            if event.xdata == None or event.ydata == None:
                return
            elif event.button !=1 :
                zoom_point.pop()
            else:
                print('{} click: button={}, x={}, y={}, xdata={}, ydata={}'.format(
                    'double' if event.dblclick else 'single', event.button,
                    event.x, event.y, event.xdata, event.ydata,
                ))
                cross_points.append([event.xdata, event.ydata])
                zoom_point.pop()
        
        def onclick_zoom(event):
            print('{} click: button={}, x={}, y={}, xdata={}, ydata={}'.format(
                'double' if event.dblclick else 'single', event.button,
                event.x, event.y, event.xdata, event.ydata,
            ))
            zoom_point.append([event.xdata, event.ydata])

        def event_close(event):
            global break_flag
            break_flag = True

        close = fig.canvas.mpl_connect('close_event', event_close)


        while not break_flag:
            if type(PT)!=np.ndarray and len(zoom_point)==0:
                cid = fig.canvas.mpl_connect('button_press_event', onclick_zoom)
            elif type(PT)!=np.ndarray and zoom_point!=[]:
                cid = fig.canvas.mpl_connect('button_press_event', onclick_select_cross)

            if not break_flag:
                depth_data = self.get_depth_image(close_pipeline=False)
            else:
                break

            if len(zoom_point) == 0:
                moving_average = self.process_average(depth_data, 201)
                show_data = depth_data - moving_average
            else:
                show_data = depth_data
            self.show_depth_image_for_calibration(show_data, fig, ax, cross_points, zoom_point)



            if len(cross_points) == 4:
                ## 中心からの角度でソート
                center_y = int(self.depth_image_V / 2)
                center_x = int(self.depth_image_H / 2)
                cross_points = sorted(cross_points, key=lambda x: np.degrees(np.atan2(x[1]-center_y, x[0]-center_x)))
                
                ## 逆投影行列を求める
                PT = cv2.getPerspectiveTransform(np.array(cross_points, dtype=np.float32), target_points)
                self.save_PT_matrix(PT)
                cross_points = []

                ## 平面補正係数を求める
                mean = self.get_depth_image(close_pipeline=False, shutter_speed=5)
                mean = self.perspective_transform(mean)

                crop = mean[450:750, 650:950]
                xcrop = mean[450:750, 400:1200]
                ycrop = mean[200:1000, 650:950]
                offset = np.mean(crop)
                
                crop = crop - offset
                xcrop = xcrop - offset
                ycrop = ycrop - offset
                X_mean = np.mean(xcrop, axis=0)
                Y_mean = np.mean(ycrop, axis=1)

                dX = np.arange(-int(X_mean.shape[0]/2), int(X_mean.shape[0]/2), dtype=np.float32)
                dX = np.where(dX == 0, 1, dX)
                dY = np.arange(-int(Y_mean.shape[0]/2), int(Y_mean.shape[0]/2), dtype=np.float32)
                dY = np.where(dY == 0, 1, dY)

                Xc = np.mean(X_mean/dX)
                Yc = np.mean(Y_mean/dY)

                flatten_parameters = {
                    "Xc": Xc,
                    "Yc": Yc,
                    "offset": offset
                }
                self.save_flatten_parameters(flatten_parameters)
                break_flag = True
                success = True

            fig.canvas.mpl_disconnect(cid)

        fig.canvas.mpl_disconnect(close)
        self.stop_pipeline()
        plt.close(fig)
        del break_flag

        if success:
            print("[Astra2 Functions] Calibration completed.")
            self.check_depth_image()
        else:
            print("[Astra2 Functions] Calibration canceled.")




    def save_PT_matrix(self, PT):
        os.makedirs("./astra2_calibration_data/", exist_ok=True)
        with open("./astra2_calibration_data/PT_matrix.pkl", "wb") as f:
            pickle.dump(PT, f)
        print("[Astra2 Functions] Perspective Transform matrix saved.")
        self.PT_matrix = PT
    
    def load_PT_matrix(self):
        with open("./astra2_calibration_data/PT_matrix.pkl", "rb") as f:
            PT = pickle.load(f)
        return PT

    def save_flatten_parameters(self, parameters):
        os.makedirs("./astra2_calibration_data/", exist_ok=True)
        with open("./astra2_calibration_data/flatten_parameters.pkl", "wb") as f:
            pickle.dump(parameters, f)
        print("[Astra2 Functions] flatten parameters saved.")
        self.flatten_parameters = parameters
    
    def load_flatten_parameters(self):
        with open("./astra2_calibration_data/flatten_parameters.pkl", "rb") as f:
            parameters = pickle.load(f)
        return parameters

    def load_offset_array(self):
        with open("./astra2_calibration_data/offset_array.pkl", "rb") as f:
            offset_array = pickle.load(f)
        
        offset_array = self.perspective_transform(offset_array)
        offset_array = self.flatten(offset_array)
        return offset_array

    def save_offset_array(self):
        depth_data = self.get_depth_image(shutter_speed=5)
        os.makedirs("./astra2_calibration_data/", exist_ok=True)
        with open("./astra2_calibration_data/offset_array.pkl", "wb") as f:
            pickle.dump(depth_data, f)
        
        self.load_offset_array()
        print("[Astra2 Functions] offset array saved.")


if __name__ == "__main__":
    astra2 = Astra2Functions()
    time.sleep(30)
    for i in range(30):
        dem = astra2.measure_sand_astra2(0.2, -16, 2, -9, 8, shutter_speed=1)
        np.savetxt(f"./dem_{i}r.csv", dem)
        plt.imshow(dem, cmap='jet', vmin = 0, vmax = 1)
        plt.pause(0.1)
        time.sleep(1)
        plt.gca().cla()

