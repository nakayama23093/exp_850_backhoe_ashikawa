import tkinter as tk
import tkinter.ttk as ttk
import datetime
import pytz
import matplotlib 
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from common.exp_base import ExpBase2
import pickle

from common.GUI.utils import Utils

class setting_tab(ExpBase2):
    def __init__(self, env, tab, preview):
        super().__init__()
        self.env = env
        self.tab = tab
        self.prev = preview
        self.utils = Utils()

        ## デフォルト値の設定(シミュレータ座標系)
        ## マウンド周辺の測定領域
        self.pile_xmin = -6-6
        self.pile_xmax = -6+6
        self.pile_ymin = -4.25-5
        self.pile_ymax = -4.25+5
        ## 目標範囲の測定領域
        self.area_xmin = -13
        self.area_xmax = 1
        self.area_ymin = -1
        self.area_ymax = 6.2

        self.gui()


    def gui(self):
        """インターフェースを表示"""
        # Text "CALIBRATION"
        label_calib = ttk.Label(self.tab, text="CALIBRATION")
        label_calib.pack(anchor=tk.W, pady=10, padx=10)

         ## 保存ディレクトリの設定
        label_ms = ttk.Label(self.tab, text="SAVE DIRECTORY")
        label_ms.pack(anchor=tk.W, pady=5, padx=10)

        # フレーム
        file_frame = ttk.Frame(self.tab)
        file_frame.pack(anchor=tk.W, padx=20)
        
        # テキストボックスの作成と配置
        self.ent_path = tk.Entry(file_frame, width = 60)
        self.ent_path.insert(0, self.csvconfig.get_param(key='current_save_dir'))
        self.ent_path.bind("<FocusOut>", func=self.changed_savedir)
        self.ent_path.pack(side=tk.LEFT, padx=0, pady=5)

        # button "REDEFINE"
        button_redefine = ttk.Button(file_frame, text = 'REDEFINE', width = 10, command=lambda:self.redefine_botton())
        button_redefine.pack(side=tk.LEFT, padx=0, pady=5)

        # 余白
        label_space = ttk.Label(self.tab, text="")
        label_space.pack(pady=1, padx=10)


        # # Text "CALIBRATION"
        # label_calib = ttk.Label(self.tab, text="CALIBRATION")
        # label_calib.pack(anchor=tk.W, pady=10, padx=10)

        # # Frame for calibration
        # frame_calib = ttk.Frame(self.tab)
        # frame_calib.pack(pady=10, padx=10, anchor=tk.W)

        # # センサー内部遅延の値表示とキャリブレーション
        # # Text "sensor internal delay [sec]"
        # label_delay = ttk.Label(frame_calib, text="sensor internal delay [sec] : ")
        # label_delay.grid(row=0, column=0, padx=10, sticky=tk.W)
        # # 値表示 ['sensor internal delay']
        # self.label_delay_value = ttk.Label(frame_calib, text=f"{self.csvconfig.get_param('sensor_internal_delay'):.5f}", background='white')
        # self.label_delay_value.grid(row=0, column=1, padx=10)
        # # button "calibration"
        # button_delay = ttk.Button(frame_calib, text='caliblation', command=lambda:self.calib_delay_button())
        # button_delay.grid(row=0, column=2, padx=10)

        # #センサーの計測間隔の値表示とキャリブレーション
        # # Text "sensor interval [sec]"
        # lavel_interval = ttk.Label(frame_calib, text="sensor interval [sec] : ")
        # lavel_interval.grid(row=1, column=0, padx=10, sticky=tk.W)
        # # 値表示 ['sensor interval']
        # self.label_interval_value = ttk.Label(frame_calib, text=f"{self.csvconfig.get_param('sensor_interval'):.5f}", background='white')
        # self.label_interval_value.grid(row=1, column=1, padx=10)
        # # button "calibration"
        # button_interval = ttk.Button(frame_calib, text='caliblation', command=lambda:self.calib_interval_button())
        # button_interval.grid(row=1, column=2, padx=10)


        # Text "ATTACHMENT"
        label_title = ttk.Label(self.tab, text="ATTACHMENT")
        label_title.pack(anchor=tk.W, pady=10, padx=10)

        # Frame for attachment
        frame_attachment = ttk.Frame(self.tab)
        frame_attachment.pack(pady=10, padx=10, anchor=tk.W)
        
        # attachmentの選択
        button_attach_blade = ttk.Button(frame_attachment, text='attach BUCKET', command=lambda:self.attach(attachment="bucket"))
        button_attach_blade.grid(row=0, column=0, padx=10, pady=5)
        button_attach_shovel = ttk.Button(frame_attachment, text='attach SHOVEL', command=lambda:self.attach(attachment="shovel"))
        button_attach_shovel.grid(row=0, column=1, padx=10, pady=5)
        button_attach_big_blade = ttk.Button(frame_attachment, text='attach BIG BLADE', command=lambda:self.attach(attachment="big_blade"))
        button_attach_big_blade.grid(row=0, column=2, padx=10, pady=5)

        button_detach_blade = ttk.Button(frame_attachment, text='detach BUCKET', command=lambda:self.detach(attachment="bucket"))
        button_detach_blade.grid(row=1, column=0, padx=10, pady=5)
        button_detach_shovel = ttk.Button(frame_attachment, text='detach SHOVEL', command=lambda:self.detach(attachment="shovel"))
        button_detach_shovel.grid(row=1, column=1, padx=10, pady=5)
        button_detach_big_blade = ttk.Button(frame_attachment, text='detach BIG BLADE', command=lambda:self.detach(attachment="big_blade"))
        button_detach_big_blade.grid(row=1, column=2, padx=10, pady=5)
        
        # Text "OTHERS"
        label_title = ttk.Label(self.tab, text="OTHERS")
        label_title.pack(anchor=tk.W, pady=10, padx=10)

        frame_controller = ttk.Frame(self.tab)
        frame_controller.pack(pady=0, padx=10, anchor=tk.W)

        button_controller = ttk.Button(frame_controller, text='enable CONTROLLER', command=lambda:self.env.unwrapped.robot_actions.manual_control())
        button_controller.grid(row=0, column=0, pady=10, padx=10)

        button_imitation_controller = ttk.Button(frame_controller, text='enable CONTROLLER for IMITATION', command=lambda:self.env.unwrapped.imitation_control())
        button_imitation_controller.grid(row=0, column=1, pady=10, padx=10)

        frame_calibration = ttk.Frame(self.tab)
        frame_calibration.pack(pady=0, padx=10, anchor=tk.W)

        button_calibration_make = ttk.Button(frame_calibration, text='make calibration pattern',
                                                command=lambda:self.utils.check_window(
                                                    title="make calibration pattern", 
                                                    message=[f"キャリブレーションパターンを作成します。"], 
                                                    ok_func=lambda:self.env.unwrapped.calibration()
                                                    )
                                            )
        button_calibration_make.grid(row=0, column=0, pady=10, padx=10)

        button_calibration_astra2 = ttk.Button(frame_calibration, 
                                               text='calibrate Astra 2', 
                                               command=lambda:self.env.unwrapped.robot_actions.sensor.position_calibration()
                                               )
        button_calibration_astra2.grid(row=0, column=1, pady=10, padx=10)

        button_caliblation_projecter = ttk.Button(frame_calibration, 
                                               text='calibrate projector', 
                                               command=lambda:self.env.unwrapped.robot_actions.make_mound_for_projecter()
                                               )
        button_caliblation_projecter.grid(row=0, column=2, pady=10, padx=10)


        frame_check = ttk.Frame(self.tab)
        frame_check.pack(pady=0, padx=10, anchor=tk.W)

        button_astra2_check = ttk.Button(frame_check, text='check Astra2 depth image', command=lambda:self.astra2_check())
        button_astra2_check.grid(row=0, column=0, pady=10, padx=10)

        state_projection_check = ttk.Button(frame_check, text='check state projection', command=lambda:self.state_projection_check())
        state_projection_check.grid(row=0, column=1, pady=10, padx=10)

        state_overwrap_check = ttk.Button(frame_check, text='check state overwrap', command=lambda:self.state_overwrap_check())
        state_overwrap_check.grid(row=0, column=2, pady=10, padx=10)


    def calib_delay_button(self):
        """センサー内部遅延のキャリブレーション"""
        val = self.robot.estimate_sensor_delay()
        self.csvconfig.overwritecsv('sensor_internal_delay', val)
        self.label_delay_value.config(text=f"{val:.5f}")
        self.label_delay_value.update()

    def calib_interval_button(self):
        """センサー計測間隔のキャリブレーション"""
        self.sensor.initialize_sensor()
        val = self.sensor.get_interval_time()
        self.sensor.close()
        self.csvconfig.overwritecsv('sensor_interval', val)
        self.label_interval_value.config(text=f"{val:.5f}")
        self.label_interval_value.update()
        self.sensor.close()
    
    def reset_attachment(self):
        """アタッチメントを尋ねる（起動時）"""
        attachment = self.utils.select_attachment()
        self.csvconfig.overwritecsv('current_attachment', attachment)
        print(f"attachment:'{attachment}' is selected.")
    
    def attach(self, attachment):
        self.utils.check_window(title="auto attach", message=[f"アタッチメント: {attachment} を装着します。"], ok_func=lambda:self.env.robot_actions.attach_tool(attachment=attachment))
    def detach(self, attachment):
        self.utils.check_window(title="auto detach", message=[f"アタッチメント: {attachment} を取り外します。"], ok_func=lambda:self.env.robot_actions.detach_tool(attachment=attachment))
    
    def changed_savedir(self, *args):
        dir = self.ent_path.get()
        self.csvconfig.overwritecsv('current_save_dir', dir)
    
    def redefine_botton(self):
        """日時から保存先のディレクトリを生成する"""
        parent =   self.csvconfig.get_param(key='parent_save_dir')
        now = datetime.datetime.now(pytz.timezone('Asia/Tokyo'))
        date = "{:04}_{:02}{:02}_{:02}{:02}".format(now.year, now.month, now.day, now.hour, now.minute)
        dir = f"{parent}/{date}/"
        self.csvconfig.overwritecsv('current_save_dir', dir)
        self.ent_path.delete(0, tk.END)
        self.ent_path.insert(0, dir)
        return dir
    

    def astra2_check(self):
        self.env.unwrapped.robot_actions.sensor.check_depth_image()

    def state_projection_check(self):    
        try:
            while True:
                self.env.unwrapped.update_state()
        except KeyboardInterrupt:
            pass

    def state_overwrap_check(self):
        break_flag = False
        def close_event(event):
            nonlocal break_flag
            break_flag = True
        
        while not break_flag:
            self.env.unwrapped.simulator_env.reset()
            self.env.unwrapped.update_state()
            fig, ax = self.env.unwrapped.generate_figure()
            fig.canvas.mpl_connect('close_event', close_event)
            plt.pause(0.1)
            self.env.unwrapped.simulator_env.unwrapped.save_state("experiment_state.csv")
        
        plt.close()
