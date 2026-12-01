import tkinter as tk
import tkinter.ttk as ttk

from common.exp_base import ExpBase2

from common.GUI.utils import Utils

class measure_tab(ExpBase2):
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
        ## 全領域の測定範囲
        self.env_xmin = -13
        self.env_xmax = 1
        self.env_ymin = -13
        self.env_ymax = 6.2

        self.areatag = ""

        self.gui()


    def gui(self):
        """インターフェースを表示"""
        # Text "MEASURE SAND"
        label_title = ttk.Label(self.tab, text="MEASURE SAND")
        label_title.pack(anchor=tk.W, pady=5, padx=10)


        # 範囲選択フレーム
        frame_select = ttk.Frame(self.tab)
        frame_select.pack(pady=5, padx=10, anchor=tk.W)

        # button "PILE"
        self.button_pile = ttk.Button(frame_select, text='PILE', command=lambda:self.pile_botton())
        self.button_pile.grid(row=0, column=0, padx=10)
        # button "AREA"
        self.button_area = ttk.Button(frame_select, text='AREA', command=lambda:self.area_botton())
        self.button_area.grid(row=0, column=1, padx=10)
        # button "ALL"
        self.button_all = ttk.Button(frame_select, text='ALL', command=lambda:self.all_botton())
        self.button_all.grid(row=0, column=2, padx=10)
        # button "CUSTOM"
        self.button_custom = ttk.Button(frame_select, text='CUSTOM', command=lambda:self.custom_botton())
        self.button_custom.grid(row=0, column=3, padx=10)

        # 座標表示・入力フレーム
        frame_entry = ttk.Frame(self.tab)
        frame_entry.pack(pady=5, padx=20)

        # Text "y max"
        box_ymax = ttk.Label(frame_entry, text='y max : ')
        box_ymax.grid(row=0, column=2)
        # Entry "y max"
        self.ent_ymax = ttk.Entry(frame_entry)
        self.ent_ymax.grid(row=0, column=3)
        # Text "x min"
        box_xmin = ttk.Label(frame_entry, text='x min : ')
        box_xmin.grid(row=1, column=0)
        # Entry "x min"
        self.ent_xmin = ttk.Entry(frame_entry)
        self.ent_xmin.grid(row=1, column=1)
        # Text "x max"
        box_xmax = ttk.Label(frame_entry, text='x max : ')
        box_xmax.grid(row=1, column=4)
        # Entry "x max"
        self.ent_xmax = ttk.Entry(frame_entry)
        self.ent_xmax.grid(row=1, column=5)
        # Text "y min"
        box_ymin = ttk.Label(frame_entry, text='y min : ')
        box_ymin.grid(row=2, column=2)
        # Entry "y min"
        self.ent_ymin = ttk.Entry(frame_entry)
        self.ent_ymin.grid(row=2, column=3)

        #button "PREVIEW"
        button_preview = ttk.Button(self.tab, text='PREVIEW', command=lambda:self.preview_botton())
        button_preview.pack(anchor=tk.W, padx=20, pady=5)

        # 余白
        label_space = ttk.Label(self.tab, text="")
        label_space.pack(anchor=tk.W, pady=5, padx=10)

        # チェックボックス
        self.var_update = tk.BooleanVar()
        self.var_update.set(True)
        box_update = tk.Checkbutton(self.tab, text = '計測結果をBullEnvに反映', variable = self.var_update)

        #button "MEASURE by LaserSensor"
        button_measure_laser = ttk.Button(self.tab, text='MEASURE by LaserSensor', command=lambda:self.measure_laser_botton(), width=30)
        button_measure_laser.pack(anchor=tk.W, padx=20, pady=5)

        #button "MEASURE by RealSense"
        button_measure_realsense = ttk.Button(self.tab, text='MEASURE by RealSense', command=lambda:self.measure_realsense_botton(), width=30)
        button_measure_realsense.pack(anchor=tk.W, padx=20, pady=5)

        self.pile_botton()

    def lock_entry(self):
        """entryのロック"""
        self.ent_xmax.config(state='disabled')
        self.ent_xmin.config(state='disabled')
        self.ent_ymax.config(state='disabled')
        self.ent_ymin.config(state='disabled')
    
    def unlock_entry(self):
        """entryのロック解除"""
        self.ent_xmax.config(state='normal')
        self.ent_xmin.config(state='normal')
        self.ent_ymax.config(state='normal')
        self.ent_ymin.config(state='normal')
    
    def button_state_release(self):
        """ボタンロックを解除"""
        self.button_pile.config(default='normal')
        self.button_area.config(default='normal')
        self.button_all.config(default='normal')
        self.button_custom.config(default='normal')

    def pile_botton(self):
        """pileボタンを押したときの処理"""
        self.unlock_entry()
        self.ent_xmax.delete(0, tk.END)
        self.ent_xmin.delete(0, tk.END)
        self.ent_ymax.delete(0, tk.END)
        self.ent_ymin.delete(0, tk.END)
        self.ent_xmax.insert(0, self.pile_xmax)
        self.ent_xmin.insert(0, self.pile_xmin)
        self.ent_ymax.insert(0, self.pile_ymax)
        self.ent_ymin.insert(0, self.pile_ymin)
        self.lock_entry()
        self.button_state_release()
        self.button_pile.config(default='active')
        self.areatag = "pile"

    def area_botton(self):
        """areaボタンを押したときの処理"""
        self.unlock_entry()
        self.ent_xmax.delete(0, tk.END)
        self.ent_xmin.delete(0, tk.END)
        self.ent_ymax.delete(0, tk.END)
        self.ent_ymin.delete(0, tk.END)
        self.ent_xmax.insert(0, self.area_xmax)
        self.ent_xmin.insert(0, self.area_xmin)
        self.ent_ymax.insert(0, self.area_ymax)
        self.ent_ymin.insert(0, self.area_ymin)
        self.lock_entry()
        self.button_state_release()
        self.button_area.config(default='active')
        self.areatag = "area"

    def all_botton(self):
        """allボタンを押したときの処理"""
        self.unlock_entry()
        self.ent_xmax.delete(0, tk.END)
        self.ent_xmin.delete(0, tk.END)
        self.ent_ymax.delete(0, tk.END)
        self.ent_ymin.delete(0, tk.END)
        self.ent_xmax.insert(0, self.env_xmax)
        self.ent_xmin.insert(0, self.env_xmin)
        self.ent_ymax.insert(0, self.env_ymax)
        self.ent_ymin.insert(0, self.env_ymin)
        self.lock_entry()
        self.button_state_release()
        self.button_all.config(default='active')
        self.areatag = "all"
    
    def custom_botton(self):
        """customボタンを押したときの処理"""
        self.unlock_entry()
        self.button_state_release()
        self.button_custom.config(default='active')
        self.areatag = "custom"
    
    def preview_botton(self):
        """PREVIEWボタンを押したときの処理"""
        xmax, xmin, ymax, ymin = self.get_area_entry()
        self.prev.preview_measure(xmax, xmin, ymax, ymin)

    def get_area_entry(self):
        """entryの値を取得する"""
        xmax = float(eval(self.ent_xmax.get()))
        xmin = float(eval(self.ent_xmin.get()))
        ymax = float(eval(self.ent_ymax.get()))
        ymin = float(eval(self.ent_ymin.get()))
        return xmax, xmin, ymax, ymin

    def measure_laser_botton(self):
        """MEASURE_LASERボタンを押したときの処理"""

        xmax, xmin, ymax, ymin = self.get_area_entry()
        env_update = self.var_update.get()

        self.prev.preview_measure(xmax, xmin, ymax, ymin)
        
        sensor_delay = self.csvconfig.get_param('sensor_internal_delay')
        savedir = self.csvconfig.get_param('current_save_dir')
        savedir = f"{savedir}{self.areatag}/"

        self.utils.check_window("MEASURE SAND", 
                                [f'レーザーセンサで土砂形状を測定します', f'x = {xmin} ~ {xmax} [m]', f'y = {ymin} ~ {ymax} [m]'], 
                                lambda:self.env.unwrapped.robot_actions.measure_sand_laser(xmin, xmax, ymin, ymax, savedir, sensor_delay)
                                )


    def measure_realsense_botton(self):
        """MEASURE_REALSENSEボタンを押したときの処理"""
        xmax, xmin, ymax, ymin = self.get_area_entry()
        self.prev.preview_measure(xmax, xmin, ymax, ymin)

        savedir = self.csvconfig.get_param('current_save_dir')
        savedir = f"{savedir}{self.areatag}/"

        self.utils.check_window("MEASURE SAND", 
                                [f'realsenseで土砂形状を測定します', f'x = {xmin} ~ {xmax} [m]', f'y = {ymin} ~ {ymax} [m]'], 
                                lambda:self.robot.measure_sand_realsense(xmin, xmax, ymin, ymax, savedir)
                                )



