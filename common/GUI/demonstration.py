import tkinter as tk
import tkinter.ttk as ttk

import time

from common.exp_base import ExpBase2

from common.GUI.utils import Utils
from error_logger import execute_with_logger

class demonstration_tab(ExpBase2):
    def __init__(self, env, tab, preview):
        super().__init__()
        self.env = env
        self.tab = tab
        self.prev = preview
        self.utils = Utils()

        self.gui()


    def gui(self):
        """インターフェースを表示"""
        # Text "DEMONSTRATION"
        label_title = ttk.Label(self.tab, text="DEMONSTRATION")
        label_title.pack(anchor=tk.W, pady=5, padx=10)

        #button "construction_demo"
        button_construction_demo = ttk.Button(self.tab, text='Construction Demo by PPO Model', 
                                              command=lambda:self.utils.check_window('PPO Construction Demo', 
                                                                                     ['PPOモデルによる撒き出しを開始します'], 
                                                                                     lambda:self.PPO_construction_demo()), 
                                              width=30)
        button_construction_demo.pack(anchor=tk.W, padx=20, pady=5)

        #button "scoop_sand"
        button_scoop_sand = ttk.Button(self.tab, text='Scoop Sand', 
                                         command=lambda:self.utils.check_window('Scoop Sand', 
                                                                                ['ショベルで土砂をすくい取ります'], 
                                                                                lambda:self.scoop_sand()), 
                                          width=30)
        button_scoop_sand.pack(anchor=tk.W, padx=20, pady=5)

        #button "setup_sand_pool"
        setup_sand_pool = ttk.Button(self.tab, text='Setup Sand Pool', 
                                         command=lambda:self.utils.check_window('Setup Sand Pool', 
                                                                                ['砂池を整えます'], 
                                                                                lambda:self.setup_sand_pool()), 
                                          width=30)
        setup_sand_pool.pack(anchor=tk.W, padx=20, pady=5)

        #button "place_sand"
        place_sub_sand = ttk.Button(self.tab, text='Place Sand', 
                                         command=lambda:self.utils.check_window('Place Sand', 
                                                                                ['土砂山を配置します'], 
                                                                                lambda:self.place_sand()), 
                                          width=30)
        place_sub_sand.pack(anchor=tk.W, padx=20, pady=5)

        #button "place_sub_sand"
        place_sub_sand = ttk.Button(self.tab, text='Place Sub Sand', 
                                         command=lambda:self.utils.check_window('Place Sub Sand', 
                                                                                ['基礎マウンド作るとき用の砂を置きます'], 
                                                                                lambda:self.place_sub_sand()), 
                                          width=30)
        place_sub_sand.pack(anchor=tk.W, padx=20, pady=5)

    def logging_PPO_construction_demo(self, *args, **kwargs):
        return execute_with_logger(self.PPO_construction_demo, *args, **kwargs)

    def PPO_construction_demo(self):
        """PPOモデルによる撒き出しデモを開始"""
        ## ここに処理を記述
        print("DEMO START")
        start_time = time.time()
        #raise ValueError(" error test ")
        self.robot.make_mound(make_left=False, make_behind=False)
        self.robot.scoop_sand()
        self.robot.place_sand(x=-6.8, y=-4.25)
        self.robot.scoop_sand()
        self.robot.place_sub_sand()

        # 土砂山周辺の測定領域 [pile]
        pile_xmin = -6-6
        pile_xmax = -6+6
        pile_ymin = -4.25-5
        pile_ymax = -4.25+5
        # 目標範囲の測定領域 [area]
        area_xmin = -13
        area_xmax = 1
        area_ymin = -1
        area_ymax = 6.2

        # 土砂山周辺を計測
        sensor_delay = self.csvconfig.get_param('sensor_internal_delay')
        savedir = self.csvconfig.get_param('current_save_dir')
        savedir = f"./"
        self.robot.measure_sand_laser(pile_xmin, pile_xmax, pile_ymin, pile_ymax, savedir, sensor_delay)

        # dem.csvから経路を推論
        from validation_for_exp import main as validation
        #model_path = r'./learn_log/2024_0726_demo/best_model.zip'
        #model_path = r'./learn_log/AiC_conventional_best_model_208000_0.92699/PPO_model.zip'
        model_path = r'./learn_log/AiC_proposed_best_model_392000_0.92209/PPO_model.zip'
        save_dir = r'./validation_for_exp_result'
        dem_path = r'./dem.csv'
        save_dir_date = validation(model_path, save_dir, dem_path)

        # start_end_path.csvに基づき撒き出し
        route_list = self.read_csv(r"./start_end_path.csv")
        self.robot.execute_path_csv(route_list)

        # 撒き出した範囲をレーザー距離計で計測
        self.robot.measure_sand_laser(area_xmin, area_xmax, area_ymin, area_ymax, savedir, sensor_delay)

        end_time = time.time()
        print(f"DEMO END: {int((end_time - start_time)//60)} min {int((end_time - start_time)%60)} sec")

        # 撒き出し後の形状と充填率を表示
        from calc_fillingrate_classic import main as calc_fillrate
        calc_fillrate(save_dir_date)

    def scoop_sand(self):
        """ショベルで土砂を掬う"""
        print("SCOOP SAND START")
        self.env.robot_actions.scoop_sand()

    def place_sand(self):
        """ショベルで土砂山を配置"""
        print("PLACE SAND START")
        self.env.robot_actions.place_sand(x=-6.8, y=-4.25)

    def setup_sand_pool(self):
        """ショベルで砂を掬えるように砂池を整える"""
        print("SETUP SAND POOL START")
        self.env.robot_actions.setup_sand_pool()

    def place_sub_sand(self):
        """基礎マウンド作るとき用の砂を置きます"""
        print("Place Sub Sand Start")
        self.env.robot_actions.scoop_sand(surikiri=False)
        self.env.robot_actions.place_sub_sand()


