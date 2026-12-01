
import argparse
import gymnasium as gym

import tkinter as tk
import tkinter.ttk as ttk

from common.GUI.setup import setup_tab
from common.GUI.measure import measure_tab
from common.GUI.construct import construct_tab
from common.GUI.setting import setting_tab
from common.GUI.demonstration import demonstration_tab

from common.GUI.preview import preview

from common.bullenv_wrapper import BullEnvWrapper
from bullenvs import *
from common.sensor_functions import SensorFunctions
from common.astra2_functions import Astra2Functions
from common.robot_actions2 import RobotActions



if __name__ == '__main__':

    '''コマンドライン引数を受け取る'''
    parser = argparse.ArgumentParser()
    parser.add_argument("-envkey", type=str, default='bullenv-master')

    '''パラメータ辞書を生成'''
    args = vars(parser.parse_args())

    '''シミュレーション環境の作成'''
    print("="*50)
    print(f"[main] BullEnv : '{args['envkey']}' is called.")
    print("="*50)
    simulator_env = gym.make(args['envkey'])

    '''ベースクラスを作成'''
    # sensor_class = SensorFunctions()
    sensor_class = Astra2Functions()
    robot_actions = RobotActions(sensor_class)

    '''実験環境でラップ'''
    experiment_env = gym.make('experiment', kwargs={'simulator_env':simulator_env, 'robot_actions': robot_actions})

    #メインウィンドウの作成
    root = tk.Tk()
    width = 640
    height = 640
    main = root.geometry(f'{str(width)}x{str(height)}')
    root.title('850 Experiment System')

    # Notebookウィジェットの作成
    notebook = ttk.Notebook(root)

    # タブの作成
    tab_one = tk.Frame(notebook)
    tab_two = tk.Frame(notebook)
    tab_three = tk.Frame(notebook)
    tab_four = tk.Frame(notebook)
    tab_five = tk.Frame(notebook)

    #プレビューに使用するクラス
    prev = preview()

    # tab_oneに配置するウィジェットの作成
    setup = setup_tab(env=experiment_env, tab=tab_one, preview=prev)
    measure = measure_tab(env=experiment_env, tab=tab_two, preview=prev)
    construct = construct_tab(env=experiment_env, tab=tab_three, preview=prev)
    setting = setting_tab(env=experiment_env, tab=tab_four, preview=prev)
    demonstration = demonstration_tab(env=experiment_env, tab=tab_five, preview=prev)

    # notebookにタブを追加
    notebook.add(tab_one, text=  "       SETUP       ")
    notebook.add(tab_two, text=  "      MEASURE      ")
    notebook.add(tab_three, text="     CONSTRUCT     ")
    notebook.add(tab_four, text= "      SETTING      ")
    notebook.add(tab_five, text= "   DEMONSTRATION   ")

    # ウィジェットの配置
    notebook.pack(expand=True, fill='both', padx=10, pady=10)

    # アタッチメントの初期化
    setting.reset_attachment()

    # メインループ
    root.mainloop()