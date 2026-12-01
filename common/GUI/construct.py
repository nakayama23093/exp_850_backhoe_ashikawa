import tkinter as tk
import tkinter.ttk as ttk
from tkinter import filedialog
import csv
import numpy as np

from common.exp_base import ExpBase2

from common.GUI.utils import Utils

class construct_tab():
    def __init__(self, env, tab, preview):
        self.env = env
        self.tab = tab
        self.prev = preview
        self.utils = Utils()

        ## デフォルト値の設定(シミュレータ座標系)
        self.start_end_path = None
        self.default_open_dir = r'./'
        self.route_list = None

        self.gui()

    
    def gui(self):
        """インターフェースを表示"""

        # Text "MEASURE SAND"
        label_title = ttk.Label(self.tab, text="EXECUTE PATH")
        label_title.pack(anchor=tk.W, pady=10, padx=10)

        # ファイル選択フレーム
        file_frame = ttk.Frame(self.tab)
        file_frame.pack(anchor=tk.W, padx=20, pady=10)

        #　Text "start end path file" の作成と配置
        label = tk.Label(file_frame, text = "start end path file : ")
        label.pack(side = tk.LEFT)
        
        # テキストボックスの作成と配置
        self.ent_path = tk.Entry(file_frame, width = 50)
        self.ent_path.insert(tk.END, self.default_open_dir)
        self.ent_path.pack(side = tk.LEFT)
        
        # "OPEN" ボタンの作成と配置
        button_file = ttk.Button(file_frame, text = 'OPEN', width = 10, command=lambda:self.open_botton())
        button_file.pack(side = tk.LEFT)

        # Treeviewの作成
        tree_frame = ttk.Frame(self.tab)
        tree_frame.pack(anchor=tk.W, padx=10, pady=0)
        tree_scrollY = tk.Scrollbar(tree_frame, orient='vertical')
        tree_scrollY.pack(side='right', fill='y')

        columns = ("No.", "xs", "xe", "ys", "ye", "zs", "ze")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=12, yscrollcommand=tree_scrollY.set)
        for col in columns:
            self.tree.column(col, width=80, stretch=True, anchor="center")
            self.tree.heading(col, text=col)
        self.tree.pack(padx=0, pady=10)


        # プレビューボタン
        button_preview = ttk.Button(self.tab, text='PREVIEW', command=lambda:self.preview_botton())
        button_preview.pack(anchor=tk.W, padx=20, pady=10)


        # 実行ボタン
        button_execute = ttk.Button(self.tab, text='EXECUTE !', command=lambda:self.execute_botton())
        button_execute.pack(anchor=tk.W, padx=20, pady=10)

    def open_botton(self):
        """OPENボタンを押したときの処理"""
        file_path = filedialog.askopenfilename(filetypes = [("CSV files", "*.csv")], initialdir = self.ent_path.get())
        self.ent_path.delete(0, tk.END)
        self.ent_path.insert(tk.END, file_path)
        self.read_csv()
    
    def execute_botton(self):
        """EXECUTEボタンを押したときの処理"""
        routes = np.array(self.route_list)
        routes = routes[:, 1:]
        if self.if_exist_route():
            #self.prev.preview_path(self.route_list)
            self.utils.check_window('EXECUTE PATH', ['撒き出しを開始します', f'file : {self.ent_path.get()}'], 
                                    self.env.unwrapped.steps_with_routes(routes=routes))
        
    def read_csv(self):
        """csvファイルを読み込み表示する"""
        ## ファイルの読み込み
        filepath = self.ent_path.get()
        path_np = np.loadtxt(filepath, delimiter=",")
        self.start_end_path = path_np.tolist()
        self.update_tree(path_np)
    
    def update_tree(self, path_np):
        """treeviewを更新する"""

        ##　treeを初期化
        for i in self.tree.get_children():
            self.tree.delete(i)
        
        route_list = []
        for i in range(int(path_np.shape[0]/2)):
            row = 2*i
            route = [path_np[row, 1], path_np[row+1, 1], path_np[row, 0], path_np[row+1, 0], path_np[row, 2], path_np[row+1, 2]]
            route_list.append(route)
            route.insert(0, i+1)
            self.tree.insert("", "end", values=route)
        self.route_list = route_list
    
    def preview_botton(self):
        """PREVIEWボタンを押したときの処理"""
        if self.if_exist_route():
            self.prev.preview_path(self.route_list)
    
    def if_exist_route(self):
        if self.route_list is None:
            self.utils.check_window('EXECUTE PATH', ['ファイルを読み込んでください'])
            return False
        else:
            return True
    
