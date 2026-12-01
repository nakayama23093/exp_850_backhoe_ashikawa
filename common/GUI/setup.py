import tkinter as tk
import tkinter.ttk as ttk

from common.exp_base import ExpBase2

from common.GUI.utils import Utils

class setup_tab(ExpBase2):
    def __init__(self, env, tab, preview):
        super().__init__()
        self.env = env
        self.prev = preview
        self.tab = tab
        self.utils = Utils()

        ## デフォルト値の設定(シミュレータ座標系)
        self.sand_x0 = env.simulator_env.unwrapped.params['POx']
        self.sand_y0 = env.simulator_env.unwrapped.params['POy']
        self.sand_dx = 0
        self.sand_dy = 0

        self.gui()

    
    def gui(self):        
        """インターフェースを表示"""
        ## 保存ディレクトリの設定

        label_reset = ttk.Label(self.tab, text="RESET")
        label_reset.pack(anchor=tk.W, padx=20, pady=2)
        
        frame_reset = ttk.Frame(self.tab)
        frame_reset.pack(anchor=tk.W, padx=40, pady=0)

        frame_option = ttk.Frame(frame_reset)
        frame_option.pack(anchor=tk.W, padx=0, pady=0)

        self.var_sub_sand = tk.BooleanVar()
        self.var_sub_sand.set(True)
        box_sub_sand = tk.Checkbutton(frame_option, text = '土砂山作成後にサブサンドを設置', variable = self.var_sub_sand)
        
        box_sub_sand.grid(column=0, row=0, padx=0, sticky=tk.W)

        self.var_manual_pile_pos = tk.BooleanVar()
        box_manual_pile_pos = tk.Checkbutton(frame_option, text = '下記の土砂山配置を使用', variable = self.var_manual_pile_pos)
        box_manual_pile_pos.grid(column=0, row=1, padx=0, sticky=tk.W)

        button_reset = ttk.Button(frame_reset, text='RESET', command=lambda:self.reset_botton())
        button_reset.pack(anchor=tk.W, padx=0, pady=2)

        # 余白
        label_space = ttk.Label(frame_reset, text="")
        label_space.pack(pady=0, padx=10)

        ## MAKE SAND
        label_ms = ttk.Label(frame_reset, text="(RESET) MAKE MOUND")
        label_ms.pack(anchor=tk.W, pady=2, padx=20)

        frame_ms = ttk.Frame(frame_reset)
        frame_ms.pack(anchor=tk.W)


        button_m1 = ttk.Button(frame_reset, text='MAKE', command=lambda:self.make_botton())
        button_m1.pack(anchor=tk.W, padx=40, pady=2)

        # 余白
        label_space = ttk.Label(frame_reset, text="")
        label_space.pack(pady=0, padx=10)

        ## PLACE SAND
        label_ps = ttk.Label(frame_reset, text="(RESET) PLACE PILE")
        label_ps.pack(anchor=tk.W, padx=20, pady=2)
        frame_ps = ttk.Frame(frame_reset)
        frame_ps.propagate(False)
        frame_ps.pack(anchor=tk.W, padx=40, pady=2)


        box_1 = ttk.Label(frame_ps, text='基準座標')
        box_1.grid(row=0, column=1)
        box_2 = ttk.Label(frame_ps, text='偏差')
        box_2.grid(row=0, column=3)

        box_x0 = ttk.Label(frame_ps, text='x [m] : ')
        box_x0.grid(row=1, column=0)
        self.ent_x0 = ttk.Entry(frame_ps, width=8)
        self.ent_x0.insert(0, self.sand_x0)
        self.ent_x0.grid(row=1, column=1)
        self.ent_x0.config(state='disabled')

        box_dx = ttk.Label(frame_ps, text=' + ')
        box_dx.grid(row=1, column=2)
        self.ent_dx = ttk.Entry(frame_ps, width=8)
        self.ent_dx.insert(0, self.sand_dx)
        self.ent_dx.grid(row=1, column=3)

        box_y0 = ttk.Label(frame_ps, text='y [m] : ')
        box_y0.grid(row=2, column=0)
        self.ent_y0 = ttk.Entry(frame_ps, width=8)
        self.ent_y0.insert(0, self.sand_y0)
        self.ent_y0.grid(row=2, column=1)
        self.ent_y0.config(state='disabled')

        box_dy = ttk.Label(frame_ps, text=' + ')
        box_dy.grid(row=2, column=2)
        self.ent_dy = ttk.Entry(frame_ps, width=8)
        self.ent_dy.insert(0, self.sand_dy)
        self.ent_dy.grid(row=2, column=3)

        button_preview = ttk.Button(frame_reset, text='previw', command=lambda:self.preview_botton())
        button_preview.pack(anchor=tk.W, padx=40, pady=2)

        frame_place = ttk.Frame(frame_reset)
        frame_place.propagate(False)
        frame_place.pack(anchor=tk.W, padx=40, pady=0)

        button_place_auto = ttk.Button(frame_place, text='PLACE Auto', command=lambda:self.place_auto_botton())
        button_place_auto.grid(row=0, column=0, padx=0, pady=2)

        button_place_manual = ttk.Button(frame_place, text='PLACE with Funnel', command=lambda:self.place_manual_botton())
        button_place_manual.grid(row=0, column=1, padx=5, pady=2)
    
        # 余白
        label_space = ttk.Label(frame_reset, text="")
        label_space.pack(pady=0, padx=10)

        ## PLACE SUB SAND
        label_subsand = ttk.Label(frame_reset, text="(RESET) PLACE SUB SAND")
        label_subsand.pack(anchor=tk.W, padx=20, pady=2)

        button_subsand = ttk.Button(frame_reset, text='PLACE', command=lambda:self.subsand_botton())
        button_subsand.pack(anchor=tk.W, padx=40, pady=2)
        


    def make_botton(self):
        """MAKEボタンを押したときの処理"""
        # make_left = self.var_left.get()
        
        message = ['土砂マウンドを作成します']

        # if make_left:
        #     message.append('- 左端を成形する')
        # else:
        #     message.append('- 左端を成形しない')

        self.utils.check_window(
            title="MAKE SAND", 
            message=message, 
            ok_func=lambda:self.env.unwrapped.make_mound()
            )
        
    # def get_dir_entry(self):
    #     """entryの値を取得する"""
    #     dir = self.ent_path.get()
    #     return dir

    def get_place_entry(self):
        """entryの値を取得する"""
        x0 = float(eval(self.ent_x0.get()))
        y0 = float(eval(self.ent_y0.get()))
        dx = float(eval(self.ent_dx.get()))
        dy = float(eval(self.ent_dy.get()))
        return x0, y0, dx, dy

    def preview_botton(self):
        """PREVIEWボタンを押したときの処理"""
        x0, y0, dx, dy = self.get_place_entry()
        self.prev.preview_place(x=x0+dx, y=y0+dy, x0=x0, y0=y0)

    def reset_botton(self):
        """RESETボタンを押したときの処理"""

        options = {}
        message=['環境のリセットを行います']
        
        place_sub_sand = self.var_sub_sand.get()
        if place_sub_sand:
            message.append("- サブサンドを配置する")
        else:
            message.append("- サブサンドを配置しない")


        manual_pile_pos = self.var_manual_pile_pos.get()
        if manual_pile_pos:
            x0, y0, dx, dy = self.get_place_entry()
            x = x0 + dx
            y = y0 + dy
            message.append(f"- 土砂山の座標を指定 : x = {x} [m], y = {y} [m]")
            options['pile_position'] = (dx, dy)
        else:
            message.append("- Config準拠の土砂山座標")

        self.utils.check_window(
            title="ENV.RESET", 
            message=message, 
            ok_func=lambda:self.env.reset(
                options={
                    'place_sub_sand':place_sub_sand, 
                    }
                    )
            )


    def place_auto_botton(self):
        """PLACEボタンを押したときの処理"""
        x0, y0, dx, dy = self.get_place_entry()
        x = x0 + dx
        y = y0 + dy

        self.preview_botton()

        self.utils.check_window(
            title="ENV.MOUNT_PLACE -AUTO-", 
            message=['土砂山を配置します', f'x = {x} [m] ,  y = {y} [m]'], 
            ok_func=lambda:self.place_auto(x, y)
            )

    def place_auto(self, x, y):
        self.env.robot_actions.scoop_sand()
        self.env.robot_actions.place_sand(x, y)

    def place_manual_botton(self):
        """PLACEボタンを押したときの処理"""
        x0, y0, dx, dy = self.get_place_entry()
        x = x0 + dx
        y = y0 + dy

        self.preview_botton()

        self.utils.check_window(
            title="ENV.MOUNT_PLACE -MANUAL-", 
            message=['土砂を漏斗で投入します', f'x = {x} [m] ,  y = {y} [m]'], 
            ok_func=lambda:self.place_sand_wait()
            )

    def place_sand_wait(self):
        """土砂を流し込むまで待機する"""
        x0, y0, dx, dy = self.get_place_entry()
        x = x0 + dx
        y = y0 + dy

        self.env.unwrapped.robot_actions.place_sand_start(x, y)

        self.utils.check_window(
            title="PLACE SAND", 
            message=['土砂を投入しました', f'x = {x} [m] ,  y = {y} [m]'], 
            ok_func=lambda:self.env.unwrapped.robot_actions.place_sand_end(x, y)
            )
    
    def subsand_botton(self):
        """PLACEサブサンドボタンを押したときの処理"""
        self.utils.check_window(
            title="PLACE SUB SAND", 
            message=['サブサンドを配置します'], 
            ok_func=lambda:self.place_sub_sand()
            )
    
    def place_sub_sand(self):
        self.env.unwrapped.robot_actions.scoop_sand(surikiri=False)
        self.env.unwrapped.robot_actions.place_sub_sand()

    

