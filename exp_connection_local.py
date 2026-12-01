import numpy as np
import datetime
from zoneinfo import ZoneInfo
import os
import csv
import time
import pickle

from exp_connection_local_controller import LocalController

class Local():
    def __init__(self):
        ## リモート通信のための処理
        
        # self.parent_dir = "/run/user/1000/gvfs/smb-share:server=172.20.19.102,share=nfs/nakayama/model_based_2024_gen2/exp_connection/"
        self.parent_dir = "/run/user/1000/gvfs/smb-share:server=172.20.19.102,share=nfs/taniguchi/cutting_curve/bullenv_str/exp_connection/"
        self.data_dir = f"{self.parent_dir}data/"
        self.connection_interval = 1
        self.direction_tag = "l2r"

        self.pipeline_path = f"{self.parent_dir}pipeline.csv"
        self.current_line = len(self.read(check=False))
        command = ["initialized"]
        self.write(command)

        self.controller = LocalController()

        print(f"[Local] initialized with pipeline : {self.pipeline_path}")

    def get_time(self):
        now = datetime.datetime.now(ZoneInfo("Asia/Tokyo"))
        now = "{:04}_{:02}{:02}_{:02}{:02}_{:02}".format(
            now.year,
            now.month,
            now.day,
            now.hour,
            now.minute,
            now.second
            )
        return now
    
    def write(self, cmd):
        line = self.current_line
        now = self.get_time()
        cmd.insert(0, now)
        cmd.insert(0, line)
        cmd.insert(0, self.direction_tag)

        for col in range(len(cmd)):
            cmd[col] = str(cmd[col])
            if cmd[col][0] != " " and col != 0:
                cmd[col] = " " + cmd[col]

        with open(self.pipeline_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cmd)
        
        self.current_line += 1
    
    def read(self, check=True):
        commands = []
        with open(self.pipeline_path, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                row = [txt.strip() for txt in row]
                commands.append(row)
        
        if check:
            if len(commands) > self.current_line:
                num_lines = len(commands)
                commands = commands[self.current_line:]
                commands = [commands[k][3:] for k in range(len(commands))]
                self.current_line = num_lines
            else:
                commands = None
        return commands
    
    def standby(self):
        print("="*40)
        print(f"[Local] standby")
        print("="*40)
        while True:
            time.sleep(self.connection_interval)
            try:
                commands = self.read()
            except:
                continue

            if commands == None:
                continue
            else:
                for cmd in commands:
                    print("[Local] command received: ", cmd)
                    self.command_launcher(cmd)


    def load_data(self, name):
        while True:
            time.sleep(self.connection_interval)
            try:
                with open(f"{self.data_dir}{name}", "rb") as f:
                    data = pickle.load(f)
                break
            except:
                continue
        print(f"[Local] data loaded: {name}")
        return data

    def save_data(self, name, data):
        os.makedirs(self.data_dir, exist_ok=True)
        with open(f"{self.data_dir}{name}", "wb") as f:
            pickle.dump(data, f)
            f.close()
        print(f"[Local] data saved: {self.data_dir}{name}")

    def return_over(self):
        cmd = ["over"]
        self.write(cmd)
        
    def command_launcher(self, cmd):
        if cmd[0] == "make_mound":
            self.controller.make_mound()
        elif cmd[0] == "make_mound_2":
            self.controller.make_mound_2()
        elif cmd[0] == "setup_sand_pool":
            self.controller.setup_sand_pool()
        elif cmd[0] == "make_pile":
            data = self.load_data(cmd[1])
            self.controller.make_pile(x=data['x'], y=data['y'])
        elif cmd[0] == "get_dem":
            data = self.load_data(cmd[1])
            returns = self.controller.get_dem(
                Md=data['Md'],
                xmin=data['xmin'],
                xmax=data['xmax'],
                ymin=data['ymin'],
                ymax=data['ymax']
            )
            self.save_data(cmd[2], returns)
        elif cmd[0] == "execute_path":
            data = self.load_data(cmd[1])
            path = data['path']
            self.controller.execute_path(path)
        elif cmd[0] == "return_over":
            self.return_over()
        else:
            print(f"command: {cmd[0]} not found")


if __name__ == "__main__":
    local = Local()
    local.standby()