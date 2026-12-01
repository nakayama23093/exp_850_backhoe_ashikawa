
import numpy as np
from common.exp_base import ExpBase2
from common.robot_actions2 import RobotActions
from common.astra2_functions import Astra2Functions
import time

class LocalController(ExpBase2):
    def __init__(self):
        self.robot_actions = RobotActions()
        self.sensor_functions = Astra2Functions()

    def make_mound_old(self):
        print("[LocalController] called 'make_mound'")
        self.robot_actions.make_mound()
    def setup_sand_pool(self):
        print("[LocalController] callsed 'setup_sand_pool'")
        self.robot_actions.setup_sand_pool()
    def make_pile(self, x, y):
        print(f"[LocalController] called 'make_pile': {x}, {y}")
        self.robot_actions.scoop_sand(surikiri=True)
        self.robot_actions.place_sand(x, y)
    def get_dem(self, Md, xmin, xmax, ymin, ymax):
        time.sleep(5)
        dem = self.sensor_functions.measure_sand_astra2(Md, xmin, xmax, ymin, ymax)
        return {"dem": dem}
    def execute_path(self, path):
        print(f"[LocalController] called 'execute_paths': {path}")
        for route in path:
            self.robot_actions.execute_route(route)
        self.robot_actions.safe_reset()
    def make_mound(self):
        print("[LocalController] called 'make_mound'")
        self.robot_actions.wipe_out()
        # self.robot_actions.setup_sand_pool()
    def make_mound_2(self):
        print("[LocalController] called 'make_mound_2'")
        self.robot_actions.setup_sand_pool()

    







