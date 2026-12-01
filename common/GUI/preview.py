import matplotlib.pyplot as plt
from matplotlib import patches

from adjustText import adjust_text
import tkinter

class preview():
    def __init__(self):

        ## デフォルト値の設定
        self.target_area_xmin = -12
        self.target_area_xmax = 0
        self.target_area_ymin = 0
        self.target_area_ymax = 5.2

        self.mound_width = 12

        self.fig, self.ax = None, None


    def generate_env(self):
        """基礎マウンドと目標範囲を描画"""
        """基礎マウンドと目標範囲を描画"""
        if len(plt.get_fignums())==0:
            self.fig, self.ax = plt.subplots()
            self.fig.canvas.manager.set_window_title("Preview")
        
        self.ax.clear()

        area = patches.Rectangle(
            xy=(self.target_area_xmin, self.target_area_ymin), 
            width=self.target_area_xmax - self.target_area_xmin, 
            height=self.target_area_ymax - self.target_area_ymin, 
            ec='green', 
            fc='green',
            alpha=0.1
            )
        
        mound = patches.Polygon(
            xy=[(0, -12), (0, 0), (-self.mound_width, 0), (-self.mound_width, -12)], 
            closed=False,
            ec='orange',
            fc='orange',
            alpha=0.1 
            )
        
        self.ax.add_patch(mound)
        self.ax.add_patch(area)
    

    def preview_place(self, x, y, x0, y0):
        """土砂山配置図を描画"""
        """土砂山配置図を描画"""
        self.generate_env()
        origin = patches.Circle(xy=(x0, y0), radius=0.1, ec='black', fc='black')
        self.ax.add_patch(origin)
        center = patches.Circle(xy=(x, y), radius=0.1, ec='red', fc='red')
        self.ax.add_patch(center)
        circle = patches.Circle(xy=(x, y), radius=3.2, ec='red', fc='red', hatch='//', alpha=0.1)
        self.ax.add_patch(circle)
        self.ax.axis('tight')
        self.ax.set_aspect('equal')
        #plt.show(block=False)
        plt.pause(0.001)

    def preview_measure(self, xmax, xmin, ymax, ymin):
        """測定領域を描画"""
        """測定領域を描画"""
        self.generate_env()
        measure_area = patches.Rectangle(
            xy=(xmin, ymin), 
            width=xmax - xmin, 
            height=ymax - ymin, 
            ec='blue', 
            fc='blue',
            hatch='//',
            alpha=0.1
            )
        self.ax.add_patch(measure_area)
        self.ax.axis('tight')
        self.ax.set_aspect('equal')
        #plt.show(block=False)
        plt.pause(0.001)

    def preview_path(self, route_list):
        """撒き出し経路を描画"""
        """撒き出し経路を描画"""
        self.generate_env()

        index = []
        for i in range(len(route_list)):
            _, x0, x1, y0, y1, z0, z1 = route_list[i]
            self.ax.plot([x0, x1], [y0, y1], linestyle='-', marker='o', markersize=5)
            index.append(plt.text(x0-0.1, y0-2, f" {i+1} ", fontsize=8))
        adjust_text(index)

        self.ax.axis('tight')
        self.ax.set_aspect('equal')
        #plt.show(block=False)
        plt.pause(0.001)
