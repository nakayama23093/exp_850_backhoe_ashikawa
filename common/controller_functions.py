import time
import pygame
from pygame.locals import QUIT, Rect
import os
os.environ['SDL_AUDIODRIVER'] = 'directx'


class ControllerFunctions:
    """
    コントローラー周りのクラス
    """
    def __init__(self):
        self.show_display = True
        self.stick_deadzone_range = 0.05
        self.trigger_deadzone_range = 0.1
    
    def initialize_controller(self):
        """コントローラーのセットアップ"""
        pygame.init()

        # size of window
        SCREEN_WIDTH = 350
        SCREEN_HEIGHT = 250
        
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))

        self.pad = pygame.joystick.Joystick(0)
        self.pad.init()
        self.controller_info = self.get_controller_info()
    
    def close_window(self):
        pygame.quit()
    
    def get_controller_info(self):
        """コントローラーの情報を取得する"""
        info = {}
        info["num_buttons"] = self.pad.get_numbuttons()
        info["num_axes"] = self.pad.get_numaxes()
        info["num_hats"] = self.pad.get_numhats()
        return info

    def get_controller_status(self):
        """コントローラーの入力ステータスを取得する"""
        events = pygame.event.get()
        status = {}
        status["A"] = self.pad.get_button(0)  # 0 -> 1
        status["B"] = self.pad.get_button(1)
        status["X"] = self.pad.get_button(2)
        status["Y"] = self.pad.get_button(3)

        status["LB"] = self.pad.get_button(4)  # 0 -> 1
        status["RB"] = self.pad.get_button(5)

        LT = self.pad.get_axis(2)  # -1 -> 1
        RT = self.pad.get_axis(5)
        LT = (LT+1)/2  # 0 -> 1 に正規化
        RT = (RT+1)/2
        status["LT"] = self.trigger_deadzone(LT)
        status["RT"] = self.trigger_deadzone(RT)

        status["BACK"] = self.pad.get_button(6)
        status["START"] = self.pad.get_button(7)

        status["LS"] = self.pad.get_button(9) # stick push 0 -> 1
        status["RS"] = self.pad.get_button(10)

        status["LOGI"] = self.pad.get_button(8)  # 中央ロジクールボタン 0 -> 1

        LX = self.pad.get_axis(0)  # Left Stick -1(left) <- 0 -> 1(right)
        LY = -self.pad.get_axis(1)  # Left Stick -1(down) <- 0 -> 1(up)
        status["LX"], status["LY"] = self.stick_deadzone(LX, LY)
        RX = self.pad.get_axis(3)  # Right Stick -1(left) <- 0 -> 1(right)
        RY = -self.pad.get_axis(4)  # Right Stick -1(down) <- 0 -> 1(up)
        status["RX"], status["RY"] = self.stick_deadzone(RX, RY)

        status["HATX"] = self.pad.get_hat(0)[0]  # 十字キー -1(left) <- 0 -> 1(right)
        status["HATY"] = self.pad.get_hat(0)[1]  # 十字キー -1(down) <- 0 -> 1(up)

        if self.show_display:
            self.show_pad(status)

        return status
    
    def stick_deadzone(self, X, Y):
        """スティックのデッドゾーン処理"""
        if X**2 + Y**2 < self.stick_deadzone_range**2:
            return 0, 0
        else:
            return X, Y
    
    def trigger_deadzone(self, value):
        """トリガーのデッドゾーン処理"""
        if value < self.trigger_deadzone_range:
            return 0
        else:
            return value

    def show_pad(self, status):
        
        font = pygame.font.Font(None, 18)

        # Position of Joystick
        LXp = int((status["LX"] + 1) * 20 + 100)     #LeftStickX
        LYp = int((-status["LY"] + 1) * 20 + 150)     #LeftStickY
        RXp = int((status["RX"] + 1) * 20 + 200)     #RightStickX
        RYp = int((-status["RY"] + 1) * 20 + 150)     #RightStickY

        # refresh window
        self.screen.fill((0,40,0))

        pygame.draw.circle(self.screen, (255,255,255), (120,170), 40, status["LS"])
        pygame.draw.circle(self.screen, (255,255,255), (220,170), 40, status["RS"])
        pygame.draw.circle(self.screen, (0,255,0), (LXp, LYp), 5)
        pygame.draw.circle(self.screen, (0,255,0), (RXp, RYp), 5)

        pygame.draw.rect(self.screen, (255,255,255), Rect(30,100,15,15), status["HATX"]<-0.1)
        pygame.draw.rect(self.screen, (255,255,255), Rect(70,100,15,15), status["HATX"]>0.1)
        pygame.draw.rect(self.screen, (255,255,255), Rect(50,80,15,15), status["HATY"]>0.1)
        pygame.draw.rect(self.screen, (255,255,255), Rect(50,120,15,15), status["HATY"]<-0.1)

        pygame.draw.rect(self.screen, (255,255,255), Rect(250,100,15,15), status["X"])
        pygame.draw.rect(self.screen, (255,255,255), Rect(270,120,15,15), status["A"])
        pygame.draw.rect(self.screen, (255,255,255), Rect(290,100,15,15), status["B"])
        pygame.draw.rect(self.screen, (255,255,255), Rect(270,80,15,15), status["Y"])

        pygame.draw.rect(self.screen, (255,255,255), Rect(30,50,50,15), status["LB"])
        pygame.draw.rect(self.screen, (255,255,255), Rect(250,50,50,15), status["RB"])
        pygame.draw.rect(self.screen, (255,255,255), Rect(30,30,int(50*status["LT"]),15), 0)
        pygame.draw.rect(self.screen, (255,255,255), Rect(300-int(50*status["RT"]),30,int(50*status["RT"]),15), 0)

        pygame.draw.rect(self.screen, (255,255,255), Rect(120,80,20,15), status["BACK"])    #Back
        pygame.draw.rect(self.screen, (255,255,255), Rect(200,80,20,15), status["START"])    #Start
        pygame.draw.rect(self.screen, (255,255,255), Rect(155,90,30,20), status["LOGI"])

        #Show value
        text = font.render("X: {:.3f}".format(status["LX"]), True, (255,255,255))
        self.screen.blit(text, [10,180])
        text = font.render("Y: {:.3f}".format(status["LY"]), True, (255,255,255))
        self.screen.blit(text, [10,200])
        text = font.render("Rx: {:.3f}".format(status["RX"]), True, (255,255,255))
        self.screen.blit(text, [270,180])
        text = font.render("Ry: {:.3f}".format(status["RY"]), True, (255,255,255))
        self.screen.blit(text, [270,200])

        text = font.render("LT: {:.3f}".format(status["LT"]), True, (255,255,255))
        self.screen.blit(text, [10,220])
        text = font.render("RT: {:.3f}".format(status["RT"]), True, (255,255,255))
        self.screen.blit(text, [270,220])

        pygame.display.update()


if __name__ == "__main__":
    controller = ControllerFunctions()
    controller.initialize_controller()
    print(controller.controller_info)

    while True:
        print(controller.get_controller_status())
        time.sleep(0.01)





