
from math import ceil
from math import floor
from typing import List
import serial
import serial.tools.list_ports
import time
from common.exp_base import ExpBase2

class SensorFunctions(ExpBase2):
    """
    センサ周りのクラス
    """

    def __init__(self, comport=None) -> None:
        ports = list(serial.tools.list_ports.comports())

        if comport==None:
            for p in ports:
                # print(p)
                # print(" device       :", p.device)
                # print(" name         :", p.name)
                # print(" description  :", p.description)
                # print(" hwid         :", p.hwid)
                # print(" vid          :", p.vid)
                # print(" pid          :", p.pid)
                # print(" serial_number:", p.serial_number)
                # print(" location     :", p.location)
                # print(" manufactuer  :", p.manufacturer)
                # print(" product      :", p.product)
                # print(" interface    :", p.interface)
                # print("")
                if p.description=="USB-RS485 Cable - USB-RS485 Cable":
                    comport = p.device
        self.comport = comport
        print(f"[SensorFunctions] serial comport : {comport}")
    
    def initialize_sensor(self):
        """シリアルポートを開く"""
        self.sensor = serial.Serial(
            self.comport,
            baudrate=2_000_000,
            parity=serial.PARITY_NONE,
            timeout=1,
            bytesize=8,
            stopbits=1,
        )
        self.reset_buffer()
        
        """データ長を確認し保存しておく"""
        cmd = [0x02, 0x00, 0x40, 0x0B, 0x03, 0x4B]
        self.sensor.write(bytearray(cmd))
        recv_data = self.sensor.read(1000)
        self.ad_command_len = len(recv_data)

        address = list(recv_data[4:8])
        command = [0x02, 0x03, 0x00, 0x02] + address + [0x02, 0x11, 0x03]
        checksum = self.calc_checksum(command[1:-1])
        command.append(checksum)
        self.sensor.write(bytearray(command))
        recv_data = self.sensor.read(1000)
        self. prof_command_len = len(recv_data)

        dsize1, dsize2 = map(hex, recv_data[8:10])
        self.data_size = int("0x" + dsize1[2:].zfill(2) + dsize2[2:].zfill(2), 16) // 32

        self.reset_buffer()


    def calc_checksum(self, arr: List[int]) -> int:
        """checksumを計算"""
        checksum: int = 0
        for v in arr:
            checksum ^= v

        return checksum

    def get_address(self) -> List[int]:
        """プロファイルのアドレスを取得"""
        cmd = [0x02, 0x00, 0x40, 0x0B, 0x03, 0x4B]
        self.sensor.write(bytearray(cmd))
        recv_data = self.sensor.read(self.ad_command_len)
        return list(recv_data[4:8])

    def reset_buffer(self) -> None:
        """バッファクリア"""
        try:
            if self.sensor.out_waiting > 0:
                self.sensor.reset_output_buffer()
            if self.sensor.in_waiting > 0:
                self.sensor.reset_input_buffer()
        except:
            pass


    def get_profile_fast_int(self, interval=2) -> None:
        """アドレスの取得とデータサイズを取得.間引きあり"""
        
        #データアドレスの取得
        profile_address = self.get_address()

        #データサイズの取得
        data_size = self.data_size

        # プロファイルデータを取得
        data = []
        data_num = floor(data_size/interval)  ##間引きして受け取るデータの点数
        cnt = ceil(data_num / 126)
        #print("data_size: ", data_size)
        #print("data_num: ", data_num)
        #print("cnt      : ", cnt)
        
        for i in range(cnt):
            self.reset_buffer()

            address_int = int(
                "0x" + "".join([hex(x)[2:].zfill(2) for x in profile_address]), 16
            )
            address_int += 4 #常にプロファイルヘッダの4バイトを足す
            if i != 0:
                address_int += 126
            address_hex = hex(address_int)[2:].zfill(8)
            for j in range(4):
                profile_address[j] = int("0x" + address_hex[2 * j : 2 * (j + 1)], 16)
            # profile_address[3] += 4
            cmd_get_profile = (
                [0x02, 0x03, 0x00, 0x02]
                + profile_address
                + [min(data_num - 126 * i, 0x7E), interval+32, 0x03]
            )
            checksum = self.calc_checksum(cmd_get_profile[1:-1])
            cmd_get_profile.append(checksum)
            self.sensor.write(bytearray(cmd_get_profile))
            recv_data = self.sensor.read(min(data_num - 126 * i, 0x7E)*4+10)

            for k in range(8, len(recv_data) - 2, 4):
            #for k in range(8, len(recv_data) - 3, 4):
                
                x = int(
                    "0x"
                    + hex(recv_data[k])[2:].zfill(2)
                    + hex(recv_data[k + 1])[2:].zfill(2),
                    16,
                )
                y = int(
                    "0x"
                    + hex(recv_data[k + 2])[2:].zfill(2)
                    + hex(recv_data[k + 3])[2:].zfill(2),
                    16,
                )
                data.append([x, y])
        #print(len(data))
        return data


    ### processing data
    def process_data_simple(self, data):
        X_raw = []
        Y_raw = []
        for d in data:
            if d[0] == 0x7FFF or d[1] == 0x7FFF: # X値またはY値が0x7FFF（=測定不能）の場合、スキップ
                continue
            x16 = d[0]
            y16 = d[1]

            if x16 > 0x7FFF: #32767
                x = -(x16 ^ 0xFFFF)
            else:
                x = x16
            if y16 > 0x7FFF: #32767
                y = -(y16 ^ 0xFFFF)
            else:
                y = y16

            if abs(x*10**-3) > 17/2:
                continue

            X_raw.append(x*10**-3)
            Y_raw.append(-y*10**-3)
        
        return X_raw, Y_raw
    

    def get_sensor_val(self) -> List[float]:
        """センサの値を間引きしたものを返す"""
        # 8点間引きでデータを取得
        data = self.get_profile_fast_int(interval=8)
        #print(data)
        X_raw, Y_raw = self.process_data_simple(data)
        return X_raw, Y_raw
    
    
    def get_interval_time(self, num=10):
        """センサーの読み取り間隔を測定"""
        start = time.time()
        for k in range(num):
            self.get_sensor_val()
        interval_time = time.time() - start
        return interval_time/num


    def close(self):
        self.sensor.close()

