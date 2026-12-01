import csv


class CsvConfig:
    def __init__(self, csvpath = r"./csv_config/calibration_params.csv"):
        """
        CSVファイルを読み込み記載されたパラメータを読み書きする
        一列目は辞書のキー、二列目は辞書の値，3列目以降はコメント他
        """
        self.csvpath = csvpath

    def readcsv(self, ):
        """
        CSVファイルを読み込む
        """
        with open(self.csvpath, 'r', encoding="shift-jis") as f:
            reader = csv.reader(f)
            data = [row[:2] for row in reader]
        
        for k in range(len(data)):
            if data[k][1][0]==" ":
                data[k][1] = data[k][1][1:]
            if data[k][1][-1]==" ":
                data[k][1] = data[k][1][:-1]
            try:
                data[k][1] = float(data[k][1])
            except ValueError:
                pass
        
        params = {row[0]: row[1] for row in data}
        return params
    
    def overwritecsv(self, key, value):
        """
        CSVファイルの値を書き込む
        """
        with open(self.csvpath, 'r', encoding="shift-jis") as f:
            reader = csv.reader(f)
            data = [row for row in reader]
            data_keys = [row[0] for row in data]
        data[data_keys.index(key)][1] = str(value)

        with open(self.csvpath, 'w', encoding="shift-jis", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(data)
    
    def get_param(self, key):
        """CSVパラメータを取得する"""
        params = self.readcsv()
        return params[key]
        


