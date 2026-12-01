import cv2
from copy import deepcopy

"""
cipからこちらに以降
"""

def rotate_cv2(array, angle):
    """
    二次元配列を回転する
    array: numpy.ndarray
    angle: float [deg]
    """
    array_type =  array.dtype

    # 変換後の画像高さを定義
    height = array.shape[0]
    # 変換後の画像幅を定義
    width = array.shape[1]
    # 回転の軸を指定:今回は中心
    center = (int(width/2), int(height/2))
    # scaleを指定
    scale = 1
    trans = cv2.getRotationMatrix2D(center, angle,scale)
    array_rotate = cv2.warpAffine(array, trans, (width,height),flags=cv2.INTER_CUBIC)
    
    return array_rotate.astype(array_type)