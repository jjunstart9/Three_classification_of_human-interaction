#裁剪框图，抽帧，读取数据，

import os
import cv2
import numpy as np


def read_img(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_img(path, img):
    ok, buf = cv2.imencode(".jpg", img)
    buf.tofile(path)

#保证帧是按照顺序进入文件夹的
def list_jpg(folder):
    names = []
    for name in sorted(os.listdir(folder)):
        if name.endswith(".jpg"):
            names.append(name)
    return names
