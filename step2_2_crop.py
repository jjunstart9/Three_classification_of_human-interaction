#在裁剪基础上，要做尺寸缩放，所有的帧都要有一个统一的分辨率输入尺寸，这样保证输入到后续的模型中不会出现不匹配的情况


import cv2

import config

#计算框面积，因为要选择框面积最大的作为研究对象，
def box_area(box):
    return (box[2] - box[0]) * (box[3] - box[1])

#找出主要人物的位置，用224分辨率裁剪
def crop_two_person(img, boxes):
    h, w = img.shape[:2]

    if len(boxes) >= 2:
        #检出两个人：取面积最大的两个框，合起来再往外扩
        boxes = sorted(boxes, key=box_area, reverse=True)
        a = boxes[0]
        b = boxes[1]
        x1 = min(a[0], b[0]) - config.PAD
        y1 = min(a[1], b[1]) - config.PAD
        x2 = max(a[2], b[2]) + config.PAD
        y2 = max(a[3], b[3]) + config.PAD
    elif len(boxes) == 1:
        #只检出一个：把框放大，拥吻时两个人常常贴成一个
        x1, y1, x2, y2 = boxes[0]
        x1 = x1 - config.PAD * 3
        y1 = y1 - config.PAD * 3
        x2 = x2 + config.PAD * 3
        y2 = y2 + config.PAD * 3
    else:
        #一个都没检出：整张图缩放，保证输入尺度统一
        return cv2.resize(img, (config.IMG_SIZE, config.IMG_SIZE))

    #补成正方形，免得宽扁的框缩放后变形
    side = max(x2 - x1, y2 - y1)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(w, x1 + side)
    y2 = min(h, y1 + side)

    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        crop = img
    return cv2.resize(crop, (config.IMG_SIZE, config.IMG_SIZE))
