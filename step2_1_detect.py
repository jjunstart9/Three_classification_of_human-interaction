#yolo裁剪和画框

from ultralytics import YOLO

import config


model = None

# 加载yolov8的权重      也就是yolov8n.pt,只需要加载一次，后续就直接用
def get_yolo():
    global model
    if model is None:
        model = YOLO(config.YOLO_WEIGHTS)
    return model

# 从检测结果里取出人的框。用坐标画框
def person_boxes(result):

    boxes = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        if x2 - x1 < config.MIN_SIDE or y2 - y1 < config.MIN_SIDE:
            continue
        boxes.append((x1, y1, x2, y2))
    return boxes
