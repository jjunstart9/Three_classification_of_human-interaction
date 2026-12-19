# -*- coding: utf-8 -*-
"""单段视频测试：python 对单测试.py test_videos\demo.mp4 [模型路径]
不给视频路径就用 config.DEFAULT_VIDEO。
不给模型路径就默认用 config.MODEL_PATH（原始模型 best_model_原始.pth）。
"""

import sys
import time

import cv2
import numpy as np
import torch

import config
import step2_1_detect
import step2_2_crop
from step6_1_model import build_model


def read_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def pick_frames(frames):
    """在整段视频里均匀挑 16 帧。"""
    idxs = np.linspace(0, len(frames) - 1, config.NUM_FRAMES).astype(int)
    imgs = []
    for k in idxs:
        imgs.append(frames[k])
    return imgs


def to_tensor(images):
    """16 张 BGR 图 -> (1, 16, 3, 224, 224) 的张量。"""
    frames = []
    for img in images:
        frames.append(img[:, :, ::-1])          # BGR 转 RGB

    x = np.stack(frames).astype(np.float32) / 255.0
    x = torch.from_numpy(x).permute(0, 3, 1, 2)

    mean = torch.tensor(config.MEAN).view(1, 3, 1, 1)
    std = torch.tensor(config.STD).view(1, 3, 1, 1)
    x = (x - mean) / std
    return x.unsqueeze(0)


def analyze(video_path, model, yolo):
    """用已加载好的模型和 YOLO 分析一段视频，返回 (三类概率, 帧数, 用时秒)。"""
    device = next(model.parameters()).device
    start = time.time()

    frames = read_video(video_path)
    imgs = pick_frames(frames)

    results = yolo(imgs, verbose=False, conf=config.CONF, classes=[0])

    crops = []
    for i in range(len(imgs)):
        boxes = step2_1_detect.person_boxes(results[i])
        crops.append(step2_2_crop.crop_two_person(imgs[i], boxes))

    x = to_tensor(crops).to(device)

    model.eval()
    with torch.no_grad():
        out = model(x)

    probs = torch.softmax(out[0], dim=0).cpu().tolist()
    return probs, len(imgs), time.time() - start


def predict_one(video_path, model_path=config.MODEL_PATH):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    yolo = step2_1_detect.get_yolo()

    probs, n_frames, _ = analyze(video_path, model, yolo)

    best = 0
    for i in range(len(probs)):
        if probs[i] > probs[best]:
            best = i

    print("视频:", video_path)
    print("模型:", model_path)
    print("抽帧:", n_frames, "张")
    print("预测结果:", config.CLASSES[best])
    for i in range(len(config.CLASSES)):
        print("  %-10s %6.2f%%" % (config.CLASSES[i], probs[i] * 100))
    return config.CLASSES[best]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        video_path = config.DEFAULT_VIDEO

    if len(sys.argv) > 2:
        model_path = sys.argv[2]
    else:
        model_path = config.MODEL_PATH

    predict_one(video_path, model_path)
