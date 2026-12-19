#第 1 步：抽帧16，视频变成帧

import os

import cv2
import numpy as np

import config
from img_io import write_img

#对一段视频样本抽帧
def draw_one(video_path, save_dir):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if len(frames) == 0:
        return 0

    idxs = np.linspace(0, len(frames) - 1, config.NUM_FRAMES).astype(int)
    os.makedirs(save_dir, exist_ok=True)
    for i in range(config.NUM_FRAMES):
        write_img(os.path.join(save_dir, "%03d.jpg" % i), frames[idxs[i]])
    return config.NUM_FRAMES

#对所有视频样本抽帧
def run():
    for cls in config.CLASSES:
        src_dir = os.path.join(config.VIDEO_ROOT, cls)
        videos = []
        for name in sorted(os.listdir(src_dir)):
            if name.lower().endswith(".avi") or name.lower().endswith(".mp4"):
                videos.append(name)
        print("抽帧", cls, "共", len(videos), "段")

        for video in videos:
            name = os.path.splitext(video)[0]
            save_dir = os.path.join(config.FRAME_DIR, cls, name)

            # 已经抽好的就跳过
            if os.path.isdir(save_dir) and len(os.listdir(save_dir)) == config.NUM_FRAMES:
                continue

            n = draw_one(os.path.join(src_dir, video), save_dir)
            if n == 0:
                print("  读不出，跳过:", video)
