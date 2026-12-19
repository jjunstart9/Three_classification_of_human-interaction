#按视频划分训练/验证/测试 7 : 1.5 : 1.5

import os
import random

import config

#找出每一类里已经抽好 16 帧的视频
def scan():
    per_class = {}
    for cls in config.CLASSES:
        folder = os.path.join(config.FRAME_DIR, cls)
        names = []
        for name in sorted(os.listdir(folder)):
            video_dir = os.path.join(folder, name)
            if os.path.isdir(video_dir) and len(os.listdir(video_dir)) == config.NUM_FRAMES:
                names.append(name)
        per_class[cls] = names
    return per_class

#按照比例划分
def run():
    per_class = scan()
    rng = random.Random(config.SEED)      # 固定种子，每次划分结果一样
    splits = {"train": [], "val": [], "test": []}

    for cls in config.CLASSES:
        names = per_class[cls][:]
        rng.shuffle(names)
        n = len(names)
        n_train = int(n * config.TRAIN_RATIO)
        n_val = int(n * config.VAL_RATIO)

        for name in names[:n_train]:
            splits["train"].append((cls, name))
        for name in names[n_train:n_train + n_val]:
            splits["val"].append((cls, name))
        for name in names[n_train + n_val:]:
            splits["test"].append((cls, name))

        print(cls, "共", n, "段 -> 训练", n_train, "验证", n_val,
              "测试", n - n_train - n_val)

    return splits
