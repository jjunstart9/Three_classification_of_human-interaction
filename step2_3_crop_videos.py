#调用step2_1_detect，step2_2_crop，将画人物框和裁剪整合到一起，对整个视频样本集进行这样的操作

import json
import os

import config
import step2_1_detect
from img_io import list_jpg, read_img, write_img
from step2_2_crop import crop_two_person

#读数据
def load_stats():
    if os.path.exists(config.STATS_FILE):
        file = open(config.STATS_FILE, "r", encoding="utf-8")
        stats = json.load(file)
        file.close()
        return stats
    return {}

#保存数据
def save_stats(stats):
    file = open(config.STATS_FILE, "w", encoding="utf-8")
    json.dump(stats, file, ensure_ascii=False)
    file.close()

#对单个样本裁剪，最后把16帧全部放到一个文件夹中
def crop_one(cls, name, yolo, stats):
    src_dir = os.path.join(config.FRAME_DIR, cls, name)
    out_dir = os.path.join(config.CROP_DIR, cls, name)

    files = list_jpg(src_dir)
    imgs = []
    for file in files:
        imgs.append(read_img(os.path.join(src_dir, file)))

    results = yolo(imgs, verbose=False, conf=config.CONF, classes=[0])

    n_person = 0
    os.makedirs(out_dir, exist_ok=True)
    for i in range(len(imgs)):
        boxes = step2_1_detect.person_boxes(results[i])
        if len(boxes) >= 1:
            n_person = n_person + 1
        crop = crop_two_person(imgs[i], boxes)
        write_img(os.path.join(out_dir, "%03d.jpg" % i), crop)

    stats[cls + "/" + name] = {"person_rate": n_person / len(imgs)}

#整个数据集层面，批量crop操作
def run():
    stats = load_stats()
    yolo = step2_1_detect.get_yolo()

    for cls in config.CLASSES:
        cls_dir = os.path.join(config.FRAME_DIR, cls)
        names = sorted(os.listdir(cls_dir))
        print("裁剪", cls, "共", len(names), "段")

        for name in names:
            out_dir = os.path.join(config.CROP_DIR, cls, name)
            key = cls + "/" + name

            #裁过了就跳过
            if (os.path.isdir(out_dir)
                    and len(os.listdir(out_dir)) == config.NUM_FRAMES
                    and key in stats):
                continue

            crop_one(cls, name, yolo, stats)

    save_stats(stats)
    print("裁剪完成，共", len(stats), "段")
    return stats
