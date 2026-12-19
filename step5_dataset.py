#数据加载和数据集构建：它把图片打包成tensor，也就是特征向量嵌入
# 一个样本就是（16，3，224，224），一个batch就是（8，16，3，224，224）

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import config
from img_io import list_jpg, read_img


class VideoDataset(Dataset):
    def __init__(self, samples, training):
        self.samples = samples
        self.training = training

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        cls, name = self.samples[index]
        folder = os.path.join(config.CROP_DIR, cls, name)
        files = list_jpg(folder)

        frames = []
        for i in range(config.NUM_FRAMES):
            if i < len(files):
                file = files[i]
            else:
                file = files[-1]          # 不够 16 张就重复最后一张
            img = read_img(os.path.join(folder, file))
            frames.append(img[:, :, ::-1])    # BGR 转 RGB

        # 训练时整段一起随机左右翻转，不能一帧一帧各翻各的
        if self.training and np.random.rand() < 0.5:
            for i in range(config.NUM_FRAMES):
                frames[i] = frames[i][:, :, ::-1]

        x = np.stack(frames).astype(np.float32) / 255.0
        x = torch.from_numpy(x).permute(0, 3, 1, 2)      # (16, 3, 224, 224)

        mean = torch.tensor(config.MEAN).view(1, 3, 1, 1)
        std = torch.tensor(config.STD).view(1, 3, 1, 1)
        x = (x - mean) / std

        return x, config.CLASSES.index(cls)

#mini-batch小批量数据加载器
def make_loader(samples, training):
    dataset = VideoDataset(samples, training)
    return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=training)
