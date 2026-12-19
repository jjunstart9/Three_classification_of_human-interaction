#模型：
# 1.预训练骨干 CNN
# 2.门控帧加权 Gate（本质MLP）
# 3.全连接分类头 FC
#备注：这里的CNN是遗留ResNet18的类名，实际网络结构是DINOv3

import timm
import torch
import torch.nn as nn

import config


class CNN(nn.Module):   #前10个block冻结，只训练最后2个block和最后的norm。
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(     #定义了骨干网络backbone，这里是给DINO加载预训练参数和设置一些条件
            "vit_small_patch16_dinov3",
            pretrained=True,    #加载官方预训练权重
            num_classes=0,       #不要分类头，输出384维特征
            img_size=config.IMG_SIZE,
            dynamic_img_size=True,
        )

        for p in self.backbone.parameters():  #先全部冻结
            p.requires_grad = False

        for block in list(self.backbone.blocks)[-2:]:    #再解冻最后2个block
            for p in block.parameters():
                p.requires_grad = True

        for p in self.backbone.norm.parameters():   #再解冻最后的标准化norm层
            p.requires_grad = True

    def forward(self, x):
        return self.backbone(x)    #(batch,384)


class Gate(nn.Module):   #门控帧加权：给16帧各打一个0~1的分数，再按分数加权平均，本质是一个MLP，线性层，激活层，线性层
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.FEAT_DIM, config.GATE_HIDDEN),
            nn.GELU(),
            nn.Linear(config.GATE_HIDDEN, 1),
        )

    def forward(self, x):
        w = torch.sigmoid(self.net(x))                     # (batch,16,1)
        return (w * x).sum(dim=1) / (w.sum(dim=1) + 1e-6)  # (batch,384)


class FC(nn.Module):  #全连接层：384维的嵌入特征向量和三个神经元全连接
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(config.DROPOUT)  #注意：训练过程中为防止过拟合设置dropout = 0.5，随机丢弃50%神经元
        self.fc = nn.Linear(config.FEAT_DIM, len(config.CLASSES))

    def forward(self, x):
        return self.fc(self.dropout(x))










#依次调用三个算法模块，必要时改变tensor的形状（不改数据，只改形状）
class VideoModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = CNN()
        self.pool = Gate()
        self.fc = FC()

    def forward(self, x):
        batch, frames, c, h, w = x.shape
        x = x.view(batch * frames, c, h, w)  #16帧
        x = self.cnn(x)
        x = x.view(batch, frames, -1) #(batch, 16, 384)
        x = self.pool(x)      # 加权汇总(batch, 384)
        x = self.fc(x)        # (batch, 3)
        return x


def build_model():   #工程化处理：每处都用同一个函数来创建模型，保证结构一致
    return VideoModel()
