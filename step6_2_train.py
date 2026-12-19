#这是一个整合
# 1.数据处理（抽帧、裁剪、划分、清洗）
# 2.算法训练，调用Model
# 3.在训练集/验证集/测试集上评估准确率和F1宏平均分数

import time

import torch
import torch.nn as nn

import config
import step1_frames
import step2_3_crop_videos
import step3_split_data
import step4_clean_data
import step5_dataset
import step7_evaluate
from step6_1_model import build_model

def train_one_epoch(model, loader, loss_fn, optimizer, device):  #注意：一个epoch是指完整遍历一次训练集，不是一次权重参数更新，一个mini-batch小批量是权重参数更新的最小单位
    model.train()
    total_loss = 0.0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss = total_loss + loss.item() * len(y)

    return total_loss / len(loader.dataset)  #返回损失，对应82行


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("设备:",device)

    #每次训练都用新文件名保存，不覆盖以前的模型
    save_path = config.next_model_path()
    print("本次训练的模型将保存到:", save_path)

    #1.抽帧+2.裁剪
    step1_frames.run()
    stats = step2_3_crop_videos.run()

    #3.划分+4.清洗训练集
    splits = step3_split_data.run()
    splits["train"] = step4_clean_data.run(splits["train"], stats)

    #5.三个数据读取器
    train_loader = step5_dataset.make_loader(splits["train"], True)
    val_loader = step5_dataset.make_loader(splits["val"], False)
    test_loader = step5_dataset.make_loader(splits["test"], False)

    #6.模型和优化器（Adam）
    model = build_model().to(device)
    total = 0
    trainable = 0
    for p in model.parameters():
        total = total + p.numel()
        if p.requires_grad:
            trainable = trainable + p.numel()
    print("模型：总参数 %.2f M，可训练 %.2f M" % (total / 1e6, trainable / 1e6))

    loss_fn = nn.CrossEntropyLoss()  #交叉熵损失函数
    params = []
    for p in model.parameters():    #for是只选择可训练参数进行优化
        if p.requires_grad:
            params.append(p)
    optimizer = torch.optim.Adam(params, lr=config.LR)   #Adam优化器

    best_acc = -1.0
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, config.EPOCHS + 1):       #早停条件是达到设置的最大迭代次数或者达到早停条件
        start = time.time()
        loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)  #计算一个epoch的loss，对应用35行返回的损失

        train_acc, train_f1 = step7_evaluate.run(model, train_loader, device)
        val_acc, val_f1 = step7_evaluate.run(model, val_loader, device)

        print("第 %2d 轮  损失 %.4f  训练 %.4f (F1 %.4f)  验证 %.4f (F1 %.4f)  %.0f 秒"% (epoch, loss, train_acc, train_f1, val_acc, val_f1,time.time() - start))

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), save_path)
            print("验证准确率创新高，保存模型")
        else:
            no_improve = no_improve + 1
            if no_improve >= config.PATIENCE:
                print("连续", config.PATIENCE, "轮没提升，提前停止")
                break

    #7.用最好的一轮验证集的参数模型，最终评估测试集
    model.load_state_dict(torch.load(save_path, map_location=device))

    train_acc, train_f1 = step7_evaluate.run(model, train_loader, device)
    val_acc, val_f1 = step7_evaluate.run(model, val_loader, device)
    test_acc, test_f1 = step7_evaluate.run(model, test_loader, device)

    print("=" * 60)
    print("训练集准确率 %.4f  宏F1 %.4f" % (train_acc, train_f1))
    print("验证集准确率 %.4f  宏F1 %.4f" % (val_acc, val_f1))
    print("测试集准确率 %.4f  宏F1 %.4f" % (test_acc, test_f1))
    print("模型保存到:", save_path)
    print("最好的一轮是第", best_epoch, "轮")


if __name__ == "__main__":
    main()
