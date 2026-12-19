#算准确率和宏平均F1

import torch

import config

def confusion_matrix(y_true, y_pred, n_classes):
    cm = []
    for i in range(n_classes):
        cm.append([0] * n_classes)

    for i in range(len(y_true)):
        cm[y_true[i]][y_pred[i]] = cm[y_true[i]][y_pred[i]] + 1
    return cm


def accuracy(cm):
    total = 0
    right = 0
    for i in range(len(cm)):
        for j in range(len(cm)):
            total = total + cm[i][j]
        right = right + cm[i][i]
    return right / total


def macro_f1(cm):
    n_classes = len(cm)
    f1_sum = 0.0

    for i in range(n_classes):
        tp = cm[i][i]
        fp = 0
        fn = 0
        for j in range(n_classes):
            if j != i:
                fp = fp + cm[j][i]     # 别的类被误判成 i
                fn = fn + cm[i][j]     # i 被误判成别的类

        precision = 0.0
        recall = 0.0
        if tp + fp > 0:
            precision = tp / (tp + fp)
        if tp + fn > 0:
            recall = tp / (tp + fn)

        f1 = 0.0
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)

        f1_sum = f1_sum + f1

    return f1_sum / n_classes


def run(model, loader, device):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(device))
            pred = out.argmax(dim=1).cpu()
            y_pred.extend(pred.tolist())
            y_true.extend(y.tolist())

    cm = confusion_matrix(y_true, y_pred, len(config.CLASSES))
    return accuracy(cm), macro_f1(cm)
