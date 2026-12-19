#数据清理

import config

#判断样本是否该清理
def judge(stat):
    if stat["person_rate"] < config.MIN_PERSON_RATE:  #主要看人物检出率
        return False
    return True


def run(train_list, stats):
    kept = []
    for cls, name in train_list:
        stat = stats.get(cls + "/" + name)
        if stat is None:
            kept.append((cls, name))
            continue
        if judge(stat):
            kept.append((cls, name))
        else:
            print("  剔除", cls, name)

    print("清洗：训练集", len(train_list), "->", len(kept), "段")
    return kept
