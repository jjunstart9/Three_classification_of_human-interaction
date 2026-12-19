#超参数
import os

#文件夹的绝对路径
BASE = os.path.dirname(os.path.abspath(__file__))

#路径
VIDEO_ROOT = os.path.join(BASE, "dataset")     #管三个数据集的路径
WORK = os.path.join(BASE, "work")     #子路径

FRAME_DIR = os.path.join(WORK, "frames_raw")    #抽出来的帧
CROP_DIR = os.path.join(WORK, "frames_crop")      #裁好的人物框
STATS_FILE = os.path.join(WORK, "crop_stats.json")  #每段视频人的检出率
MODEL_PATH = os.path.join(WORK, "best_model_原始.pth")   #原始模型，单段测试使用
YOLO_WEIGHTS = os.path.join(BASE, "yolov8n.pt")
TEST_VIDEO_DIR = os.path.join(BASE, "test_videos")  #单段测试用的视频
DEFAULT_VIDEO = os.path.join(TEST_VIDEO_DIR, "demo.mp4")

#数据
CLASSES = ["handshake", "hug", "kiss"]
NUM_FRAMES = 16    #16帧是抽帧数
IMG_SIZE = 224   #裁剪后的边长
FEAT_DIM = 384       #DINOv3每帧输出的维度信息（每个帧的嵌入特征向量维度数）
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
SEED = 42

#YOLOv8裁剪
CONF = 0.25       # 置信度低于这个的人框不要
PAD = 20            # 人框往外扩的像素
MIN_SIDE = 16   # 设置了最小允许的框尺寸，太小的人框不要

#清洗
MIN_PERSON_RATE = 0.20   # 训练集里检出人的帧不到一半就清洗这个训练样本

#模型
GATE_HIDDEN = 128 # 门控打分的中间层（隐藏层MLP的神经元个数）
DROPOUT = 0.5

#训练
BATCH_SIZE = 8
LR = 0.0001
EPOCHS = 30
PATIENCE = 5   # 验证准确率连续 5 轮不升就停，这个是为了防止过拟合

#规范化输入标准
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

#12.15新增：模型不覆盖。
def next_model_path():
    i = 1
    while os.path.exists(os.path.join(WORK, "best_model_%d.pth" % i)):
        i = i + 1
    return os.path.join(WORK, "best_model_%d.pth" % i)
