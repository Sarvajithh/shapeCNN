import random
import torch

TRAIN_DIR = './train'
TEST_DIR = './test'
OUTPUT_CSV = './submission.csv'
FINETUNE_SPLIT = 0.15

SAT_THRESH = 30
DIFF_THRESH = 8
BLUR_KSIZE = 31
MIN_AREA = 60
MAX_BBOX = 250
NMS_IOU_THR = 0.30

CV_CONF_LOW = 0.55
CV_CONF_HIGH = 0.68
MIN_LABEL_CONF = 0.55

CROP_SIZE = 56
BATCH_SIZE = 128
NUM_EPOCHS = 35
LR = 1e-3
NUM_WORKERS = 2
MIXUP_ALPHA = 0.2
TTA_N = 6

FT_EPOCHS = 10
FT_LR = 1e-4
CKPT = 'shape_cnn_best.pth'
CKPT_FT = 'shape_cnn_finetuned.pth'
PATIENCE = 8

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

SHAPE_CLASSES = ['cube', 'cylinder', 'sphere']
IDX2SHAPE = {i: s for i, s in enumerate(SHAPE_CLASSES)}
SHAPE2IDX = {s: i for i, s in enumerate(SHAPE_CLASSES)}
