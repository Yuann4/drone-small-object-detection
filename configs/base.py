"""Settings shared by all experiments. Each config imports these and overrides what it changes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMAGES, GT = DATA / "train/images", DATA / "train/gt"
LABELS = DATA / "train/labels"
TEST_IMAGES = DATA / "test/images"
RUNS = ROOT / "runs"

CLASSES = ["car", "hov", "person", "motorcycle"]
VAL_LOCATION = "img0002"   # validate on every frame from the location this image shows
SEED = 0
SLICE_SIZE = None   # set to train and predict on slices
SLICE_OVERLAP = 0.2

# Repeat factor sampling
REPEAT_POWER = 0.5
MAX_REPEAT = 5
CLASS_MULTIPLIERS = [1.0, 2.0, 2.0, 1.6]

PRETRAINED = None   # e.g. "yolov8n.pt" to start from COCO weights
DEVICE = 0
IMGSZ = 1280
BATCH = 1
EPOCHS = 250
PATIENCE = 0
WORKERS = 2
CONF = 0.001
NMS_IOU = 0.7

AUGMENT = dict(
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.3,
    mosaic=1.0, close_mosaic=20, mixup=0.1, copy_paste=0.3,
)
