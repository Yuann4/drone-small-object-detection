from configs.base import *

NAME = "yolov8_sliced_640"
MODEL = ROOT / "models/yolov8_p2_cbam.yaml"
SLICE_SIZE = 640
MAX_REPEAT = 4
CLASS_MULTIPLIERS = [1.0, 2.25, 2.4, 1.9]
IMGSZ = 640
BATCH = 8
AUGMENT = {**AUGMENT, "scale": 0.1}
