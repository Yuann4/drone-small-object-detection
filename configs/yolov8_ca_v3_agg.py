from configs.base import *

NAME = "yolov8_ca_v3_aggressive"
MODEL = ROOT / "models/yolov8_p2_ca.yaml"
MAX_REPEAT = 8
CLASS_MULTIPLIERS = [1.0, 2.5, 2.5, 2.0]
PATIENCE = 20
CONF = 0.005
AUGMENT = {**AUGMENT, "mixup": 0.15, "copy_paste": 0.4}
