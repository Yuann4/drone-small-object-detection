import argparse
import importlib

STEPS = ["prepare", "train", "evaluate", "predict"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Long-tailed object detection in drone images")
    parser.add_argument("steps", nargs="+", choices=STEPS)
    parser.add_argument("-c", "--config", required=True, help="module name in configs/, e.g. yolov8_cbam_v1")
    args = parser.parse_args()
    cfg = importlib.import_module(f"configs.{args.config}")
    for step in args.steps:
        importlib.import_module(f"src.{step}").main(cfg)
