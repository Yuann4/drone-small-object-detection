"""Write one row per test image: `score x y w h class` for every box."""
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.nn import tasks

from src.attention import CBAM, CoordAttention

tasks.CBAM, tasks.CoordAttention = CBAM, CoordAttention


def full_image_predictor(weights, cfg):
    model = YOLO(weights)

    def predict(path):
        boxes = model(path, imgsz=cfg.IMGSZ, device=cfg.DEVICE, conf=cfg.CONF, iou=cfg.NMS_IOU, verbose=False)[0].boxes
        for (x, y, w, h), score, c in zip(boxes.xywh.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
            yield score, x - w / 2, y - h / 2, w, h, int(c)

    return predict


def sliced_predictor(weights, cfg):
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    model = AutoDetectionModel.from_pretrained("yolov8", weights, confidence_threshold=cfg.CONF, device=str(cfg.DEVICE))

    def predict(path):
        result = get_sliced_prediction(
            path, model, slice_height=cfg.SLICE_SIZE, slice_width=cfg.SLICE_SIZE,
            overlap_height_ratio=cfg.SLICE_OVERLAP, overlap_width_ratio=cfg.SLICE_OVERLAP,
            postprocess_type="NMS", postprocess_match_metric="IOU", postprocess_match_threshold=cfg.NMS_IOU, verbose=0,
        )
        for p in result.object_prediction_list:
            x1, y1, x2, y2 = p.bbox.to_xyxy()
            yield p.score.value, x1, y1, x2 - x1, y2 - y1, p.category.id

    return predict


def main(cfg):
    weights = str(cfg.RUNS / cfg.NAME / "weights/best.pt")
    predict = (sliced_predictor if cfg.SLICE_SIZE else full_image_predictor)(weights, cfg)
    rows = []
    for path in tqdm(sorted(cfg.TEST_IMAGES.glob("*.png")), desc="Predict"):
        boxes = " ".join(f"{s:.4f} {x:.2f} {y:.2f} {w:.2f} {h:.2f} {c}" for s, x, y, w, h, c in predict(str(path)))
        rows.append({"Image_ID": int(path.stem.removeprefix("img")), "PredictionString": boxes})
    out = cfg.ROOT / f"predictions_{cfg.NAME}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")
