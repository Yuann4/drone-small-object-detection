"""Fuse the predictions of several models with weighted boxes fusion."""
import pandas as pd
from ensemble_boxes import weighted_boxes_fusion
from PIL import Image

from configs.base import ROOT, TEST_IMAGES

INPUTS = {   # prediction file: weight
    "predictions_yolov8_ca_v3_aggressive.csv": 1,
    "predictions_yolov8_sliced_640.csv": 1,
    "predictions_yolov8_cbam_v1.csv": 1.2,
}
IOU_THRESHOLD = 0.7
SCORE_THRESHOLD = 0.001


def parse(text, W, H):
    """'score x y w h class ...' -> boxes scaled to [0, 1], scores, labels"""
    values = [] if pd.isna(text) else text.split()
    boxes, scores, labels = [], [], []
    for i in range(0, len(values), 6):
        score, x, y, w, h = map(float, values[i:i + 5])
        corners = (x / W, y / H, (x + w) / W, (y + h) / H)
        boxes.append([min(max(v, 0.0), 1.0) for v in corners])
        scores.append(score)
        labels.append(int(values[i + 5]))
    return boxes, scores, labels


def main():
    tables = [pd.read_csv(ROOT / name).set_index("Image_ID")["PredictionString"] for name in INPUTS]
    rows = []
    for image_id in sorted(tables[0].index):
        with Image.open(TEST_IMAGES / f"img{image_id:04d}.png") as im:
            W, H = im.size
        boxes, scores, labels = zip(*(parse(t.get(image_id), W, H) for t in tables))
        fused = weighted_boxes_fusion(
            boxes, scores, labels, weights=list(INPUTS.values()), iou_thr=IOU_THRESHOLD, skip_box_thr=SCORE_THRESHOLD
        )
        text = " ".join(
            f"{s:.4f} {x1 * W:.2f} {y1 * H:.2f} {(x2 - x1) * W:.2f} {(y2 - y1) * H:.2f} {int(c)}"
            for (x1, y1, x2, y2), s, c in zip(*fused)
        )
        rows.append({"Image_ID": image_id, "PredictionString": text})
    pd.DataFrame(rows).to_csv(ROOT / "predictions_fused.csv", index=False)


if __name__ == "__main__":
    main()
