"""COCO scores on the validation images, for whole images and for enlarged slices."""
import json

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import batched_nms
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.nn import tasks

from src.attention import CBAM, CoordAttention
from src.prepare import list_dir

tasks.CBAM, tasks.CoordAttention = CBAM, CoordAttention

SLICE, OVERLAP = 640, 128          # pixels in the original image
SLICE_INPUTS = {"slices_640": 640, "slices_1280": 1280}   # size each slice is resized to
MERGE_IOU = 0.5


def ground_truth(paths, cfg):
    images, annotations = [], []
    for path in paths:
        with Image.open(path) as im:
            W, H = im.size
        images.append({"id": len(images), "width": W, "height": H, "file_name": path.name})
        for line in (cfg.LABELS / f"{path.stem}.txt").read_text().splitlines():
            c, x, y, w, h = map(float, line.split())
            w, h = w * W, h * H
            annotations.append({"id": len(annotations) + 1, "image_id": images[-1]["id"], "category_id": int(c),
                                "bbox": [x * W - w / 2, y * H - h / 2, w, h], "area": w * h, "iscrowd": 0})
    categories = [{"id": i, "name": name} for i, name in enumerate(cfg.CLASSES)]
    return {"info": {}, "images": images, "annotations": annotations, "categories": categories}


def detect(model, images, size, cfg):
    results = model(images, imgsz=size, device=cfg.DEVICE, conf=0.001, iou=cfg.NMS_IOU, max_det=300, verbose=False)
    return [r.boxes.data.cpu() for r in results]   # x1 y1 x2 y2 score class


def starts(length):
    last = max(length - SLICE, 0)
    return sorted({*range(0, last, SLICE - OVERLAP), last})


def detect_slices(model, image, whole, size, cfg):
    """Detect in overlapping slices and merge with the boxes found in the whole image."""
    H, W = image.shape[:2]
    corners = [(x, y) for y in starts(H) for x in starts(W)]
    tiles = [np.ascontiguousarray(image[y:y + SLICE, x:x + SLICE]) for x, y in corners]
    found = [whole]
    for i in range(0, len(tiles), 4):
        for (x, y), boxes in zip(corners[i:i + 4], detect(model, tiles[i:i + 4], size, cfg)):
            # a box that touches an inner slice edge is cut off; the next slice has all of it
            cut = ((boxes[:, 0] < 2) & (x > 0)) | ((boxes[:, 1] < 2) & (y > 0))
            cut |= ((boxes[:, 2] > SLICE - 2) & (x + SLICE < W)) | ((boxes[:, 3] > SLICE - 2) & (y + SLICE < H))
            found.append(boxes[~cut] + torch.tensor([x, y, x, y, 0, 0]))
    boxes = torch.cat(found)
    return boxes[batched_nms(boxes[:, :4], boxes[:, 4], boxes[:, 5], MERGE_IOU)]


def to_coco(boxes, image_id):
    return [{"image_id": image_id, "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s}
            for x1, y1, x2, y2, s, c in boxes.tolist()]


def score(truth, predictions, cfg):
    gt = COCO()
    gt.dataset = truth
    gt.createIndex()
    ev = COCOeval(gt, gt.loadRes(predictions), "bbox")
    ev.params.maxDets = [1, 10, 300]
    ev.evaluate()
    ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, -1]   # IoU, recall, class
    mean = lambda v: float(v[v > -1].mean())
    return {"mAP50": mean(p[0]), "mAP50-95": mean(p), **{n: mean(p[:, :, k]) for k, n in enumerate(cfg.CLASSES)}}


def main(cfg):
    run = cfg.RUNS / cfg.NAME
    paths = [cfg.IMAGES / line.replace("\\", "/").rsplit("/", 1)[-1]
             for line in (list_dir(cfg) / "val.txt").read_text().split()]
    model = YOLO(str(run / "weights/best.pt"))
    truth = ground_truth(paths, cfg)
    predictions = {name: [] for name in ("whole", *SLICE_INPUTS)}
    for image_id, path in enumerate(tqdm(paths, desc="Evaluate")):
        image = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]   # Ultralytics expects BGR
        whole = detect(model, [np.ascontiguousarray(image)], cfg.IMGSZ, cfg)[0]
        predictions["whole"] += to_coco(whole, image_id)
        for name, size in SLICE_INPUTS.items():
            predictions[name] += to_coco(detect_slices(model, image, whole, size, cfg), image_id)
    for name, found in predictions.items():
        (run / f"predictions_{name}.json").write_text(json.dumps(found))
        print(f"{name:<12}", {k: round(v, 3) for k, v in score(truth, found, cfg).items()})
