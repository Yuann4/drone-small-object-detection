"""Convert the labels to YOLO format, slice if needed, then split and resample."""
import random
import shutil
from collections import Counter

import numpy as np
from PIL import Image
from tqdm import tqdm

from src import locations


def list_dir(cfg):
    return cfg.DATA / ("lists_sliced" if cfg.SLICE_SIZE else "lists")


def convert_labels(cfg):
    """`class,x_min,y_min,w,h` in pixels -> YOLO's normalised `class x_center y_center w h`."""
    cfg.LABELS.mkdir(parents=True, exist_ok=True)
    for gt in tqdm(sorted(cfg.GT.glob("*.txt")), desc="Labels"):
        image = cfg.IMAGES / f"{gt.stem}.png"
        if not image.exists():
            print(f"No image for {gt.name}, skipped")
            continue
        with Image.open(image) as im:
            W, H = im.size
        lines = []
        for line in gt.read_text().splitlines():
            parts = line.strip().split(",")
            if len(parts) != 5:
                continue
            x, y, w, h = map(float, parts[1:])
            lines.append(f"{int(parts[0])} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n")
        (cfg.LABELS / gt.name).write_text("".join(lines))


def yolo_to_coco(cfg):
    images, annotations = [], []
    for label in sorted(cfg.LABELS.glob("*.txt")):
        path = cfg.IMAGES / f"{label.stem}.png"
        if not path.exists():
            continue
        with Image.open(path) as im:
            W, H = im.size
        images.append({"id": len(images), "file_name": path.name, "width": W, "height": H})
        for line in label.read_text().splitlines():
            c, x, y, w, h = map(float, line.split())
            w, h = w * W, h * H
            annotations.append({
                "id": len(annotations), "image_id": images[-1]["id"], "category_id": int(c),
                "bbox": [x * W - w / 2, y * H - h / 2, w, h], "area": w * h, "iscrowd": 0, "segmentation": [],
            })
    categories = [{"id": i, "name": name, "supercategory": "object"} for i, name in enumerate(cfg.CLASSES)]
    return {"images": images, "annotations": annotations, "categories": categories}


def slice_images(cfg):
    """Cut images and boxes into overlapping tiles with SAHI. Returns the new image and label folders."""
    from sahi.slicing import slice_coco
    from sahi.utils.coco import Coco
    from sahi.utils.file import save_json

    out = cfg.DATA / f"sliced_{cfg.SLICE_SIZE}"
    shutil.rmtree(out, ignore_errors=True)
    images, labels = out / "images", out / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    save_json(yolo_to_coco(cfg), str(out / "full.json"))
    slice_coco(
        coco_annotation_file_path=str(out / "full.json"), image_dir=str(cfg.IMAGES),
        output_coco_annotation_file_name=str(out / "sliced.json"), output_dir=str(images),
        slice_height=cfg.SLICE_SIZE, slice_width=cfg.SLICE_SIZE,
        overlap_height_ratio=cfg.SLICE_OVERLAP, overlap_width_ratio=cfg.SLICE_OVERLAP,
        out_ext=".jpg", verbose=False,
    )
    # SAHI may add "_coco" to the output name, depending on the version
    for image in Coco.from_coco_dict_or_path(str(next(out.glob("sliced*.json")))).images:
        lines = []
        for ann in image.annotations:
            x, y, w, h = ann.bbox
            lines.append(f"{ann.category_id} {(x + w / 2) / image.width} {(y + h / 2) / image.height} "
                         f"{w / image.width} {h / image.height}\n")
        (labels / f"{image.file_name.rsplit('.', 1)[0]}.txt").write_text("".join(lines))
    return images, labels


def repeat_factors(counts, cfg):
    """Classes below the median count get a factor above 1, scaled by a per-class multiplier."""
    median = np.median([n for n in counts if n > 0])
    return [max(1.0, (median / max(n, 1)) ** cfg.REPEAT_POWER) * m for n, m in zip(counts, cfg.CLASS_MULTIPLIERS)]


def split_and_resample(images, labels, suffix, cfg):
    pairs = [(images / f"{p.stem}{suffix}", p) for p in sorted(labels.glob("*.txt"))]
    pairs = [(image, label) for image, label in pairs if image.exists()]
    groups = locations.load(cfg)
    print("images per location:", [len(g) for g in groups])
    held_out = set(next(g for g in groups if cfg.VAL_LOCATION in g))
    # slices are named after their source image: img0001_0_0_0_640_640
    source = lambda pair: pair[1].stem.split("_")[0]
    train = [p for p in pairs if source(p) not in held_out]
    val = [p for p in pairs if source(p) in held_out]

    classes = {image: [int(line.split()[0]) for line in label.read_text().splitlines()] for image, label in train}
    counter = Counter(c for found in classes.values() for c in found)
    factors = repeat_factors([counter[i] for i in range(len(cfg.CLASSES))], cfg)
    for name, i, f in zip(cfg.CLASSES, range(len(factors)), factors):
        print(f"{name:<12}{counter[i]:>8} boxes  x{f:.2f}")

    # an image is repeated as often as its rarest class asks for, up to MAX_REPEAT
    resampled = []
    for image, found in classes.items():
        factor = max((factors[c] for c in found), default=1.0)
        resampled += [image] * min(round(factor), cfg.MAX_REPEAT)
    random.shuffle(resampled)

    out = list_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("".join(f"{p}\n" for p in resampled))
    (out / "val.txt").write_text("".join(f"{p}\n" for p, _ in val))
    print(f"train {len(train)} -> {len(resampled)} after resampling, val {len(val)}")


def main(cfg):
    random.seed(cfg.SEED)
    convert_labels(cfg)
    if cfg.SLICE_SIZE:
        split_and_resample(*slice_images(cfg), ".jpg", cfg)
    else:
        split_and_resample(cfg.IMAGES, cfg.LABELS, ".png", cfg)
