"""Group the frames by filming location.

The images are frames of a few drone videos with shuffled names. Two frames belong together if
their SIFT features agree on a homography, directly or through other frames.
"""
import json

import cv2
import numpy as np
import torch
from tqdm import tqdm

FEATURES = 800
RATIO = 0.8
MIN_MATCHES, MIN_INLIERS = 15, 12
CHUNK = 100


def extract(paths, device):
    sift = cv2.SIFT_create(FEATURES)
    descriptors = torch.zeros(len(paths), FEATURES, 128, device=device)
    points = []
    for i, path in enumerate(tqdm(paths, desc="Features")):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (960, 960 * image.shape[0] // image.shape[1]), interpolation=cv2.INTER_AREA)
        keypoints, d = sift.detectAndCompute(image, None)
        d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7))[:FEATURES]
        descriptors[i, :len(d)] = torch.from_numpy(d).to(device)
        points.append(np.float32([k.pt for k in keypoints[:FEATURES]]))
    return descriptors, points


def same_place(points_a, points_b):
    _, inliers = cv2.findHomography(points_a, points_b, cv2.RANSAC, 6)
    return inliers is not None and inliers.sum() >= MIN_INLIERS


def group(paths, device="cuda" if torch.cuda.is_available() else "cpu"):
    """Returns lists of image names, largest location first."""
    descriptors, points = extract(paths, device)
    parent = list(range(len(paths)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i in tqdm(range(len(paths) - 1), desc="Matching"):
        for start in range(i + 1, len(paths), CHUNK):
            similarity = descriptors[i] @ descriptors[start:start + CHUNK].transpose(1, 2)
            best, index = similarity.topk(2, dim=2)
            distance = (2 - 2 * best).clamp(min=0).sqrt()
            mutual = similarity.argmax(1).gather(1, index[..., 0]) == torch.arange(FEATURES, device=device)
            good = (distance[..., 0] < RATIO * distance[..., 1]) & mutual
            for n in (good.sum(1) >= MIN_MATCHES).nonzero()[:, 0].tolist():
                j = start + n
                if root(i) == root(j):
                    continue
                a = good[n].nonzero()[:, 0]
                if same_place(points[i][a.cpu()], points[j][index[n, a, 0].cpu()]):
                    parent[root(i)] = root(j)

    groups = {}
    for i, path in enumerate(paths):
        groups.setdefault(root(i), []).append(path.stem)
    return sorted(groups.values(), key=len, reverse=True)


def load(cfg):
    """Grouping takes a few minutes, so the result is kept in data/locations.json."""
    cache = cfg.DATA / "locations.json"
    if not cache.exists():
        cache.write_text(json.dumps(group(sorted(cfg.IMAGES.glob("*.png")))))
    return json.loads(cache.read_text())
