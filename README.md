# Small Object Detection in Drone Images

English | [繁體中文](README.zh-TW.md)

Cars and people are tiny in drone images, and a detector misses most of them at a place it was not trained on. I cut each image into slices and enlarge them before detection. At a new location, this finds 52 of every 100 objects instead of 37, but more of the detections are wrong.

![The same road without and with enlarged slices](assets/enlarged_slices.jpg)

This road is one of the clearest examples. The table shows the result over the whole test location. Image: AI CUP 2022, see [Data source](#data-source).

| At the new location | Whole image | Enlarged slices |
|---|---|---|
| Objects found (recall) | 37% | **52%** |
| Detections that are correct (precision) | **72%** | 46% |

YOLOv8 · PyTorch · 2025, retrained and analysed in 2026

## 1. Problem

The model scores 0.77 mAP50 at the places it was trained on, but only 0.18 at a new place.

A random split hides this. The 950 images are video frames with shuffled file names, so the same parking lot ends up in both training and validation. I match SIFT features between frames to find the seven filming locations, then keep one location out of training.

![Frames per filming location](assets/split.svg)

The objects at the new location are also smaller:

| Class | Boxes | Median size, training | Median size, new location |
|---|---|---|---|
| car | 23,275 | 28 px | 22 px |
| motorcycle | 5,348 | 17 px | 8 px |
| person | 3,363 | 13 px | 8 px |
| hov (trucks, buses, excavators) | 1,345 | 35 px | 26 px |

Size is the square root of the box area at 1280 px input.

## 2. Method

**Enlarged slices.** The image is cut into overlapping 640 px slices, and each slice is resized to 1280 px. Objects become three times larger than in the whole image. The boxes from the slices are then merged with those from the whole image. This happens only at prediction time, so the model is not retrained.

**Model.** YOLOv8n with CBAM attention, trained at 1280 px. Images with rare classes are repeated up to five times.

I also tested two changes to the model: starting from COCO weights, and adding a P2 head, which is an extra detection level for small objects.

## 3. Results

**Enlarging helps the small objects.** For objects of 8–16 px, recall rises from 0.06 to 0.36. Objects of 32 px or more do not gain.

![Change in recall from the P2 level and from enlarged slices](assets/ablation.svg)

Enlarging finds more objects in 117 of the 192 images that contain objects, the same number in 68, and fewer in 7.

**The P2 head and COCO weights make little difference at the new location.** P2 does help on the training images, but the gain does not carry over to a new place.

All five combinations:

| Weights | P2 | Prediction | mAP50 | mAP50-95 | Recall | Precision |
|---|---|---|---|---|---|---|
| From scratch | Yes | Whole image | 0.17 | 0.060 | 0.36 | 0.69 |
| COCO | No | Whole image | 0.18 | 0.065 | 0.37 | 0.65 |
| COCO | Yes | Whole image | 0.18 | 0.066 | 0.37 | **0.72** |
| COCO | No | Enlarged slices | 0.20 | 0.060 | 0.51 | 0.41 |
| COCO | Yes | Enlarged slices | **0.22** | 0.066 | **0.52** | 0.46 |

Scores use the COCO API on the 194 validation images. Recall and precision use a confidence of 0.25. The first table compares the COCO model with P2, without and with slices.

## 4. Why objects are still missed

![Recall at training locations and at the new location](assets/error_analysis.svg)

This figure uses the COCO model with P2 on whole images.

- **Many objects are too small.** Half of the people and motorcycles at the new location are under 8 px.
- **Size is not the only reason.** For cars of the same size (16–24 px), recall is 0.93 on the training images and 0.51 at the new location.
- **Training has too few kinds of trucks and buses.** Recall for large `hov` objects falls from 0.97 to 0.12. Many training examples show the same excavator or white truck, and 100 random crops contain no coach. The new location has many parked coaches.
- **Trucks, buses and motorcycles are mostly not seen at all.** 71% of the `hov` objects and 90% of the motorcycles have no detection near them. Only 13% of the `hov` objects are detected as a car.

## 5. Limitations

- There is only one held-out location, and the best epoch was chosen on it.
- Each model was trained once, so small differences in the table may be chance.
- Enlarging adds false detections, and mAP50-95 does not improve.
- The gap between training images and the new location also includes ordinary overfitting.

Next steps are to hold out each location in turn and to add more kinds of trucks and buses.

## Usage

Install torch for your CUDA version first.

```bash
pip install -r requirements.txt
python main.py prepare train -c yolov8_cbam_coco    # COCO weights and P2
python main.py prepare train -c yolov8_cbam_v1      # from scratch
python main.py prepare train -c yolov8_cbam_nop2    # without P2
python main.py evaluate -c yolov8_cbam_coco         # scores, with and without slices
```

The images are not included. They go in `data/train/images/` as `img0001.png`, with labels in `data/train/gt/img0001.txt`, one `class,x_min,y_min,width,height` per line.

The other configs and `fuse.py` are earlier experiments that were not trained on this split.

## Data source

The images have the same classes and file naming as the AI CUP 2022 drone counting competition (無人機飛行載具之智慧計數競賽), with data provided by Prof. Jun-Wei Hsieh's AICV Lab, NYCU. The [organiser's data page](https://www.aicup.tw/%E5%89%AF%E6%9C%AC-%E8%B3%87%E6%96%99%E9%9B%86%E4%B8%8B%E8%BC%89) allows academic use only and asks for this credit:

> 教育部人工智慧競賽與標註資料蒐集計畫 (MOE AI competition and labeled data acquisition project)
