# Small Object Detection in Aerial Images

English | [繁體中文](README.zh-TW.md)

Vehicle and person detection in drone footage, tested at a location the model has never seen. YOLOv8n with a P2 head and CBAM scores 0.77 mAP50 on its training locations but only 0.18 at the new one. Enlarging slices of the image finds many more small objects there, at the cost of more false detections.

PyTorch · 2025, retrained and analysed in 2026

## 1. Data

| Class | Boxes | Share | Median size, training | Median size, validation |
|---|---|---|---|---|
| car | 23,275 | 70% | 28 px | 22 px |
| motorcycle | 5,348 | 16% | 17 px | 8 px |
| person | 3,363 | 10% | 13 px | 8 px |
| hov | 1,345 | 4% | 35 px | 26 px |

Size is the square root of the box area at 1280 px input. The class `hov` covers trucks, buses and excavators.

The 950 images are video frames with shuffled file names, so a random split puts the same parking lot in training and validation. `src/locations.py` matches SIFT features between frames and finds seven filming locations. I hold out one location that contains all four classes.

![Frames per filming location](assets/split.svg)

## 2. Method

The model is YOLOv8n with CBAM attention after each backbone stage, trained at 1280 px. Images with rare classes are repeated up to five times, which turns 756 images into a list of 2,259. I compare three choices:

- **COCO weights** or training from scratch. The added layers shift the layer numbers, so `src/train.py` copies the 16 matching pretrained layers in order.
- **P2 head**, an extra stride-4 detection level for small objects. Everything else stays the same.
- **Enlarged slices.** At prediction time, the image is cut into overlapping 640 px slices, each resized to 1280 px. Objects become three times larger than in the whole image. The boxes are merged with those from the whole image.

The code also has CoordAttention, training on slices, and box fusion of three models. These models have not been trained on the new split, so they are not compared here.

## 3. Results

| Weights | P2 | Prediction | mAP50 | mAP50-95 | Recall | Precision |
|---|---|---|---|---|---|---|
| From scratch | Yes | Whole image | 0.17 | 0.060 | 0.36 | 0.69 |
| COCO | No | Whole image | 0.18 | 0.065 | 0.37 | 0.65 |
| COCO | Yes | Whole image | 0.18 | 0.066 | 0.37 | **0.72** |
| COCO | No | Enlarged slices | 0.20 | 0.060 | 0.51 | 0.41 |
| COCO | Yes | Enlarged slices | **0.22** | 0.066 | **0.52** | 0.46 |

Scores use the COCO API on the 194 validation images. Recall and precision use a confidence of 0.25.

![Change in recall from the P2 level and from enlarged slices](assets/ablation.svg)

**Enlarging helps small objects.** Recall for 8–16 px objects rises from 0.06 to 0.36, while objects of 32 px or more do not gain. Precision falls from 0.72 to 0.46, so mAP50-95 stays the same.

**P2 does not help at the new location.** It does help on the training images, where recall for 8–16 px objects is 0.53 with P2 and 0.44 without. The gain does not carry over to a new place.

**COCO weights train faster but end level.** The best epoch comes at 38 instead of 87, and the final score is only 0.006 higher. With one run each, this is too small to call an improvement.

![The same road without and with enlarged slices](assets/enlarged_slices.jpg)

This is one of the clearest examples, not a typical one. Enlarging finds more objects in 117 of the 192 validation images that contain objects, the same number in 68, and fewer in 7. Image: AI CUP 2022, see [Data source](#data-source).

## 4. Error analysis

![Recall at training locations and at the new location](assets/error_analysis.svg)

The figure uses the model with COCO weights and P2, on whole images.

**Size.** Objects at the new location are smaller, and half of the people and motorcycles there are under 8 px. Size is not the full explanation: for cars of 16–24 px, recall is 0.93 on the training images and 0.51 at the new location.

**Variety.** Large `hov` objects (32 px or more) fall from 0.97 to 0.12, while cars of the same size only fall from 0.99 to 0.92. In 100 random `hov` crops from training, about a quarter show the same excavator or the same white truck, and none shows a coach. At the new location, about a quarter of 56 crops are parked coaches. Repeating images balances the number of boxes but does not add new vehicles.

**Type of miss.** 71% of the `hov` objects and 90% of the motorcycles at the new location have no detection near them. Only 13% of the `hov` objects are detected as a car.

## 5. Limitations

There is only one held-out location, the best epoch was chosen on it, and each model was trained once. The comparison with the training images also includes ordinary overfitting, not only the change of place.

Next steps are to hold out each location in turn and to add more varied trucks and buses, for example from a public aerial dataset.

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

## Data source

The images have the same classes and file naming as the AI CUP 2022 drone counting competition (無人機飛行載具之智慧計數競賽), with data provided by Prof. Jun-Wei Hsieh's AICV Lab, NYCU. The [organiser's data page](https://www.aicup.tw/%E5%89%AF%E6%9C%AC-%E8%B3%87%E6%96%99%E9%9B%86%E4%B8%8B%E8%BC%89) allows academic use only and asks for this credit:

> 教育部人工智慧競賽與標註資料蒐集計畫 (MOE AI competition and labeled data acquisition project)
