# Lab 4: Object Detection with YOLO

Master's course project — Deep Learning for Image Processing (UAM)  
Authors: Eric Ayestaran Guillorme · Unax Murua Urizarbarrena

## Overview

This lab implements a YOLO-based object detection pipeline from scratch on the PASCAL VOC dataset. It covers anchor generation, proposal generation, IoU-based proposal categorization, a custom prediction network, and comparison of YOLO loss vs. Focal Loss for training.

## Contents

| Notebook | Description |
|----------|-------------|
| `lab4-YOLO_with_PSF.ipynb` | YOLO loss with positive sample filtering |
| `lab4-YOLO_without_PSF.ipynb` | YOLO loss without positive sample filtering |
| `lab4-focal_loss.ipynb` | Training with Focal Loss |

## Pipeline

1. **Anchor Generator** — 9 anchors per grid cell (3 scales × 3 aspect ratios)
2. **Proposal Generator** — anchor transformations to generate bounding box proposals
3. **IoU Computation** — categorizes proposals as positive/negative based on overlap with ground truth
4. **Prediction Network** — YOLO-style head for objectness, class scores, and bbox regression
5. **Loss Functions** — YOLO loss and Focal Loss
6. **Evaluation** — mAP@50 on PASCAL VOC

## Results

### mAP Comparison (50 epochs, PASCAL VOC)

| | YOLO Loss + PSF | YOLO Loss (no PSF) | Focal Loss (no PSF) |
|--|--|--|--|
| mAP (50 epochs) | **11.25%** | 9.29% | 10.81% |

Positive sample filtering (PSF) gives the best result by balancing the contribution of positive and negative anchors during training.

## Analysis

The main limitation of the trained models is a high number of **False Positives**: the detector generates too many overlapping boxes per object, especially in crowded scenes. The core issue is **objectness classification accuracy** — the model assigns high confidence to poorly aligned boxes, which prevents Non-Maximum Suppression (NMS) from filtering them effectively. Class labels are generally correct, so improving bbox regression or multi-class accuracy would be secondary priorities.

## Key Concepts

- Anchor-based detection (grid + scale + aspect ratio)
- IoU for proposal categorization
- YOLO loss: objectness + classification + regression
- Focal Loss for class imbalance in dense prediction
- Non-Maximum Suppression (NMS)
- mAP as detection evaluation metric

## Tech Stack

- Python · PyTorch · torchvision
- PASCAL VOC dataset
- matplotlib · Google Colab

## Author

Eric Ayestaran — MSc Deep Learning in Audio, Video and Image Signal Processing, UAM
