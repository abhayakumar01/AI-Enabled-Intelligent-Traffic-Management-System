# Accident Detection Model Performance

This report distinguishes the two models used by the system:

- **Accident detector:** YOLO object-detection model, evaluated on accident bounding boxes.
- **Accident classifier:** YOLO image-classification model, evaluated on complete accident and non-accident frames.

- **Evaluated at (UTC):** 2026-11-05T04:40:42+00:00
- **Checkpoint:** `C:\Users\abhay\OneDrive\Documents\GitHub\AI-Enabled-Intelligent-Traffic-Management-System\accident_best.pt`
- **Checkpoint SHA-256:** `b02c5740e2cb7ed9804e2548cd49eb70139a7d2e39e3599a4154a1180885f138`
- **Dataset config:** `C:\Users\abhay\OneDrive\Documents\GitHub\AI-Enabled-Intelligent-Traffic-Management-System\accident_dataset.yaml`
- **Validation images:** `C:\Users\abhay\OneDrive\Documents\GitHub\AI-Enabled-Intelligent-Traffic-Management-System\datasets\accident\images\val` (97 total: 46 accident, 51 no accident)
- **Split:** `val` only; these results are validation metrics, not a separate held-out test result.

## Model summary

| Metric | Accident detector | Accident classifier |
|---|---:|---:|
| Precision | 67.56% | 95.74% |
| Recall / sensitivity | 95.07% | 97.83% |
| mAP@0.50 | 83.86% | N/A |
| mAP@0.50:0.95 | 79.38% | N/A |
| Accuracy | 74.23% image-level | 96.94% |
| Specificity | 90.20% image-level | 96.15% |
| F1 | 67.53% image-level | 96.77% |
| ROC AUC | 0.8495 image-level | 0.9921 |

## Accident detector metrics

These are Ultralytics detection metrics. Precision and recall use the validator's F1-optimal confidence operating point. AP summarizes precision-recall over confidence thresholds; mAP@0.50:0.95 also averages over IoU thresholds.

| Metric | Result |
|---|---:|
| Precision | 0.6756 (67.6%) |
| Recall | 0.9507 (95.1%) |
| F1 (from reported precision and recall) | 0.7899 (79.0%) |
| mAP@0.50 | 0.8386 (83.9%) |
| mAP@0.50:0.95 | 0.7938 (79.4%) |

### Understanding mAP

Mean Average Precision (mAP) is an object-detection metric, so it is not reported for
the classifier:

- **mAP@0.50** averages precision across all classes at an intersection-over-union (IoU)
  threshold of 0.50. It measures whether a predicted box overlaps a ground-truth box by
  at least 50%.
- **mAP@0.50:0.95** averages AP over IoU thresholds from 0.50 through 0.95 in steps of
  0.05. This is a stricter and more complete localization measure.
- A classifier has no predicted bounding boxes, so IoU-based mAP is not applicable.

### Per-class detection results

| Class | Precision | Recall | AP@0.50 | AP@0.50:0.95 |
|---|---:|---:|---:|---:|
| truck | N/A | N/A | N/A | N/A |
| accident | 0.6756 (67.6%) | 0.9507 (95.1%) | 0.8386 (83.9%) | 0.7938 (79.4%) |
| van | N/A | N/A | N/A | N/A |
| car | N/A | N/A | N/A | N/A |
| bike | N/A | N/A | N/A | N/A |
| bus | N/A | N/A | N/A | N/A |

Classes absent from the validation annotations have no per-class score. The validation labels contain annotations for: accident.

## Image-level accident classification

Each validation image is counted as accident-positive if it has at least one ground-truth accident box. A prediction is positive if the model predicts at least one `accident` box at confidence >= 0.25 (NMS IoU=0.70). This makes accuracy meaningful for the binary image-level task; it is not an object-detection accuracy score.

| Metric | Result |
|---|---:|
| Accuracy | 0.7423 (74.2%) |
| Precision | 0.8387 (83.9%) |
| Recall / sensitivity | 0.5652 (56.5%) |
| Specificity | 0.9020 (90.2%) |
| F1 | 0.6753 (67.5%) |
| ROC AUC (image-level) | 0.8495 |

### Image-level confusion matrix

| Actual \ Predicted | Accident | No accident |
|---|---:|---:|
| Accident | 26 (TP) | 20 (FN) |
| No accident | 5 (FP) | 46 (TN) |

[Download the image-level confusion matrix CSV](binary_confusion_matrix.csv).

### Image-level ROC/AUC analysis

For each image, the ROC score is the highest confidence among predicted `accident` boxes; images without an accident prediction receive a score of 0. Predictions for this analysis use a confidence floor of 0.001. The ROC curve sweeps score thresholds across these image-level scores. This AUC measures accident-presence ranking, not bounding-box localization; object-detection AP is reported separately.

**ROC AUC:** 0.8495

![Image-level accident ROC curve](image_level_roc_curve.png)

[Download image-level ROC points and thresholds](image_level_roc_curve.csv).

## Accident classifier metrics

- **Checkpoint:** `runs/classify/runs/classify/accident_cls/weights/best.pt`
- **Validation split:** 98 images (46 accident, 52 non-accident)
- **Task:** Binary whole-image classification

| Metric | Result |
|---|---:|
| Accuracy | 96.94% |
| Precision | 95.74% |
| Recall / sensitivity | 97.83% |
| Specificity | 96.15% |
| F1 | 96.77% |
| ROC AUC | 0.9921 |
| mAP@0.50 | N/A |
| mAP@0.50:0.95 | N/A |

### Classifier confusion matrix

| Actual \ Predicted | Accident | Non Accident |
|---|---:|---:|
| Accident | 45 (TP) | 1 (FN) |
| Non Accident | 2 (FP) | 50 (TN) |

![Classifier confusion matrix](../../runs/classify/runs/classify/accident_cls/confusion_matrix.png)

## Detection confusion matrix

The following plot is generated by Ultralytics validation and includes the detector's classes and background (missed/extra detections).

![Ultralytics detection confusion matrix](validation/confusion_matrix.png)

## Interpretation and limitations

- Object detection has no single well-defined true-negative count, so detection quality is reported with precision, recall, F1, and mAP rather than an overall detection accuracy.
- The binary accuracy above measures accident presence per image at the specified confidence threshold; it does not measure bounding-box localization quality.
- This report uses the configured validation split. Use a separate, representative test set for a final unbiased assessment.
