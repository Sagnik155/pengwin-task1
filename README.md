# PENGWIN 2026 – Automatic Peripelvic Fracture CT Segmentation

## Overview

This repository contains a prototype implementation for **Task 1 of the PENGWIN 2026 Challenge**, focusing on the automatic segmentation of peripelvic fracture CT scans using a 3D deep learning pipeline.

The project demonstrates the complete workflow from medical image loading to model training, inference, visualization, and evaluation.

> **Current Status:** Prototype implementation for demonstration and future competition development.

---

## Dataset

- **Challenge:** PENGWIN 2026 Task 1
- **Modality:** 3D CT (.mha)
- **Training Cases:** 340
- **Test Cases:** 160 (organizer-held)
- **Labels:**
  - 0 → Background
  - 1–50 → Sacrum fragments
  - 51–100 → Left Hip fragments
  - 101–150 → Right Hip fragments
  - 151–200 → Femur fragments

---

## Project Pipeline

```
CT Scan (.mha)
        │
        ▼
Data Loading
        │
        ▼
Preprocessing
        │
        ▼
Foreground Patch Sampling
        │
        ▼
3D U-Net (MONAI)
        │
        ▼
Training
        │
        ▼
Checkpoint Generation
        │
        ▼
Inference
        │
        ▼
Prediction Visualization
        │
        ▼
Evaluation Metrics
```

---

## Current Features

- Medical image loading using SimpleITK
- CT intensity normalization
- Body cropping
- Foreground-aware patch extraction
- 3D U-Net using MONAI
- Model training with DiceCE loss
- Inference pipeline
- Prediction visualization
- Dice Score
- IoU Score
- Pixel Accuracy

---

## Repository Structure

```
configs/
data/
datasets/
evaluation/
inference/
models/
outputs/
postprocessing/
preprocessing/
tests/
training/
utils/
```

---

## Prototype Results

The current prototype demonstrates:

- End-to-end deep learning pipeline
- Successful model training
- Checkpoint generation
- Prediction generation
- Visualization
- Evaluation metrics

---

## Current Limitations

This repository represents a prototype implementation.

The following competition features are planned for future work:

- Adaptive Border-Boundary-Core (ABBC) representation
- Dynamic boundary thickness
- Instance reconstruction
- Watershed post-processing
- Connected-component labeling
- Small-fragment enhancement
- Deep supervision
- Sliding-window full-volume inference

---

## Technologies

- Python 3.10
- PyTorch
- MONAI
- SimpleITK
- NumPy
- Matplotlib

---

## Running the Project

### Train

```bash
python -m training.trainer
```

### Inference

```bash
python -m inference.run_inference
```

### Demo

```bash
python demo.py
```

---

## Future Work

This prototype will be extended toward a full competition-ready implementation by integrating:

- ABBC segmentation targets
- Instance-aware post-processing
- Advanced loss functions
- Full-volume inference
- Docker packaging for Grand Challenge submission

---

## Authors

Developed as part of the PENGWIN 2026 Challenge prototype.