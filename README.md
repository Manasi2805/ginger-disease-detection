# Ginger Leaf Disease Detection using YOLOv11

An optimized, CPU-friendly Computer Vision pipeline using **YOLOv11** to automate the detection of **Bacterial Wilt** and **Leaf Blight** in ginger crops. Designed for automated dataset preprocessing, hyperparameter tuning, and deployment on resource-constrained edge devices, grounded in peer-reviewed academic research.

## Repository Structure
- `Ginger6.py` — Main YOLOv11 training, validation, and inference pipeline for ginger foliage disease detection.
- `cord2.py` — Dataset preprocessing, coordinate/annotation formatting, and image segmentation utilities.
- `ginger_data.yaml` — YOLO dataset configuration defining class labels (`Bacterial Wilt`, `Leaf Blight`, healthy foliage) and dataset paths.

## Key Features
- **Automated Preprocessing:** Standardizes field-collected leaf imagery and bounding-box annotations for YOLO training.
- **CPU-Friendly Optimization:** Tuned hyperparameters and lightweight model architecture suitable for edge deployment without high-end GPU hardware.
- **Multi-Class Disease Identification:** Accurately detects and localizes early-stage Bacterial Wilt and Leaf Blight symptoms on ginger leaves.

## Getting Started
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Manasi2805/ginger-disease-detection.git](https://github.com/Manasi2805/ginger-disease-detection.git)
   cd ginger-disease-detection
