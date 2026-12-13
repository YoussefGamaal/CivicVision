# CivicVision

### Real-Time Traffic & Safety Object Detection System

An AI-powered computer vision system for detecting traffic-related objects in images and videos using YOLO26.

<p align="center">
  <strong>Computer Vision | Object Detection | Deep Learning | Traffic Monitoring</strong>
</p>

---

## Project Overview

CivicVision is a computer vision project developed as part of the **Digital Egypt Pioneers Initiative (DEPI)** graduation project.

The system uses YOLO26 to detect and localize important road users in traffic scenes. It supports image and video inference, model fine-tuning, and performance evaluation using object detection metrics.

The project focuses on detecting four object categories:

- Person
- Car
- Motorcycle
- Bus

For each detection, the model generates a bounding box, class label, and confidence score.

---

## Key Features

- **Multi-Class Object Detection:** Detects four traffic-related object categories.
- **Image Detection:** Processes images and visualizes detected objects.
- **Video Detection:** Performs object detection across video frames.
- **Bounding Box Localization:** Identifies the position of detected objects.
- **Confidence Scores:** Provides confidence values for individual predictions.
- **Model Fine-Tuning:** Fine-tunes a pretrained YOLO26 model on a selected dataset.
- **Performance Evaluation:** Evaluates predictions using Precision, Recall, F1-Score, and IoU-based matching.
- **Model Analysis:** Examines detection errors, false positives, and false negatives.
- **Visual Comparison:** Compares pretrained and fine-tuned model outputs.

---

## Object Detection Classes

| Class ID | Object Class |
|---:|---|
| 0 | Person |
| 1 | Car |
| 2 | Motorcycle |
| 3 | Bus |

The project uses four selected categories from the COCO dataset.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO26 | Object detection architecture |
| Ultralytics | Model loading, training, and inference |
| PyTorch | Deep learning framework |
| OpenCV | Image and video processing |
| NumPy | Numerical operations |
| Pandas | Data analysis and metrics |
| Matplotlib | Data visualization |
| Jupyter Notebook | Experimentation and development |
| COCO Dataset | Dataset and ground-truth annotations |

---

## Dataset

The project uses the **COCO 2017 Validation Dataset (val2017)**.

Four categories were selected from the original COCO dataset.

### Selected Dataset Categories

| Project Class | Project Class ID | Original COCO Category ID |
|---|---:|---:|
| Person | 0 | 1 |
| Car | 1 | 3 |
| Motorcycle | 2 | 4 |
| Bus | 3 | 6 |

### Dataset Split

A selected subset of 5,000 images was organized for the fine-tuning experiments.

| Split | Number of Images |
|---|---:|
| Training | 3,600 |
| Validation | 900 |
| Testing | 500 |
| **Total** | **5,000** |

### Data Preprocessing

The preprocessing workflow includes:

- Dataset inspection and analysis.
- Selection of the required object categories.
- COCO annotation processing.
- Conversion of annotations into YOLO format.
- Bounding box coordinate conversion.
- Class ID mapping.
- Label validation.
- Analysis of class distribution.
- Preparation of training, validation, and testing splits.

---

## Model Development

CivicVision uses YOLO26 for object detection.

Two model configurations were explored:

### 1. Pretrained Model

A pretrained YOLO26 model is used for initial detection experiments and image/video inference.

It serves as a reference point for evaluating the fine-tuning workflow.

### 2. Fine-Tuned Model

A YOLO26s model initialized with pretrained weights was fine-tuned using the prepared four-class dataset.

### Training Configuration

| Parameter | Value |
|---|---|
| Architecture | YOLO26s |
| Training Epochs | 10 |
| Image Size | 416 × 416 |
| Batch Size | 4 |
| Optimizer | AdamW |
| Initial Learning Rate | 0.001 |
| Patience | 5 |
| Device | CPU |
| Training Images | 3,600 |
| Validation Images | 900 |

The fine-tuning process was performed using the Ultralytics framework.

---

## Model Evaluation

The fine-tuned model was evaluated on 500 selected COCO validation images using the corresponding ground-truth annotations.

### Evaluation Methodology

A custom IoU-based matching procedure was implemented to calculate:

- True Positives (TP)
- False Positives (FP)
- False Negatives (FN)

The evaluation uses:

- Confidence Threshold: **0.25**
- IoU Threshold: **0.50**
- Class-aware matching.
- One-to-one prediction-to-ground-truth matching.

Only the four selected object categories are considered.

### Overall Results

| Metric | Result |
|---|---:|
| True Positives | 644 |
| False Positives | 374 |
| False Negatives | 671 |
| Precision | 63.26% |
| Recall | 48.97% |
| F1-Score | 55.21% |

### Class-Wise Results

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Person | 65.60% | 53.70% | 59.05% |
| Car | 63.10% | 31.74% | 42.23% |
| Motorcycle | 29.41% | 11.11% | 16.13% |
| Bus | 28.57% | 35.29% | 31.58% |

### Evaluation Insights

- Person detection achieved the highest F1-Score among the four categories.
- Car detection showed moderate precision but relatively low recall.
- Motorcycle detection remains challenging, with a low recall value.
- Bus detection also requires further improvement.
- The results highlight the impact of class imbalance and object detection difficulty on model performance.

**Note:** These results represent the custom evaluation of the fine-tuned model on the selected 500-image test set. They should not be interpreted as a direct comparison with the pretrained model unless both models are evaluated on exactly the same images and settings.

---

## Image Detection

The system supports object detection on individual images.

For each detected object, the model provides:

- Class label.
- Confidence score.
- Bounding box coordinates.

The project includes visual comparisons between pretrained and fine-tuned model predictions.

Generated visual results are available in:

`outputs/image_detection/`

Available artifacts:

- `baseline_detection.jpg`
- `finetuned_detection.jpg`
- `detection_comparison.jpg`

---

## Video Detection

CivicVision also supports video-based object detection.

The system processes video frames and applies the YOLO26 detection model to identify traffic-related objects.

### Video Processing Capabilities

- Frame-by-frame object detection.
- Bounding box visualization.
- Object class identification.
- Confidence score visualization.
- Exporting processed video outputs.

### Sample Video Results

The project includes processed video outputs from both pretrained and fine-tuned models.

Location:

`outputs/video_detection/`

Available outputs:

- `baseline_traffic_detection.mp4`
- `finetuned_traffic_detection.mp4`
- `baseline_traffic_sample_2.mp4`
- `finetuned_traffic_sample_2.mp4`

**Note:** Video detection results are qualitative demonstrations. No ground-truth video annotations were used to calculate video detection accuracy.

---

## Project Structure

```text
CivicVision/
│
├── dataset/
│   ├── coco/
│   │   ├── val2017/
│   │   ├── annotations_trainval2017/
│   │   └── fine_tuning/
│   │
│
├── outputs/
│   │
│   ├── image_detection/
│   │   ├── baseline_detection.jpg
│   │   ├── finetuned_detection.jpg
│   │   └── detection_comparison.jpg
│   │
│   ├── video_detection/
│   │   ├── baseline_traffic_detection.mp4
│   │   ├── finetuned_traffic_detection.mp4
│   │   ├── baseline_traffic_sample_2.mp4
│   │   └── finetuned_traffic_sample_2.mp4
│   │
│   └── results/
│       ├── classification_metrics.csv
│       ├── overall_metrics.csv
│       ├── overall_metrics_comparison.png
│       ├── classification_metrics_comparison.png
│       ├── confidence_threshold_evaluation.csv
│       ├── class_ap_by_object_size.csv
│       ├── false_negatives_by_object_size.csv
│       └── high_confidence_false_positives.csv
│
├── Data_Preprocessing.ipynb
├── Dataset_Analysis.ipynb
├── YOLO_Baseline.ipynb
├── YOLO_Fine_Tuning.ipynb
├── Fine_Tuned_Evaluation.ipynb
│
└── README.md
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YoussefGamaal/CivicVision.git
```

### 2. Navigate to the Project Directory

```bash
cd CivicVision
```

### 3. Install Dependencies

```bash
pip install ultralytics opencv-python numpy pandas matplotlib jupyter
```

### 4. Load the YOLO Model

To load the pretrained model:

```python
from ultralytics import YOLO

model = YOLO("yolo26s.pt")
```

To load the fine-tuned model:

```python
from ultralytics import YOLO

model = YOLO("path/to/best.pt")
```

Replace the checkpoint path with the actual location of the trained model weights.

---

## Running Inference

### Image Inference

```python
from ultralytics import YOLO

model = YOLO("path/to/best.pt")

results = model.predict(
    source="path/to/image.jpg",
    imgsz=640,
    conf=0.25,
    save=True
)
```

### Video Inference

```python
from ultralytics import YOLO

model = YOLO("path/to/best.pt")

results = model.predict(
    source="path/to/video.mp4",
    imgsz=640,
    conf=0.25,
    save=True
)
```

The generated predictions include object locations, class IDs, and confidence scores.

---

## Hardware and Environment

The project development and experiments were conducted using the following environment:

| Component | Specification |
|---|---|
| Operating System | Windows 11 |
| Programming Language | Python 3.13.7 |
| Deep Learning Framework | PyTorch 2.15.0+cpu |
| Detection Framework | Ultralytics 8.4.235 |
| Processor | Intel Core i7-10750H |
| Computing Device | CPU |

Training and inference experiments were conducted without dedicated GPU acceleration.

---

## Future Improvements

Several improvements can be explored in future development:

- Increasing training epochs and experimenting with hyperparameters.
- Addressing class imbalance.
- Improving motorcycle and bus detection performance.
- Experimenting with different YOLO model sizes.
- Evaluating performance on additional traffic datasets.
- Adding object tracking across consecutive video frames.
- Implementing traffic density estimation.
- Integrating real-time camera streams.
- Developing a dashboard for traffic monitoring and visualization.
- Exploring deployment using cloud or edge computing platforms.

---

## Project Team

**CivicVision – DEPI Graduation Project**

Developed collaboratively as part of the Digital Egypt Pioneers Initiative.

The project covers multiple stages of the computer vision workflow, including dataset preparation, model development, fine-tuning, evaluation, and image/video inference.

---

## Acknowledgments

- **Digital Egypt Pioneers Initiative (DEPI)** for the training and graduation project opportunity.
- **Ultralytics** for the YOLO framework.
- **COCO Dataset** for the images and object annotations used in this project.
- **PyTorch** for the deep learning infrastructure.

---

## License

This project is developed for educational and research purposes as part of the DEPI graduation project.

Dataset usage and model distribution are subject to their respective licenses and terms.
