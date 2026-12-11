# AI Traffic Intelligence System

An AI-powered traffic analysis project that combines **YOLO26, ByteTrack and SAM2.1 Tiny** to detect, track and segment vehicles in traffic videos.

## Project Overview

This project processes traffic video footage and identifies vehicles across consecutive frames. It combines object detection, multi-object tracking and image segmentation to generate visual outputs and structured vehicle-tracking data.

### Key Features

- Vehicle detection using YOLO26.
- Multi-object tracking using ByteTrack.
- Vehicle segmentation using SAM2.1 Tiny.
- Persistent vehicle tracking IDs.
- Bounding-box and segmentation-mask visualization.
- Vehicle detection and tracking data exported to CSV.
- Video processing and performance reporting.
- Separate vehicle auto-annotation and tracking experiments.

## System Architecture

**Input Traffic Video**

↓

**YOLO26 – Vehicle Detection**

↓

**ByteTrack – Vehicle Tracking**

↓

**SAM2.1 Tiny – Vehicle Segmentation**

↓

**OpenCV – Visualization**

↓

**Processed Video + CSV Results**

## Technologies Used

- Python
- PyTorch
- YOLO26
- ByteTrack
- SAM2.1 Tiny
- OpenCV
- NumPy
- Ultralytics

## Supported Vehicle Classes

The main pipeline processes these COCO vehicle classes:

| Class ID | Vehicle |
|---|---|
| 2 | Car |
| 3 | Motorcycle |
| 5 | Bus |
| 7 | Truck |

## Project Structure

```text
AI_Traffic_Intelligence/
│
├── assets/
│   ├── annotation_preview.jpg
│   ├── contact_sheet.jpg
│   ├── counting_line_preview.jpg
│   └── multi_vehicle_segmentation.jpg
│
├── checkpoints/
│   └── sam2.1_hiera_tiny.pt
│
├── data/
│   └── videos/
│       └── traffic.mp4
│
├── results/
│   ├── tracking_log.csv
│   └── vehicle_tracking.csv
│
├── src/
│   ├── auto_annotation/
│   │   └── annotate_video.py
│   ├── full_video_yolo_bytetrack_sam2.py
│   ├── temporal_vehicle_tracking.py
│   ├── tracking_engine.py
│   ├── vehicle_counter.py
│   ├── validate_tracking.py
│   ├── yolo_bytetrack_sam2.py
│   └── SAM2 experiment scripts
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Visual Results

### Vehicle Detection and Tracking

![Detection and tracking](assets/contact_sheet.jpg)

### SAM2 Vehicle Segmentation

![Vehicle segmentation](assets/multi_vehicle_segmentation.jpg)

### Vehicle Counting

![Vehicle counting](assets/counting_line_preview.jpg)

### Automatic Annotation

![Automatic annotation](assets/annotation_preview.jpg)

## Output Data

The main pipeline generates:

**1. Processed Video**

`traffic_intelligence.mp4`

Contains vehicle bounding boxes, tracking IDs, segmentation masks and frame-level vehicle counts.

**2. Vehicle Tracking CSV**

`vehicle_tracking.csv`

Contains:

- Frame number
- Timestamp
- Tracking ID
- Vehicle class ID
- Detection confidence
- Bounding-box coordinates
- Segmentation score
- Segmentation mask pixel count

**3. Tracking Log CSV**

`tracking_log.csv`

Contains frame names, tracking IDs, class IDs, confidence scores and bounding-box coordinates.

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI_Traffic_Intelligence
```

### 2. Create a virtual environment

```bash
python3 -m venv sam2-venv
source sam2-venv/bin/activate
```

### 3. Install PyTorch

Install a CUDA-compatible PyTorch and torchvision version suitable for your NVIDIA GPU.

### 4. Install project dependencies

```bash
pip install -r requirements.txt
```

### 5. Install SAM2

```bash
git clone https://github.com/facebookresearch/sam2.git sam2_src

cd sam2_src
pip install -e .
cd ..
```

### 6. Add the required model files

Place the following files in their respective locations:

```text
yolo26n.pt
checkpoints/sam2.1_hiera_tiny.pt
data/videos/traffic.mp4
```

The model checkpoints and input video are not included in this repository.

## Run the Main Pipeline

The SAM2 configuration is resolved relative to the SAM2 source directory. Run the script from that directory:

```bash
cd sam2_src
python ../src/full_video_yolo_bytetrack_sam2.py
```

The output directory will be:

```text
outputs/full_video_yolo_bytetrack_sam2/
```

**Note:** The main script currently uses CUDA and expects a compatible NVIDIA GPU. It also stops if its output directory already exists, so preserve or rename previous results before another run.

## Project Goal

To explore the integration of modern computer vision techniques for vehicle detection, multi-object tracking and instance segmentation, with structured outputs that can support further traffic analysis.

## Author

**Yogesh S**

Computer Science and Engineering – Artificial Intelligence and Machine Learning

Interests: Computer Vision, Deep Learning and AI-based applications.
