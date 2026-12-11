# 🚦 AI Traffic Intelligence
### End-to-End Vehicle Detection, Multi-Object Tracking & Pixel-Level Segmentation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rival5555/vehicle-detection-tracking-sam2/blob/main/colab_test.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20FP16-EE4C2C?logo=pytorch&logoColor=white)
![YOLO26](https://img.shields.io/badge/Detector-YOLO26n-00FFFF)
![SAM2.1](https://img.shields.io/badge/Segmentation-SAM%202.1%20Tiny-0467DF)
![ByteTrack](https://img.shields.io/badge/Tracker-ByteTrack-2ECC71)

> **Turning raw traffic footage into pixel-accurate, ID-persistent structured intelligence.**  
> Most traffic pipelines stop at bounding boxes. This project fuses **YOLO26**, **ByteTrack**, and **SAM 2.1 Tiny** into a unified vision pipeline that detects vehicles, preserves identities across frames, carves out exact instance masks, counts directional flow, and exports frame-by-frame telemetry to CSV.

---

## 🎯 Why This Three-Stage Stack?

Each model solves a distinct failure mode of real-world traffic scenes:

| Stage | Model | What It Solves |
|---|---|---|
| **1. Detect** | **YOLO26n** (`imgsz=1280`, `conf=0.15`) | High-recall vehicle localization for both foreground and distant traffic across 4 COCO vehicle classes (`car`, `motorcycle`, `bus`, `truck`). |
| **2. Track** | **ByteTrack** (`bytetrack.yaml`) | Associates detections across frames—even low-confidence ones during brief occlusions—assigning persistent `track_id`s. |
| **3. Segment** | **SAM 2.1 Tiny** (`FP16 autocast`) | Converts tracked boxes into crisp pixel masks with confidence scores and exact mask areas (`mask_pixels`), enabling fine-grained spatial analysis. |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[Raw Traffic Video<br/>traffic.mp4] --> B[YOLO26n<br/>Vehicle Detection]
    B --> C[ByteTrack<br/>Persistent IDs]
    C --> D[SAM 2.1 Tiny<br/>FP16 Box-Prompted Masks]
    D --> E[OpenCV Renderer<br/>Masks + Boxes + IDs]
    D --> F[Telemetry Logger<br/>CSV Export]
    E --> G[traffic_intelligence.mp4]
    F --> H[vehicle_tracking.csv]
```

---

## 🖼️ Visual Showcase

| Detection & Multi-Object Tracking | SAM 2.1 Multi-Vehicle Segmentation |
| :---: | :---: |
| ![Detection and tracking](assets/contact_sheet.jpg) | ![Vehicle segmentation](assets/multi_vehicle_segmentation.jpg) |
| **Directional Line-Crossing Counter** | **YOLO Auto-Annotation Export** |
| ![Vehicle counting](assets/counting_line_preview.jpg) | ![Automatic annotation](assets/annotation_preview.jpg) |

---

## 🧪 Inside the Codebase

This repository is organized into **production pipelines** and an **R&D lab** documenting how segmentation and temporal propagation were prototyped and refined.

### Core Pipelines
| Script | Purpose | Key Output |
|---|---|---|
| [`src/full_video_yolo_bytetrack_sam2.py`](src/full_video_yolo_bytetrack_sam2.py) | **Main end-to-end pipeline** — YOLO26 + ByteTrack + FP16 SAM 2.1 Tiny on full video with live stats and GPU memory reporting. | `traffic_intelligence.mp4` + `vehicle_tracking.csv` |
| [`src/vehicle_counter.py`](src/vehicle_counter.py) | **Directional traffic counter** — counts unique tracked vehicles crossing a configurable horizontal line (`LINE_POSITION = 0.55`) split by class and direction (`up` / `down`). | `counting_traffic_v2.mp4` |
| [`src/tracking_engine.py`](src/tracking_engine.py) | **Lightweight tracker** — real-time YOLO26 + ByteTrack without SAM2 overhead, overlaying live processing FPS. | `tracked_traffic.mp4` |
| [`src/validate_tracking.py`](src/validate_tracking.py) | **Tracking persistence auditor** — evaluates ID stability, average vehicles/frame, and tracks surviving 5+ frames. | `tracking_log.csv` |
| [`src/auto_annotation/annotate_video.py`](src/auto_annotation/annotate_video.py) | **Dataset bootstrapper** — samples frames at fixed intervals and generates normalized YOLO `.txt` labels for downstream training or SAM2 testing. | `outputs/auto_annotation/{images,labels}` |

### SAM 2.1 R&D & Experiment Suite
| Script | What It Explores |
|---|---|
| [`src/sam2_image_test.py`](src/sam2_image_test.py) | Single-vehicle box-prompted segmentation baseline. |
| [`src/sam2_multi_vehicle_test.py`](src/sam2_multi_vehicle_test.py) | Sequential segmentation of every detected vehicle in a crowded frame. |
| [`src/sam2_guided_pair_test.py`](src/sam2_guided_pair_test.py) | Disambiguating overlapping vehicles using positive + negative center point prompts. |
| [`src/sam2_multi_point_test.py`](src/sam2_multi_point_test.py) | Multi-point positive/negative prompting to minimize mask overlap between adjacent vehicles. |
| [`src/sam2_video_tracking_test.py`](src/sam2_video_tracking_test.py) | Temporal mask propagation across frames using `SAM2VideoPredictor`. |
| [`src/yolo_bytetrack_sam2.py`](src/yolo_bytetrack_sam2.py) | Frame-directory prototype of the full YOLO + ByteTrack + SAM2 integration. |
| [`src/temporal_vehicle_tracking.py`](src/temporal_vehicle_tracking.py) | Hybrid experiment seeding `SAM2VideoPredictor` with frame-0 ByteTrack boxes (`offload_video_to_cpu=True`). |

---

## 📊 Structured Telemetry Output

Every run of the main pipeline writes a rich per-detection log to `vehicle_tracking.csv` (sample included in [`results/vehicle_tracking.csv`](results/vehicle_tracking.csv) — **49,378 detections** across **1,800 frames** of 4K traffic footage):

```csv
frame,timestamp_seconds,track_id,class_id,confidence,x1,y1,x2,y2,segmentation_score,mask_pixels
1,0.0,1,2,0.9208,754,1369,1428,1983,0.9794,331516
1,0.0,2,2,0.8833,1154,1311,1667,1796,0.9706,116882
1,0.0,15,5,0.4823,2126,450,2424,722,0.9679,64524
```

**Supported COCO Classes:** `2` Car · `3` Motorcycle · `5` Bus · `7` Truck

---

## 🚀 Quickstart

### Option A — Run in Google Colab (Recommended, Free T4 GPU)

Click the badge at the top or open [`colab_test.ipynb`](colab_test.ipynb) in Google Colab:
1. Switch runtime to **T4 GPU** (*Runtime → Change runtime type*).
2. Run the cells in order — the notebook clones this repo, installs SAM 2, downloads `yolo26n.pt` and `sam2.1_hiera_tiny.pt`, lets you upload a test `.mp4`, runs the full pipeline, and downloads the rendered video + CSV.

### Option B — Local NVIDIA GPU Setup

```bash
# 1. Clone the repository
git clone https://github.com/Rival5555/vehicle-detection-tracking-sam2.git
cd vehicle-detection-tracking-sam2

# 2. Create and activate a virtual environment
python -m venv sam2-venv
# Linux/macOS: source sam2-venv/bin/activate
# Windows:     .\sam2-venv\Scripts\Activate.ps1

# 3. Install CUDA-enabled PyTorch (example: CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 4. Install core dependencies
pip install -r requirements.txt

# 5. Clone and install SAM 2
git clone https://github.com/facebookresearch/sam2.git sam2_src
pip install -e sam2_src
```

Place the required assets (excluded from Git due to file size):
```text
yolo26n.pt                          # Auto-downloaded by Ultralytics on first load
checkpoints/sam2.1_hiera_tiny.pt    # Official Meta SAM 2.1 Tiny checkpoint
data/videos/traffic.mp4             # Your input traffic video
```

Run the main pipeline from `sam2_src` so Hydra resolves `configs/sam2.1/sam2.1_hiera_t.yaml`:
```bash
cd sam2_src
python ../src/full_video_yolo_bytetrack_sam2.py
```

> **Note:** The main script safeguards previous experiments by raising `FileExistsError` if `outputs/full_video_yolo_bytetrack_sam2/` already exists. Rename or remove the folder before starting a new run.

---

## 📁 Repository Layout

```text
vehicle-detection-tracking-sam2/
├── assets/                          # Visual previews for documentation
├── results/                         # Sample CSV outputs (vehicle_tracking.csv, tracking_log.csv)
├── src/
│   ├── full_video_yolo_bytetrack_sam2.py   # Main YOLO26 + ByteTrack + SAM 2.1 pipeline
│   ├── vehicle_counter.py                  # Directional line-crossing counter
│   ├── tracking_engine.py                  # Lightweight detection + tracking script
│   ├── validate_tracking.py                # Track ID persistence audit
│   ├── temporal_vehicle_tracking.py        # SAM2 video propagation hybrid
│   ├── yolo_bytetrack_sam2.py              # Frame-based integration prototype
│   ├── sam2_*_test.py                      # Single, multi-vehicle, guided-point & video tests
│   └── auto_annotation/
│       └── annotate_video.py               # YOLO-format frame & label exporter
├── colab_test.ipynb                 # Ready-to-run Google Colab GPU notebook
├── requirements.txt
└── README.md
```

---

## 🗺️ Roadmap Ideas

- [ ] CLI arguments (`argparse`) for video path, confidence threshold, output path, and device selection
- [ ] Unify directional line-counting + speed estimation directly into the main SAM2 pipeline
- [ ] Add class-agnostic NMS / overlap filtering to eliminate duplicate multi-class boxes at low confidence
- [ ] Export analytics dashboards (traffic volume over time, class distribution, lane occupancy)
