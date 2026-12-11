
from pathlib import Path
import csv
import time

import cv2
import numpy as np
import torch

from ultralytics import YOLO
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = ROOT / "data/videos/traffic.mp4"
MODEL_PATH = ROOT / "yolo26n.pt"
CHECKPOINT = ROOT / "checkpoints/sam2.1_hiera_tiny.pt"

# Hydra configuration: run from sam2_src directory.
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"

OUTPUT_DIR = ROOT / "outputs/full_video_yolo_bytetrack_sam2"

VIDEO_OUTPUT = OUTPUT_DIR / "traffic_intelligence.mp4"
CSV_OUTPUT = OUTPUT_DIR / "vehicle_tracking.csv"


# --------------------------------------------------
# MODEL SETTINGS
# --------------------------------------------------

VEHICLE_CLASSES = [2, 3, 5, 7]

CONFIDENCE = 0.15
IMAGE_SIZE = 1280


# --------------------------------------------------
# TRACK COLORS
# --------------------------------------------------

def get_color(track_id):
    return (
        int((track_id * 37) % 255),
        int((track_id * 67) % 255),
        int((track_id * 97) % 255)
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    for path in [VIDEO_PATH, MODEL_PATH, CHECKPOINT]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    OUTPUT_DIR.mkdir(parents=True)

    # --------------------------------------------------
    # VIDEO INPUT
    # --------------------------------------------------

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open traffic video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("\nVIDEO INFORMATION")
    print("-" * 45)
    print(f"Resolution: {width} x {height}")
    print(f"FPS: {fps:.2f}")
    print(f"Total frames: {total_frames}")
    print(f"Duration: {total_frames / fps:.2f} seconds")

    # --------------------------------------------------
    # VIDEO OUTPUT
    # --------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(VIDEO_OUTPUT),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not initialize video writer.")

    # --------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------

    print("\nLoading YOLO26...")
    yolo_model = YOLO(str(MODEL_PATH))

    print("Loading SAM2.1 Tiny...")

    sam_model = build_sam2(
        CONFIG,
        str(CHECKPOINT),
        device="cuda"
    )

    predictor = SAM2ImagePredictor(sam_model)

    torch.cuda.reset_peak_memory_stats()

    print("\nStarting full-video processing...\n")

    start_time = time.time()
    processed_frames = 0
    total_detections = 0
    unique_track_ids = set()

    # --------------------------------------------------
    # CSV TRACKING DATA
    # --------------------------------------------------

    csv_file = open(
        CSV_OUTPUT,
        "w",
        newline=""
    )

    csv_writer = csv.writer(csv_file)

    csv_writer.writerow([
        "frame",
        "timestamp_seconds",
        "track_id",
        "class_id",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "segmentation_score",
        "mask_pixels"
    ])

    try:

        # --------------------------------------------------
        # FRAME PROCESSING
        # --------------------------------------------------

        with torch.inference_mode():

            while True:

                success, frame = cap.read()

                if not success:
                    break

                processed_frames += 1

                # YOLO + ByteTrack

                result = yolo_model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=VEHICLE_CLASSES,
                    conf=CONFIDENCE,
                    imgsz=IMAGE_SIZE,
                    device=0,
                    verbose=False
                )[0]

                overlay = frame.copy()
                boxes = result.boxes

                frame_vehicle_count = 0

                if boxes is not None and len(boxes) > 0:

                    xyxy = boxes.xyxy.cpu().numpy()
                    class_ids = boxes.cls.int().cpu().tolist()
                    confidences = boxes.conf.cpu().tolist()

                    if boxes.id is not None:
                        track_ids = boxes.id.int().cpu().tolist()
                    else:
                        track_ids = [-1] * len(xyxy)

                    # SAM2 segmentation (FP16 autocast for faster GPU inference)

                    frame_rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    with torch.autocast("cuda", dtype=torch.float16):
                        predictor.set_image(frame_rgb)

                        masks, scores, _ = predictor.predict(
                            box=xyxy,
                            multimask_output=False
                        )

                    # Normalize shapes when only a single vehicle is detected:
                    # SAM2 returns (1, H, W) for 1 box vs (N, 1, H, W) for N > 1 boxes.
                    if masks.ndim == 3:
                        masks = masks[:, None, :, :]
                    if scores.ndim == 1:
                        scores = scores[:, None]

                    frame_vehicle_count = len(xyxy)
                    total_detections += frame_vehicle_count

                    # Draw masks, boxes and tracking IDs

                    for i, (box, track_id, class_id, confidence) in enumerate(
                        zip(xyxy, track_ids, class_ids, confidences)
                    ):

                        mask = masks[i, 0] > 0

                        color = (
                            get_color(track_id)
                            if track_id >= 0
                            else (255, 255, 255)
                        )

                        overlay[mask] = (
                            overlay[mask].astype(np.float32) * 0.5
                            + np.array(color, dtype=np.float32) * 0.5
                        ).astype(np.uint8)

                        x1, y1, x2, y2 = map(int, box)

                        cv2.rectangle(
                            overlay,
                            (x1, y1),
                            (x2, y2),
                            color,
                            2
                        )

                        cv2.putText(
                            overlay,
                            f"ID:{track_id} Class:{class_id}",
                            (x1, max(25, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            color,
                            2
                        )

                        if track_id >= 0:
                            unique_track_ids.add(track_id)

                        timestamp = (
                            (processed_frames - 1) / fps
                            if fps > 0 else 0
                        )

                        csv_writer.writerow([
                            processed_frames,
                            round(timestamp, 3),
                            track_id,
                            class_id,
                            round(confidence, 4),
                            x1, y1, x2, y2,
                            round(float(scores[i].reshape(-1)[0]), 4),
                            int(mask.sum())
                        ])

                # Frame information

                cv2.putText(
                    overlay,
                    f"Vehicles: {frame_vehicle_count}",
                    (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 255),
                    3
                )

                cv2.putText(
                    overlay,
                    f"Frame: {processed_frames}/{total_frames}",
                    (40, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

                writer.write(overlay)

                # Progress report every 30 frames

                if processed_frames % 30 == 0:

                    elapsed = time.time() - start_time
                    processing_fps = processed_frames / elapsed

                    print(
                        f"Frame {processed_frames}/{total_frames} | "
                        f"Vehicles: {frame_vehicle_count} | "
                        f"Speed: {processing_fps:.2f} FPS"
                    )

                    csv_file.flush()

    finally:

        cap.release()
        writer.release()
        csv_file.close()

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    elapsed = time.time() - start_time

    average_fps = (
        processed_frames / elapsed
        if elapsed > 0 else 0
    )

    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )

    print("\n" + "=" * 55)
    print("FULL VIDEO PROCESSING COMPLETE")
    print("=" * 55)

    print(f"Frames processed: {processed_frames}/{total_frames}")
    print(f"Total detections: {total_detections}")
    print(f"Unique tracked IDs: {len(unique_track_ids)}")
    print(f"Processing time: {elapsed / 60:.2f} minutes")
    print(f"Average processing FPS: {average_fps:.2f}")
    print(f"Peak GPU memory: {peak_memory:.2f} GB")

    print(f"\nVideo: {VIDEO_OUTPUT}")
    print(f"CSV: {CSV_OUTPUT}")


if __name__ == "__main__":
    main()
