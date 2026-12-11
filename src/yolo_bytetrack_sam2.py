
from pathlib import Path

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

MODEL_PATH = ROOT / "yolo26n.pt"

FRAMES_DIR = ROOT / "outputs/sam2_video_test/frames"

CHECKPOINT = ROOT / "checkpoints/sam2.1_hiera_tiny.pt"

# Hydra resolves this relative to the installed SAM2 package.
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"

OUTPUT_DIR = ROOT / "outputs/yolo_bytetrack_sam2_test_v2"


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

VEHICLE_CLASSES = [2, 3, 5, 7]

CONFIDENCE = 0.15
IMAGE_SIZE = 1280


# --------------------------------------------------
# UTILITIES
# --------------------------------------------------

def get_color(track_id):
    return (
        int((track_id * 37) % 255),
        int((track_id * 67) % 255),
        int((track_id * 97) % 255)
    )


def main():

    # Safety checks: do not overwrite existing outputs.

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}\n"
            "Rename or move it manually before running again."
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"SAM2 checkpoint not found: {CHECKPOINT}")

    if not FRAMES_DIR.exists():
        raise FileNotFoundError(f"Frames directory not found: {FRAMES_DIR}")

    frames = sorted(FRAMES_DIR.glob("*.jpg"))

    if not frames:
        raise RuntimeError("No extracted frames found.")

    OUTPUT_DIR.mkdir(parents=True)

    # --------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------

    print("Loading YOLO26...")

    yolo_model = YOLO(str(MODEL_PATH))

    print("Loading SAM2.1 Tiny...")

    sam_model = build_sam2(
        CONFIG,
        str(CHECKPOINT),
        device="cuda"
    )

    predictor = SAM2ImagePredictor(sam_model)

    torch.cuda.reset_peak_memory_stats()

    print("\nStarting YOLO + ByteTrack + SAM2 integration...\n")

    # --------------------------------------------------
    # PROCESS FRAMES
    # --------------------------------------------------

    with torch.inference_mode():

        for frame_number, frame_path in enumerate(frames, start=1):

            frame = cv2.imread(str(frame_path))

            if frame is None:
                print(f"Skipping unreadable frame: {frame_path.name}")
                continue

            # YOLO detection + persistent ByteTrack IDs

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

            boxes = result.boxes

            overlay = frame.copy()

            vehicle_count = 0

            if (
                boxes is not None
                and boxes.id is not None
                and len(boxes) > 0
            ):

                xyxy = boxes.xyxy.cpu().numpy()
                track_ids = boxes.id.int().cpu().tolist()
                class_ids = boxes.cls.int().cpu().tolist()

                # SAM2 image segmentation for detected vehicles

                frame_rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                predictor.set_image(frame_rgb)

                masks, scores, _ = predictor.predict(
                    box=xyxy,
                    multimask_output=False
                )

                vehicle_count = len(track_ids)

                # Draw segmentation masks and tracking IDs

                for i, (box, track_id, class_id) in enumerate(
                    zip(xyxy, track_ids, class_ids)
                ):

                    mask = masks[i, 0] > 0

                    color = get_color(track_id)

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
                        0.7,
                        color,
                        2
                    )

            # Display frame statistics

            cv2.putText(
                overlay,
                f"Vehicles: {vehicle_count}",
                (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 255),
                3
            )

            # Save output frame

            output_path = OUTPUT_DIR / frame_path.name

            cv2.imwrite(str(output_path), overlay)

            print(
                f"Frame {frame_number}/{len(frames)} | "
                f"Vehicles: {vehicle_count} | "
                f"Saved: {output_path.name}"
            )

    # --------------------------------------------------
    # COMPLETE
    # --------------------------------------------------

    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print("\n" + "=" * 50)
    print("YOLO + BYTETRACK + SAM2 INTEGRATION COMPLETE")
    print("=" * 50)

    print(f"Frames processed: {len(frames)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Peak GPU memory: {peak_memory:.2f} GB")


if __name__ == "__main__":
    main()

