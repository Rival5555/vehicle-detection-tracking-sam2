
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image
from ultralytics import YOLO
from sam2.build_sam import build_sam2_video_predictor


# ==================================================
# PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "yolo26n.pt"
FRAMES_DIR = ROOT / "outputs/sam2_video_test/frames"

CHECKPOINT = ROOT / "checkpoints/sam2.1_hiera_tiny.pt"

CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"

OUTPUT_DIR = ROOT / "outputs/temporal_yolo_bytetrack_sam2_v1"


# ==================================================
# SETTINGS
# ==================================================

VEHICLE_CLASSES = [2, 3, 5, 7]

CONFIDENCE = 0.15
IMAGE_SIZE = 1280


# ==================================================
# UTILITIES
# ==================================================

def get_color(track_id):

    return np.array([
        (track_id * 37) % 255,
        (track_id * 67) % 255,
        (track_id * 97) % 255
    ], dtype=np.uint8)


def main():

    # Safety checks

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT_DIR}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    frames = sorted(FRAMES_DIR.glob("*.jpg"))

    if not frames:
        raise FileNotFoundError("No video frames found.")

    OUTPUT_DIR.mkdir(parents=True)

    # ==================================================
    # STAGE 1: YOLO + BYTETRACK
    # ==================================================

    print("\nLoading YOLO26...")

    model = YOLO(str(MODEL_PATH))

    first_frame_boxes = {}
    detection_counts = []

    print("\nRunning YOLO + ByteTrack...\n")

    for frame_number, frame_path in enumerate(frames):

        result = model.track(
            str(frame_path),
            persist=True,
            tracker="bytetrack.yaml",
            classes=VEHICLE_CLASSES,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device=0,
            verbose=False
        )[0]

        boxes = result.boxes
        count = 0

        if (
            boxes is not None
            and boxes.id is not None
            and len(boxes) > 0
        ):

            xyxy = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.int().cpu().tolist()

            count = len(track_ids)

            # Use first-frame detections as SAM2 prompts.

            if frame_number == 0:

                for box, track_id in zip(xyxy, track_ids):

                    first_frame_boxes[int(track_id)] = (
                        box.astype(np.float32)
                    )

        detection_counts.append(count)

        print(
            f"Frame {frame_number + 1}/{len(frames)} | "
            f"Detected: {count}"
        )

    if not first_frame_boxes:
        raise RuntimeError(
            "No tracked vehicles detected in the first frame."
        )

    print("\nYOLO + ByteTrack completed.")

    print(
        f"Initial SAM2 objects: {len(first_frame_boxes)}"
    )

    # ==================================================
    # STAGE 2: LOAD SAM2 VIDEO PREDICTOR
    # ==================================================

    print("\nLoading SAM2.1 Tiny Video Predictor...")

    predictor = build_sam2_video_predictor(
        CONFIG,
        str(CHECKPOINT),
        device="cuda"
    )

    torch.cuda.reset_peak_memory_stats()

    # ==================================================
    # STAGE 3: INITIALIZE VIDEO STATE
    # ==================================================

    print("\nInitializing SAM2 video state...")

    first_image = np.array(
        Image.open(frames[0]).convert("RGB")
    )

    height, width = first_image.shape[:2]

    with torch.inference_mode(), torch.autocast(
        "cuda",
        dtype=torch.float16
    ):

        state = predictor.init_state(
            video_path=str(FRAMES_DIR),
            offload_video_to_cpu=True
        )

        # Add all first-frame vehicle prompts.

        for track_id, box in first_frame_boxes.items():

            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=track_id,
                box=box
            )

            print(f"Initialized vehicle ID: {track_id}")

        # ==================================================
        # STAGE 4: TEMPORAL MASK PROPAGATION
        # ==================================================

        print("\nStarting temporal mask propagation...\n")

        processed_frames = 0

        for frame_idx, obj_ids, masks in (
            predictor.propagate_in_video(state)
        ):

            frame_path = frames[frame_idx]

            frame = np.array(
                Image.open(frame_path).convert("RGB")
            )

            overlay = frame.copy()

            for i, obj_id in enumerate(obj_ids):

                mask = masks[i]

                mask = (
                    mask.squeeze()
                    .detach()
                    .cpu()
                    .numpy() > 0
                )

                if mask.shape != (height, width):

                    mask = cv2.resize(
                        mask.astype(np.uint8),
                        (width, height),
                        interpolation=cv2.INTER_NEAREST
                    ).astype(bool)

                color = get_color(int(obj_id))

                overlay[mask] = (
                    overlay[mask].astype(np.float32) * 0.5
                    + color.astype(np.float32) * 0.5
                ).astype(np.uint8)

            # Add frame information.

            cv2.putText(
                overlay,
                f"Frame: {frame_idx + 1} | "
                f"Tracked masks: {len(obj_ids)}",
                (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 0),
                3
            )

            output_path = (
                OUTPUT_DIR / f"{frame_idx + 1:05d}.jpg"
            )

            Image.fromarray(overlay).save(
                output_path,
                quality=90
            )

            processed_frames += 1

            print(
                f"Frame {frame_idx + 1}/{len(frames)} | "
                f"Temporal masks: {len(obj_ids)}"
            )

    # ==================================================
    # STAGE 5: RESULTS
    # ==================================================

    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )

    print("\n" + "=" * 55)
    print("TEMPORAL VEHICLE SEGMENTATION COMPLETE")
    print("=" * 55)

    print(f"Input frames: {len(frames)}")
    print(f"Processed frames: {processed_frames}")

    print(
        f"Initial vehicle prompts: {len(first_frame_boxes)}"
    )

    print(f"Output directory: {OUTPUT_DIR}")

    print(f"Peak GPU memory: {peak_memory:.2f} GB")


if __name__ == "__main__":
    main()

