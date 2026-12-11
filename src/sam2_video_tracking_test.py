import os
import cv2
import torch
import numpy as np
from pathlib import Path
from PIL import Image

from sam2.build_sam import build_sam2_video_predictor

FRAMES_DIR = "outputs/sam2_video_test/frames"
LABEL_PATH = "outputs/auto_annotation/labels/frame_000150.txt"
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
CHECKPOINT = "checkpoints/sam2.1_hiera_tiny.pt"

OUTPUT_DIR = Path("outputs/sam2_video_test/results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Frame 3 is approximately timestamp 5.0 seconds.
START_FRAME = 2

# Load YOLO annotations
with open(LABEL_PATH) as f:
    rows = [line.split() for line in f if line.strip()]

def get_box(index, width, height):
    _, cx, cy, bw, bh = map(float, rows[index - 1])

    return np.array([
        (cx - bw / 2) * width,
        (cy - bh / 2) * height,
        (cx + bw / 2) * width,
        (cy + bh / 2) * height
    ], dtype=np.float32)

frame_path = Path(FRAMES_DIR) / "00003.jpg"
image = np.array(Image.open(frame_path).convert("RGB"))
height, width = image.shape[:2]

boxes = {
    20: get_box(20, width, height),
    22: get_box(22, width, height)
}

print("Loading SAM 2.1 Video Predictor...")

predictor = build_sam2_video_predictor(
    CONFIG,
    CHECKPOINT,
    device="cuda"
)

print("Initializing video frames...")

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    state = predictor.init_state(video_path=FRAMES_DIR)

    # Add two vehicle prompts
    for obj_id, box in boxes.items():
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=START_FRAME,
            obj_id=obj_id,
            box=box
        )
        print(f"Vehicle {obj_id}: prompt added")

    print("Propagating masks...")

    for frame_idx, obj_ids, masks in predictor.propagate_in_video(state):
        frame_file = Path(FRAMES_DIR) / f"{frame_idx + 1:05d}.jpg"
        frame = np.array(Image.open(frame_file).convert("RGB"))

        overlay = frame.copy()

        colors = {
            20: np.array([255, 60, 60]),
            22: np.array([60, 100, 255])
        }

        for i, obj_id in enumerate(obj_ids):
            mask = masks[i]
            if mask.ndim == 3:
                mask = mask[0]

            mask = mask.detach().cpu().numpy() > 0

            if mask.shape != (height, width):
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST
                ).astype(bool)

            overlay[mask] = (
                overlay[mask] * 0.5 +
                colors[int(obj_id)] * 0.5
            ).astype(np.uint8)

        output_path = OUTPUT_DIR / f"{frame_idx + 1:05d}.jpg"
        Image.fromarray(overlay).save(output_path, quality=90)

        print(f"Processed frame {frame_idx + 1}/10")

print("\nVIDEO SEGMENTATION COMPLETE")
print("Results:", OUTPUT_DIR)
print("Peak GPU memory:",
      round(torch.cuda.max_memory_allocated() / 1024**3, 2), "GB")
