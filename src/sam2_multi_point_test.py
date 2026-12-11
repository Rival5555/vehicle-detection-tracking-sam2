import os
import numpy as np
import torch
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

IMAGE = "outputs/auto_annotation/images/frame_000150.jpg"
LABELS = "outputs/auto_annotation/labels/frame_000150.txt"
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
CHECKPOINT = "checkpoints/sam2.1_hiera_tiny.pt"

OUT = "outputs/sam2_multi_test/multi_point"
os.makedirs(OUT, exist_ok=True)

image = np.array(Image.open(IMAGE).convert("RGB"))
height, width = image.shape[:2]

with open(LABELS) as f:
    rows = [line.split() for line in f if line.strip()]

def get_box(index):
    _, cx, cy, bw, bh = map(float, rows[index - 1])

    return np.array([
        (cx - bw / 2) * width,
        (cy - bh / 2) * height,
        (cx + bw / 2) * width,
        (cy + bh / 2) * height
    ], dtype=np.float32)

def get_points(box):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    bh = y2 - y1

    # Two points inside the vehicle box
    return np.array([
        [cx, cy],
        [cx, cy + 0.15 * bh]
    ], dtype=np.float32)

box20 = get_box(20)
box22 = get_box(22)

points20 = get_points(box20)
points22 = get_points(box22)

print("Loading SAM 2.1 Tiny...")

model = build_sam2(CONFIG, CHECKPOINT, device="cuda")
predictor = SAM2ImagePredictor(model)

predictor.set_image(image)

results = {}

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):

    # Vehicle 20: positive points on 20, negative points on 22
    mask20, score20, _ = predictor.predict(
        box=box20,
        point_coords=np.vstack([points20, points22]),
        point_labels=np.array([1, 1, 0, 0]),
        multimask_output=False
    )

    # Vehicle 22: positive points on 22, negative points on 20
    mask22, score22, _ = predictor.predict(
        box=box22,
        point_coords=np.vstack([points22, points20]),
        point_labels=np.array([1, 1, 0, 0]),
        multimask_output=False
    )

results[20] = mask20[0].astype(bool)
results[22] = mask22[0].astype(bool)

for index, mask in results.items():
    Image.fromarray(mask.astype(np.uint8) * 255).save(
        f"{OUT}/vehicle_{index}.png"
    )

overlap = results[20] & results[22]

print("\nMULTI-POINT RESULTS")
print("Vehicle 20 score:", float(score20[0]))
print("Vehicle 22 score:", float(score22[0]))
print("Vehicle 20 pixels:", int(results[20].sum()))
print("Vehicle 22 pixels:", int(results[22].sum()))
print("Overlapping pixels:", int(overlap.sum()))

# Crop around both masks
combined = results[20] | results[22]
ys, xs = np.where(combined)

pad = 120
x1 = max(0, xs.min() - pad)
x2 = min(width, xs.max() + pad)
y1 = max(0, ys.min() - pad)
y2 = min(height, ys.max() + pad)

crop = image[y1:y2, x1:x2].copy()

m20 = results[20][y1:y2, x1:x2]
m22 = results[22][y1:y2, x1:x2]
both = m20 & m22

crop[m20] = (
    crop[m20].astype(np.float32) * 0.5 +
    np.array([255, 50, 50]) * 0.5
).astype(np.uint8)

crop[m22] = (
    crop[m22].astype(np.float32) * 0.5 +
    np.array([50, 100, 255]) * 0.5
).astype(np.uint8)

crop[both] = [255, 255, 0]

Image.fromarray(crop).save(f"{OUT}/comparison.jpg")

print("Saved:", f"{OUT}/comparison.jpg")
print("Peak GPU memory:",
      round(torch.cuda.max_memory_allocated() / 1024**3, 2), "GB")
