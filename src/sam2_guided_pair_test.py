import os
import numpy as np
import torch
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

IMAGE_PATH = "outputs/auto_annotation/images/frame_000150.jpg"
LABEL_PATH = "outputs/auto_annotation/labels/frame_000150.txt"
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
CHECKPOINT = "checkpoints/sam2.1_hiera_tiny.pt"

OUT = "outputs/sam2_multi_test/guided"
os.makedirs(OUT, exist_ok=True)

image = np.array(Image.open(IMAGE_PATH).convert("RGB"))
height, width = image.shape[:2]

with open(LABEL_PATH) as f:
    rows = [line.split() for line in f if line.strip()]

def get_vehicle_box(index):
    row = rows[index - 1]
    _, cx, cy, bw, bh = map(float, row)

    x1 = max(0, (cx - bw / 2) * width)
    y1 = max(0, (cy - bh / 2) * height)
    x2 = min(width - 1, (cx + bw / 2) * width)
    y2 = min(height - 1, (cy + bh / 2) * height)

    return np.array([x1, y1, x2, y2], dtype=np.float32)

box20 = get_vehicle_box(20)
box22 = get_vehicle_box(22)

center20 = (box20[:2] + box20[2:]) / 2
center22 = (box22[:2] + box22[2:]) / 2

print("Loading SAM 2.1 Tiny...")

model = build_sam2(CONFIG, CHECKPOINT, device="cuda")
predictor = SAM2ImagePredictor(model)

print("Encoding image...")
predictor.set_image(image)

results = {}

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):

    # Vehicle 20: positive point on 20, negative on 22
    mask20, score20, _ = predictor.predict(
        box=box20,
        point_coords=np.array([center20, center22]),
        point_labels=np.array([1, 0]),
        multimask_output=False
    )

    # Vehicle 22: positive point on 22, negative on 20
    mask22, score22, _ = predictor.predict(
        box=box22,
        point_coords=np.array([center22, center20]),
        point_labels=np.array([1, 0]),
        multimask_output=False
    )

results[20] = mask20[0].astype(bool)
results[22] = mask22[0].astype(bool)

for index, mask in results.items():
    Image.fromarray((mask * 255).astype(np.uint8)).save(
        f"{OUT}/vehicle_{index}_guided.png"
    )

overlap = results[20] & results[22]

print("\nGUIDED SEGMENTATION RESULTS")
print("Vehicle 20 score:", float(score20[0]))
print("Vehicle 22 score:", float(score22[0]))
print("Vehicle 20 pixels:", int(results[20].sum()))
print("Vehicle 22 pixels:", int(results[22].sum()))
print("Overlapping pixels:", int(overlap.sum()))

# Create original-image comparison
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

Image.fromarray(crop).save(f"{OUT}/guided_comparison.png")

print("Saved:", OUT + "/guided_comparison.png")
print("Peak GPU memory:",
      round(torch.cuda.max_memory_allocated() / 1024**3, 2), "GB")
