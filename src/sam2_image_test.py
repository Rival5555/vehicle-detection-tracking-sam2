import os
import numpy as np
import torch
from PIL import Image, ImageDraw

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

IMAGE_PATH = "outputs/auto_annotation/images/frame_000150.jpg"
LABEL_PATH = "outputs/auto_annotation/labels/frame_000150.txt"
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
CHECKPOINT = "checkpoints/sam2.1_hiera_tiny.pt"
OUTPUT_DIR = "outputs/sam2_test"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Read image
image = Image.open(IMAGE_PATH).convert("RGB")
image_np = np.array(image)
height, width = image_np.shape[:2]

# Read the first car detection from YOLO annotations
with open(LABEL_PATH, "r") as f:
    detections = [line.split() for line in f if line.strip()]

car = next((row for row in detections if int(row[0]) == 2), None)

if car is None:
    raise RuntimeError("No car detection found in the annotation file.")

_, cx, cy, bw, bh = map(float, car)

# Convert normalized YOLO coordinates to pixel coordinates
x1 = max(0, int((cx - bw / 2) * width))
y1 = max(0, int((cy - bh / 2) * height))
x2 = min(width - 1, int((cx + bw / 2) * width))
y2 = min(height - 1, int((cy + bh / 2) * height))

box = np.array([x1, y1, x2, y2], dtype=np.float32)

print("Image:", width, "x", height)
print("YOLO box:", box.tolist())
print("Loading SAM 2.1 Tiny...")

device = "cuda"
model = build_sam2(CONFIG, CHECKPOINT, device=device)
predictor = SAM2ImagePredictor(model)

print("Running segmentation...")

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    predictor.set_image(image_np)
    masks, scores, logits = predictor.predict(
        box=box,
        multimask_output=False
    )

mask = masks[0].astype(bool)

# Save binary segmentation mask
mask_image = Image.fromarray((mask * 255).astype(np.uint8))
mask_image.save(os.path.join(OUTPUT_DIR, "car_mask.png"))

# Create a separate red-overlay preview
overlay = image_np.copy()
red = np.array([255, 0, 0], dtype=np.uint8)
overlay[mask] = (
    overlay[mask].astype(np.float32) * 0.5 +
    red.astype(np.float32) * 0.5
).astype(np.uint8)

preview = Image.fromarray(overlay)
draw = ImageDraw.Draw(preview)
draw.rectangle((x1, y1, x2, y2), outline="lime", width=5)
preview.save(os.path.join(OUTPUT_DIR, "car_segmentation.jpg"), quality=95)

print("Segmentation SUCCESS")
print("Score:", float(scores[0]))
print("Mask pixels:", int(mask.sum()))
print("Saved:", OUTPUT_DIR + "/car_mask.png")
print("Saved:", OUTPUT_DIR + "/car_segmentation.jpg")
print("GPU memory allocated:", round(torch.cuda.max_memory_allocated() / 1024**3, 2), "GB")
