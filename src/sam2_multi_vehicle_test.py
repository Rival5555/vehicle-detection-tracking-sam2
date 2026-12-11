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

OUTPUT_DIR = "outputs/sam2_multi_test"
MASK_DIR = os.path.join(OUTPUT_DIR, "masks")
os.makedirs(MASK_DIR, exist_ok=True)

image = Image.open(IMAGE_PATH).convert("RGB")
image_np = np.array(image)
height, width = image_np.shape[:2]

# Read YOLO vehicle detections
with open(LABEL_PATH) as f:
    detections = [line.split() for line in f if line.strip()]

vehicle_classes = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
vehicles = []

for row in detections:
    cls = int(row[0])

    if cls not in vehicle_classes:
        continue

    _, cx, cy, bw, bh = map(float, row)

    x1 = max(0, int((cx - bw / 2) * width))
    y1 = max(0, int((cy - bh / 2) * height))
    x2 = min(width - 1, int((cx + bw / 2) * width))
    y2 = min(height - 1, int((cy + bh / 2) * height))

    if x2 > x1 and y2 > y1:
        vehicles.append({
            "class": vehicle_classes[cls],
            "box": np.array([x1, y1, x2, y2], dtype=np.float32)
        })

print("Total vehicles:", len(vehicles))
print("Loading SAM 2.1 Tiny...")

model = build_sam2(CONFIG, CHECKPOINT, device="cuda")
predictor = SAM2ImagePredictor(model)

colors = [
    (255, 60, 60), (60, 220, 60), (60, 100, 255),
    (255, 200, 40), (220, 60, 220), (40, 220, 220),
    (255, 130, 40), (150, 100, 255)
]

overlay = image_np.copy()
results = []

print("Segmenting vehicles...")

torch.cuda.reset_peak_memory_stats()

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    predictor.set_image(image_np)

    for index, vehicle in enumerate(vehicles):
        masks, scores, _ = predictor.predict(
            box=vehicle["box"],
            multimask_output=False
        )

        mask = masks[0].astype(bool)
        color = np.array(colors[index % len(colors)], dtype=np.uint8)

        # Save individual binary mask
        mask_path = os.path.join(MASK_DIR, f"vehicle_{index + 1:02d}.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)

        # Blend this vehicle's mask into the preview
        overlay[mask] = (
            overlay[mask].astype(np.float32) * 0.5 +
            color.astype(np.float32) * 0.5
        ).astype(np.uint8)

        results.append({
            "index": index + 1,
            "class": vehicle["class"],
            "score": float(scores[0]),
            "pixels": int(mask.sum()),
            "box": vehicle["box"]
        })

        print(
            f"{index + 1:02d}/{len(vehicles)} "
            f"{vehicle['class']}: "
            f"score={float(scores[0]):.3f}, "
            f"pixels={int(mask.sum())}"
        )

# Draw bounding boxes after blending masks
preview = Image.fromarray(overlay)
draw = ImageDraw.Draw(preview)

for index, result in enumerate(results):
    box = result["box"].astype(int)
    color = colors[index % len(colors)]
    draw.rectangle(tuple(box.tolist()), outline=color, width=4)
    draw.text((box[0], max(0, box[1] - 22)), str(index + 1), fill=color)

preview.save(os.path.join(OUTPUT_DIR, "multi_vehicle_segmentation.jpg"), quality=95)

print("\nSEGMENTATION COMPLETE")
print("Vehicles segmented:", len(results))
print("Average score:", round(np.mean([r["score"] for r in results]), 4))
print("Peak GPU memory:", round(torch.cuda.max_memory_allocated() / 1024**3, 2), "GB")
print("Preview:", OUTPUT_DIR + "/multi_vehicle_segmentation.jpg")
print("Individual masks:", MASK_DIR)
