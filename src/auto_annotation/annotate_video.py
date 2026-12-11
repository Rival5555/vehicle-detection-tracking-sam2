
from pathlib import Path

import cv2
from ultralytics import YOLO

# Project configuration
VIDEO_PATH = Path("data/videos/traffic.mp4")
MODEL_PATH = Path("yolo26n.pt")
OUTPUT_DIR = Path("outputs/auto_annotation")
SAMPLE_FRAMES = 30
FRAME_INTERVAL = 30  # Save one frame every 30 frames (about 1 per second)

CONFIDENCE = 0.35
IMAGE_SIZE = 1280
DEVICE = 0  # NVIDIA GPU

# COCO class IDs used by the pretrained YOLO model:
# 2 = car, 3 = motorcycle, 5 = bus, 7 = truck
VEHICLE_CLASSES = [2, 3, 5, 7]


def main():
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    images_dir = OUTPUT_DIR / "images"
    labels_dir = OUTPUT_DIR / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    model = YOLO(str(MODEL_PATH))
    frame_index = 0
    saved_count = 0

    try:
        while saved_count < SAMPLE_FRAMES:
            success, frame = cap.read()
            if not success:
                break

            current_index = frame_index
            frame_index += 1

            if current_index % FRAME_INTERVAL != 0:
                continue

            result = model.predict(
                source=frame,
                conf=CONFIDENCE,
                imgsz=IMAGE_SIZE,
                device=DEVICE,
                classes=VEHICLE_CLASSES,
                verbose=False,
            )[0]

            image_name = f"frame_{current_index:06d}.jpg"
            image_path = images_dir / image_name
            label_path = labels_dir / f"frame_{current_index:06d}.txt"

            if not cv2.imwrite(str(image_path), frame):
                raise RuntimeError(f"Could not save image: {image_path}")

            height, width = frame.shape[:2]
            lines = []

            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls.item())
                    x1, y1, x2, y2 = box.xyxy[0].tolist()

                    # Convert pixel coordinates to normalized YOLO format.
                    x_center = ((x1 + x2) / 2) / width
                    y_center = ((y1 + y2) / 2) / height
                    box_width = (x2 - x1) / width
                    box_height = (y2 - y1) / height

                    lines.append(
                        f"{class_id} {x_center:.6f} {y_center:.6f} "
                        f"{box_width:.6f} {box_height:.6f}"
                    )

            label_path.write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )

            saved_count += 1
            print(
                f"Saved {saved_count}/{SAMPLE_FRAMES}: "
                f"{image_name} | {len(lines)} vehicle annotations"
            )

    finally:
        cap.release()

    print("\nAuto-annotation sample complete.")
    print(f"Images: {images_dir}")
    print(f"Labels: {labels_dir}")
    print(f"Frames saved: {saved_count}")


if __name__ == "__main__":
    main()
