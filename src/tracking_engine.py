import cv2
import time
from ultralytics import YOLO


# =========================
# Configuration
# =========================

VIDEO_PATH = "data/videos/traffic.mp4"
OUTPUT_PATH = "outputs/tracked_traffic.mp4"

MODEL_PATH = "yolo26n.pt"

# COCO vehicle classes
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck
VEHICLE_CLASSES = [2, 3, 5, 7]

CONFIDENCE = 0.35
IMAGE_SIZE = 1280
DEVICE = 0


# =========================
# Load model
# =========================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("Model loaded.")
print("Starting traffic tracking...")


# =========================
# Open video
# =========================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")


width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
input_fps = cap.get(cv2.CAP_PROP_FPS)

print(f"Video resolution: {width}x{height}")
print(f"Input FPS: {input_fps}")


# =========================
# Output video
# =========================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    input_fps,
    (width, height)
)


# =========================
# Tracking
# =========================

frame_count = 0
start_time = time.time()

for result in model.track(
    source=VIDEO_PATH,
    stream=True,
    tracker="bytetrack.yaml",
    persist=True,
    conf=CONFIDENCE,
    imgsz=IMAGE_SIZE,
    classes=VEHICLE_CLASSES,
    device=DEVICE,
    verbose=False
):

    frame_count += 1

    frame = result.orig_img.copy()

    # ---------------------------------
    # Get tracking information
    # ---------------------------------

    boxes = result.boxes

    if boxes is not None and boxes.id is not None:

        track_ids = boxes.id.int().cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        coordinates = boxes.xyxy.int().cpu().tolist()

        for track_id, class_id, confidence, box in zip(
            track_ids,
            class_ids,
            confidences,
            coordinates
        ):

            x1, y1, x2, y2 = box

            class_name = model.names[class_id]

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            # Tracking label
            label = f"{class_name} | ID {track_id}"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    # ---------------------------------
    # Calculate processing FPS
    # ---------------------------------

    elapsed = time.time() - start_time
    processing_fps = frame_count / elapsed if elapsed > 0 else 0

    cv2.putText(
        frame,
        f"Processing FPS: {processing_fps:.1f}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 255),
        3
    )

    # ---------------------------------
    # Save frame
    # ---------------------------------

    out.write(frame)

    # ---------------------------------
    # Progress
    # ---------------------------------

    if frame_count % 30 == 0:
        print(
            f"Processed {frame_count} frames | "
            f"Processing FPS: {processing_fps:.1f}"
        )


# =========================
# Cleanup
# =========================

cap.release()
out.release()

total_time = time.time() - start_time

print()
print("===================================")
print("Tracking completed")
print("===================================")
print(f"Frames processed: {frame_count}")
print(f"Processing time: {total_time:.2f} seconds")
print(f"Average FPS: {frame_count / total_time:.2f}")
print(f"Output: {OUTPUT_PATH}")