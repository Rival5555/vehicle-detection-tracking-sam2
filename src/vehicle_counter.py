
from pathlib import Path
from collections import defaultdict

import cv2
import torch
from ultralytics import YOLO


# Project paths
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "yolo26n.pt"
VIDEO_PATH = ROOT / "data" / "videos" / "traffic.mp4"
OUTPUT_PATH = ROOT / "outputs" / "counting_traffic_v2.mp4"

# Detection settings
VEHICLE_CLASSES = [2, 3, 5, 7]
CLASS_NAMES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

CONFIDENCE = 0.15
IOU_THRESHOLD = 0.50
IMAGE_SIZE = 1280

# Horizontal counting line: 55% down the frame
LINE_POSITION = 0.55


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    # Never overwrite an existing output.
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Choose another output filename before running."
        )

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Loading YOLO model on: {device}")

    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    line_y = int(height * LINE_POSITION)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video.")

    # Track history and count each tracked ID only once.
    previous_positions = {}
    counted_ids = set()
    counts = defaultdict(int)
    direction_counts = defaultdict(int)

    frame_number = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_number += 1

            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=VEHICLE_CLASSES,
                conf=CONFIDENCE,
                iou=IOU_THRESHOLD,
                imgsz=IMAGE_SIZE,
                device=device,
                verbose=False,
            )[0]

            # Draw the counting line.
            cv2.line(
                frame, (0, line_y), (width, line_y),
                (0, 255, 255), 3
            )

            boxes = result.boxes

            if boxes is not None and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.int().cpu().tolist()
                classes = boxes.cls.int().cpu().tolist()

                for box, track_id, class_id in zip(
                    xyxy, ids, classes
                ):
                    x1, y1, x2, y2 = map(int, box)
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2

                    # Detect a crossing in either direction.
                    if track_id in previous_positions:
                        old_x, old_y = previous_positions[track_id]

                        crossed_down = (
                            old_y < line_y <= center_y
                        )
                        crossed_up = (
                            old_y > line_y >= center_y
                        )

                        if (
                            track_id not in counted_ids
                            and (crossed_down or crossed_up)
                        ):
                            counted_ids.add(track_id)
                            counts[class_id] += 1

                            direction = (
                                "down" if crossed_down else "up"
                            )
                            direction_counts[direction] += 1

                    previous_positions[track_id] = (
                        center_x, center_y
                    )

                    name = CLASS_NAMES.get(
                        class_id, str(class_id)
                    )

                    cv2.rectangle(
                        frame, (x1, y1), (x2, y2),
                        (0, 255, 0), 2
                    )
                    cv2.putText(
                        frame,
                        f"{name} ID:{track_id}",
                        (x1, max(25, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2
                    )

            # Display cumulative crossing counts.
            total = sum(counts.values())
            lines = [
                f"Total: {total}",
                f"Cars: {counts[2]}",
                f"Motorcycles: {counts[3]}",
                f"Buses: {counts[5]}",
                f"Trucks: {counts[7]}",
                f"Crossings down: {direction_counts['down']}",
                f"Crossings up: {direction_counts['up']}",
            ]

            for index, label in enumerate(lines):
                cv2.putText(
                    frame, label, (30, 45 + index * 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 255), 2
                )

            writer.write(frame)

            if frame_number % 100 == 0:
                print(
                    f"Processed {frame_number}/{total_frames} "
                    f"frames | Counts: {dict(counts)}"
                )

    finally:
        cap.release()
        writer.release()

    print("\nCounting finished.")
    print(f"Cars: {counts[2]}")
    print(f"Motorcycles: {counts[3]}")
    print(f"Buses: {counts[5]}")
    print(f"Trucks: {counts[7]}")
    print(f"Total: {sum(counts.values())}")
    print(f"Crossings down: {direction_counts['down']}")
    print(f"Crossings up: {direction_counts['up']}")
    print(f"Output saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
