
from pathlib import Path
import csv
from collections import defaultdict

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "yolo26n.pt"
FRAMES_DIR = ROOT / "outputs/sam2_video_test/frames"

OUTPUT_DIR = ROOT / "outputs/tracking_validation"

CLASSES = [2, 3, 5, 7]
CONFIDENCE = 0.15
IMAGE_SIZE = 1280


def main():

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT_DIR}"
        )

    frames = sorted(FRAMES_DIR.glob("*.jpg"))

    if not frames:
        raise FileNotFoundError("No input frames found.")

    OUTPUT_DIR.mkdir(parents=True)

    model = YOLO(str(MODEL_PATH))

    track_history = defaultdict(set)
    frame_counts = []

    csv_path = OUTPUT_DIR / "tracking_log.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "frame",
            "track_id",
            "class_id",
            "confidence",
            "x1", "y1", "x2", "y2"
        ])

        for frame_number, frame_path in enumerate(frames, 1):

            result = model.track(
                str(frame_path),
                persist=True,
                tracker="bytetrack.yaml",
                classes=CLASSES,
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

                ids = boxes.id.int().cpu().tolist()
                classes = boxes.cls.int().cpu().tolist()
                confidences = boxes.conf.cpu().tolist()
                coordinates = boxes.xyxy.cpu().tolist()

                count = len(ids)

                for track_id, class_id, confidence, box in zip(
                    ids, classes, confidences, coordinates
                ):

                    track_history[track_id].add(frame_number)

                    writer.writerow([
                        frame_path.name,
                        track_id,
                        class_id,
                        round(confidence, 4),
                        *[round(value, 2) for value in box]
                    ])

            frame_counts.append(count)

            print(
                f"Frame {frame_number}/{len(frames)} | "
                f"Vehicles: {count}"
            )

    print("\n========== TRACKING AUDIT ==========")

    print(f"Frames analysed: {len(frames)}")
    print(f"Total unique track IDs: {len(track_history)}")
    print(f"Average vehicles per frame: {sum(frame_counts) / len(frame_counts):.1f}")

    persistent = sum(
        1 for seen in track_history.values()
        if len(seen) >= 5
    )

    print(f"IDs appearing in 5+ frames: {persistent}")

    print("\nTrack ID persistence:")

    for track_id, seen in sorted(track_history.items()):
        print(
            f"ID {track_id}: "
            f"{len(seen)} frames"
        )

    print(f"\nCSV saved: {csv_path}")
    print("TRACKING AUDIT COMPLETE")


if __name__ == "__main__":
    main()
