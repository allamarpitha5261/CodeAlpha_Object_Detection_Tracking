from __future__ import annotations

import argparse

import cv2
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time YOLO object detection and ByteTrack tracking")
    parser.add_argument("--source", default="0", help="Webcam index (0) or path to a video file")
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics YOLO model, e.g. yolo11n.pt")
    parser.add_argument("--confidence", type=float, default=0.35, help="Detection confidence threshold (0-1)")
    args = parser.parse_args()

    source: int | str = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    model = YOLO(args.model)
    print("Live tracking started. Press Q in the video window to stop.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=args.confidence,
                verbose=False,
            )[0]
            annotated = result.plot()
            cv2.imshow("TrackVision | YOLO + ByteTrack", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

