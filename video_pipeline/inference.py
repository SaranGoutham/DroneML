"""Process a recorded video sequentially using a detector and ByteTrack."""
import csv
import json
import math
import time
from pathlib import Path

from .model import new_output


def track(args):
    import cv2
    from ultralytics import YOLO

    if not Path(args.weights).is_file() or not Path(args.video).is_file():
        raise ValueError("--weights and --video must point to existing files")
    if not 0 < args.conf <= 1:
        raise ValueError("--conf must be between 0 and 1")
    tracker = getattr(args, "tracker", "bytetrack") + ".yaml"
    model = YOLO(args.weights)
    if model.task != "detect":
        raise ValueError("Tracking requires detection weights, not the crop-classification model")
    output = new_output(args.output)
    cap = cv2.VideoCapture(str(args.video))
    writer = None
    frames, total_seconds, stopped = 0, 0.0, False
    fields = ["frame_index", "timestamp_seconds", "track_id", "class_id", "class_name",
              "confidence", "x1", "y1", "x2", "y2"]
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS; transcode to constant frame rate first")
        with (output / "detections.csv").open("w", newline="", encoding="utf-8") as handle:
            log = csv.DictWriter(handle, fieldnames=fields)
            log.writeheader()
            while True:
                started = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                result = model.track(frame, persist=True, tracker=tracker,
                                     conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                                     device=args.device, verbose=False)[0]
                canvas = frame.copy()
                for box in result.boxes:
                    cls = int(box.cls.item())
                    score = float(box.conf.item())
                    track_id = int(box.id.item()) if box.id is not None else None
                    coords = [float(x) for x in box.xyxy[0].tolist()]
                    log.writerow(dict(zip(fields, [frames, round(frames / fps, 6), track_id,
                                                    cls, model.names[cls], score, *coords])))
                    x1, y1, x2, y2 = map(round, coords)
                    label = f"suspected {model.names[cls]} | ID {track_id if track_id is not None else '?'} | {score:.2f}"
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 255), 2)
                    cv2.putText(canvas, label, (x1, max(18, y1 - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 200, 255), 1)
                elapsed = time.perf_counter() - started
                total_seconds += elapsed
                frames += 1
                cv2.putText(canvas, f"Frame {frames} | Processing {1/max(elapsed, 1e-9):.1f} FPS | Predictions, not verification",
                            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
                if not args.no_save_video:
                    if writer is None:
                        h, w = canvas.shape[:2]
                        writer = cv2.VideoWriter(str(output / "annotated.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                        if not writer.isOpened():
                            raise OSError("Cannot create output video (mp4v codec)")
                    writer.write(canvas)
                if args.show:
                    cv2.imshow("Thermal video - Q to stop", canvas)
                    delay = max(1, round((1 / fps - (time.perf_counter() - started)) * 1000)) if args.realtime else 1
                    if cv2.waitKey(delay) & 0xFF == ord("q") or cv2.getWindowProperty("Thermal video - Q to stop", cv2.WND_PROP_VISIBLE) < 1:
                        stopped = True
                        break
        if frames == 0:
            raise ValueError("No video frames were decoded")
        summary = {"frames_processed": frames, "source_fps": fps,
                   "mean_decode_detect_draw_fps": frames / max(total_seconds, 1e-9),
                   "stopped_by_user": stopped, "tracker": tracker,
                   "weights": str(Path(args.weights).resolve()), "classes": model.names,
                   "source": str(Path(args.video).resolve()), "confidence_threshold": args.conf,
                   "accuracy": None, "note": "Unlabelled-video predictions do not establish accuracy. IDs are local to this run."}
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Processed {frames} frames. Outputs: {output}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
