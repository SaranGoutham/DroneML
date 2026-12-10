"""Run from the repository root: python -m video_pipeline --help."""
import argparse
import json
from pathlib import Path


def class_arguments(command):
    group = command.add_mutually_exclusive_group()
    group.add_argument("--names", nargs="+", help="Ordered class names; default: mine")
    group.add_argument("--classes", help="JSON list of ordered class names, shared across recordings")


def parser():
    root = argparse.ArgumentParser(description="Thermal video detector workflow (YOLO + ByteTrack)")
    commands = root.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="Sample full frames; never infer labels")
    extract.add_argument("--video", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--group", required=True, help="Shared identity for related recordings/targets")
    extract.add_argument("--split", choices=["train", "val", "test"], required=True)
    extract.add_argument("--every-seconds", type=float, default=1.0)
    for name in ("annotate", "review"):
        sub = commands.add_parser(name)
        sub.add_argument("--manifest", required=True)
        class_arguments(sub)
        if name == "annotate":
            sub.add_argument("--revisit", action="store_true")
        else:
            sub.add_argument("--confirm-reviewed", action="store_true", required=True,
                             help="Confirm all non-excluded images and labels were manually reviewed")
    prepare = commands.add_parser("prepare", help="Validate labels and build a grouped YOLO dataset")
    prepare.add_argument("--manifests", nargs="+", required=True)
    class_arguments(prepare)
    prepare.add_argument("--output", required=True)
    importer = commands.add_parser("import-frames", help="Import labelled full frames from YOLO or Pascal VOC")
    importer.add_argument("--images", required=True, help="Flat directory of original full frames")
    importer.add_argument("--labels", required=True, help="Flat directory of matching annotations")
    importer.add_argument("--format", choices=["yolo", "voc"], required=True)
    importer.add_argument("--source-classes", help="Required for YOLO: JSON list in the original class-ID order")
    importer.add_argument("--class-map", help="Optional JSON source-name to target-name mapping")
    importer.add_argument("--source-id", required=True, help="Stable ID of the original recording")
    importer.add_argument("--group", required=True, help="Related flight/target group; never split across datasets")
    importer.add_argument("--split", choices=["train", "val", "test"], required=True)
    importer.add_argument("--output", required=True)
    class_arguments(importer)
    audit = commands.add_parser("audit", help="Check prepared dataset and report per-class readiness")
    audit.add_argument("--dataset", required=True)
    audit.add_argument("--report", help="Optional new JSON report path")
    bundle = commands.add_parser("bundle", help="Package code and a ready dataset for Kaggle")
    bundle.add_argument("--dataset", required=True)
    bundle.add_argument("--output", required=True, help="New .zip file")
    train = commands.add_parser("train", help="Train on prepared data; validation only, no test evaluation")
    train.add_argument("--model", default="yolo11n.pt", help="Detection architecture/weights; downloaded if needed")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--batch", type=int, default=8)
    train.add_argument("--patience", type=int, default=10)
    train.add_argument("--seed", type=int, default=42)
    evaluate = commands.add_parser("evaluate", help="Evaluate labelled validation/test data")
    evaluate.add_argument("--weights", required=True)
    evaluate.add_argument("--split", choices=["val", "test"], default="val")
    track = commands.add_parser("track", help="Video-file inference with persistent ByteTrack IDs")
    track.add_argument("--weights", required=True)
    track.add_argument("--video", required=True)
    track.add_argument("--tracker", choices=["bytetrack", "botsort"], default="bytetrack")
    track.add_argument("--conf", type=float, default=0.1, help="Detector threshold; retain low-score boxes for ByteTrack")
    track.add_argument("--iou", type=float, default=0.7)
    track.add_argument("--show", action="store_true", help="Open desktop preview (not available in Kaggle)")
    track.add_argument("--realtime", action="store_true", help="Pace desktop preview to source FPS when possible")
    track.add_argument("--no-save-video", action="store_true")
    for sub in (train, evaluate, track):
        sub.add_argument("--output", required=True, help="A new output directory (existing output is never overwritten)")
        sub.add_argument("--imgsz", type=int, default=640)
        sub.add_argument("--device", default="cpu", help="cpu or GPU index such as 0")
    for sub in (train, evaluate):
        sub.add_argument("--dataset", required=True, help="Prepared dataset root containing data.yaml and provenance.csv")
        sub.add_argument("--workers", type=int, default=2)
    return root


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        if hasattr(args, "classes"):
            args.names = json.loads(Path(args.classes).read_text(encoding="utf-8-sig")) if args.classes else (args.names or ["mine"])
            if (not isinstance(args.names, list) or not args.names
                    or any(not isinstance(n, str) or not n.strip() for n in args.names)
                    or len(set(args.names)) != len(args.names)):
                raise ValueError("Classes must be a JSON list of unique nonempty strings")
        if args.command in ("extract", "review", "prepare"):
            from . import data
            getattr(data, args.command)(args)
        elif args.command == "annotate":
            from .annotate import annotate
            annotate(args)
        elif args.command in ("train", "evaluate"):
            from . import model
            getattr(model, args.command)(args)
        elif args.command == "import-frames":
            from .importing import import_frames
            import_frames(args)
        elif args.command in ("audit", "bundle"):
            from . import workflow
            getattr(workflow, args.command)(args)
        else:
            from .inference import track
            track(args)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        cli.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
