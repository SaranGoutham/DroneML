"""Ultralytics detector operations, kept separate from the notebook models."""
import json
import hashlib
from pathlib import Path

from .data import SPLITS, parse_label, read_manifest


def runtime_dataset(dataset, output=None):
    """Relocate a prepared dataset safely when uploading Windows data to Kaggle."""
    import cv2
    import yaml

    root = Path(dataset).resolve()
    config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    names = config.get("names")
    if isinstance(names, dict):
        if set(names) != set(range(len(names))):
            raise ValueError("Class IDs must start at zero and be contiguous")
        names = [names[i] for i in range(len(names))]
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError("Invalid class names in data.yaml")
    rows = read_manifest(root / "provenance.csv")
    groups, counts, expected, hashes = {}, {s: [0, 0] for s in SPLITS}, set(), set()
    for row in rows:
        split = row["split"]
        if split not in SPLITS or row["status"] != "reviewed":
            raise ValueError("Dataset provenance includes an invalid or unreviewed entry")
        for kind in ("group", "source"):
            if not row[kind].strip():
                raise ValueError(f"Empty provenance {kind}")
            key = (kind, row[kind])
            if key in groups and groups[key] != split:
                raise ValueError(f"Dataset split leakage: {key}")
            groups[key] = split
        image = (root / row["image"]).resolve()
        if image.parent != root / "images" / split or not image.is_file():
            raise ValueError(f"Invalid prepared image path: {image}")
        if image in expected or cv2.imread(str(image)) is None:
            raise ValueError(f"Duplicate or unreadable image: {image}")
        expected.add(image)
        digest = hashlib.sha256(image.read_bytes()).digest()
        if digest in hashes:
            raise ValueError(f"Duplicate image content in prepared dataset: {image}")
        hashes.add(digest)
        boxes = parse_label(root / "labels" / split / f"{image.stem}.txt", len(names))
        counts[split][0] += 1
        counts[split][1] += len(boxes)
    for split in SPLITS:
        actual = {p.resolve() for p in (root / "images" / split).glob("*") if p.is_file()}
        if actual != {p for p in expected if p.parent.name == split}:
            raise ValueError(f"Images disagree with provenance in {split}")
    if any(not all(counts[s]) for s in ("train", "val")):
        raise ValueError("Train and validation each need images and positive annotations")
    config = {"path": str(root), "train": "images/train", "val": "images/val",
              "names": dict(enumerate(names))}
    if counts["test"][0]:
        config["test"] = "images/test"
    path = None
    if output is not None:
        path = Path(output) / "runtime_data.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path, config


def new_output(path):
    output = Path(path).resolve()
    output.mkdir(parents=True, exist_ok=False)
    return output


def train(args):
    from .workflow import readiness, require_ready

    report = readiness(args.dataset)
    require_ready(report)
    from ultralytics import YOLO

    output = new_output(args.output)
    data, config = runtime_dataset(args.dataset, output)
    (output / "readiness.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    model = YOLO(args.model, task="detect")
    model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, workers=args.workers, seed=args.seed,
                project=str(output), name="train", patience=args.patience,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, fliplr=0.5,
                flipud=0.0, mosaic=0.0, mixup=0.0)
    print(f"Best weights: {output / 'train/weights/best.pt'}")
    print(f"Class mapping: {config['names']}. Test split was not evaluated.")


def evaluate(args):
    from ultralytics import YOLO

    if not Path(args.weights).is_file():
        raise ValueError(f"Weights not found: {args.weights}")
    output = new_output(args.output)
    data, config = runtime_dataset(args.dataset, output)
    if args.split not in config:
        raise ValueError(f"No {args.split} images in this dataset")
    model = YOLO(args.weights)
    if model.names != config["names"]:
        raise ValueError(f"Model/dataset class mismatch: {model.names} vs {config['names']}")
    metrics = model.val(data=str(data), split=args.split, imgsz=args.imgsz,
                        device=args.device, workers=args.workers, plots=True,
                        project=str(output), name=args.split)
    report = {"split": args.split, "weights": str(Path(args.weights).resolve()),
              "metrics": {k: float(v) for k, v in metrics.results_dict.items()},
              "classes": model.names,
              "per_class": [{"class_id": int(c), "name": model.names[int(c)],
                             "precision": float(p), "recall": float(r),
                             "ap50": float(a50), "ap50_95": float(ap)}
                            for c, p, r, a50, ap in zip(metrics.box.ap_class_index,
                                                       metrics.box.p, metrics.box.r,
                                                       metrics.box.ap50, metrics.box.ap)]}
    report["mine_metrics"] = next((entry for entry in report["per_class"] if entry["name"] == "mine"), None)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
