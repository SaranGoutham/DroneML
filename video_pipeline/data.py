"""Explicit annotation review and recording-group dataset splits."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

FIELDS = ["image", "source", "group", "frame_index", "timestamp_seconds", "split", "status"]
SPLITS = ("train", "val", "test")


def class_schema(manifest, names, create=False):
    path = Path(manifest).resolve().parent / "classes.json"
    if not names or any(not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("Class names must be nonempty and unique")
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != names:
            raise ValueError(f"Class order differs from {path}; use the original ordered names")
    elif create:
        path.write_text(json.dumps(names, indent=2), encoding="utf-8")
    else:
        raise ValueError(f"Missing {path}; run annotate or review with the correct class names")


def read_manifest(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must contain {FIELDS}: {path}")
        return list(reader)


def write_manifest(path, rows):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def local_image(manifest, row):
    root = Path(manifest).resolve().parent
    path = (root / row["image"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing image or image outside manifest directory: {path}")
    return path


def label_path(manifest, row):
    return Path(manifest).resolve().parent / "labels" / (Path(row["image"]).stem + ".txt")


def parse_label(path, class_count):
    """Empty files are explicit negatives; absent files are never negatives."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Missing annotation: {path}")
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        tokens = line.split()
        if len(tokens) != 5:
            raise ValueError(f"Expected class x_center y_center width height: {path}:{number}")
        try:
            cls = int(tokens[0])
            x, y, w, h = map(float, tokens[1:])
        except ValueError as exc:
            raise ValueError(f"Invalid annotation: {path}:{number}") from exc
        if not 0 <= cls < class_count or not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError(f"Invalid class or non-finite box: {path}:{number}")
        if not (0 < w <= 1 and 0 < h <= 1 and w / 2 - 1e-6 <= x <= 1 - w / 2 + 1e-6
                and h / 2 - 1e-6 <= y <= 1 - h / 2 + 1e-6):
            raise ValueError(f"Box outside normalized image bounds: {path}:{number}")
        boxes.append((cls, x, y, w, h))
    return boxes


def extract(args):
    import cv2

    source = Path(args.video).resolve()
    if not source.is_file():
        raise ValueError(f"Video not found: {source}")
    if args.every_seconds <= 0 or not math.isfinite(args.every_seconds):
        raise ValueError("--every-seconds must be positive and finite")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.group):
        raise ValueError("--group must contain only letters, numbers, underscore or hyphen")
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError(f"Output already exists; use a new directory: {output}")
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot decode video: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no valid frame rate; transcode to constant frame rate first")
        stride = max(1, round(args.every_seconds * fps))
        (output / "images").mkdir(parents=True)
        (output / "labels").mkdir()
        rows, index = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                relative = f"images/{args.group}_{index:09d}.png"
                if not cv2.imwrite(str(output / relative), frame):
                    raise OSError(f"Cannot write {relative}")
                rows.append(dict(image=relative, source=str(source), group=args.group,
                                 frame_index=index, timestamp_seconds=f"{index / fps:.6f}",
                                 split=args.split, status="unreviewed"))
            index += 1
        if not rows:
            raise ValueError("Video yielded no frames")
        write_manifest(output / "manifest.csv", rows)
        print(f"Extracted {len(rows)} frames to {output}. Labels are not yet created.")
    finally:
        cap.release()


def review(args):
    """Explicitly accept externally authored YOLO labels after human review."""
    class_schema(args.manifest, args.names, create=True)
    rows = read_manifest(args.manifest)
    selected = [row for row in rows if row["status"] != "exclude"]
    for row in selected:
        local_image(args.manifest, row)
        parse_label(label_path(args.manifest, row), len(args.names))
    for row in selected:
        row["status"] = "reviewed"
    write_manifest(args.manifest, rows)
    print(f"Marked {len(selected)} frames reviewed, including explicit empty label files.")


def prepare(args):
    import cv2
    import yaml

    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if not args.names or len(set(args.names)) != len(args.names):
        raise ValueError("Class names must be nonempty and unique")
    records, groups, sources, hashes = [], {}, {}, {}
    counts = {split: {"images": 0, "boxes": 0} for split in SPLITS}
    for manifest in args.manifests:
        class_schema(manifest, args.names)
        for row in read_manifest(manifest):
            if row["status"] == "exclude":
                continue
            if row["status"] != "reviewed":
                raise ValueError(f"Unreviewed frame: {row['image']}. Annotate/review or mark exclude.")
            split = row["split"]
            if split not in SPLITS or not row["group"].strip() or not row["source"].strip():
                raise ValueError(f"Invalid split/group/source: {row}")
            for key, mapping in ((row["group"], groups), (row["source"], sources)):
                if key in mapping and mapping[key] != split:
                    raise ValueError(f"Recording/group leakage across splits: {key}")
                mapping[key] = split
            image = local_image(manifest, row)
            if cv2.imread(str(image)) is None:
                raise ValueError(f"Unreadable image: {image}")
            label = label_path(manifest, row)
            boxes = parse_label(label, len(args.names))
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in hashes:
                raise ValueError(f"Duplicate image content: {image} and {hashes[digest]}")
            hashes[digest] = str(image)
            records.append((row, image, label))
            counts[split]["images"] += 1
            counts[split]["boxes"] += len(boxes)
    for split in ("train", "val"):
        if not counts[split]["images"] or not counts[split]["boxes"]:
            raise ValueError(f"{split} needs reviewed images and at least one positive annotation")
    for split in SPLITS:
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
    provenance = []
    for index, (row, image, label) in enumerate(records):
        name = f"{index:08d}_{image.stem}"
        relative = f"images/{row['split']}/{name}{image.suffix.lower()}"
        shutil.copy2(image, output / relative)
        shutil.copy2(label, output / "labels" / row["split"] / f"{name}.txt")
        provenance.append({**row, "image": relative})
    config = {"path": str(output), "train": "images/train", "val": "images/val",
              "names": dict(enumerate(args.names))}
    if counts["test"]["images"]:
        config["test"] = "images/test"
    (output / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_manifest(output / "provenance.csv", provenance)
    print(f"Dataset ready: {output / 'data.yaml'}\n{counts}")
