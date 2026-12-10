"""Import externally labelled full frames without silently inventing negatives."""
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from .data import class_schema, parse_label, write_manifest


def voc_boxes(path, width, height, names, mapping):
    text = path.read_text(encoding="utf-8-sig")
    if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
        raise ValueError(f"Unsupported XML declarations: {path}")
    try:
        root = ET.fromstring(text)
        size = root.find("size")
        if size is None or (int(size.findtext("width")), int(size.findtext("height"))) != (width, height):
            raise ValueError(f"XML image dimensions differ from actual frame: {path}")
        boxes = []
        for obj in root.findall("object"):
            if obj.findtext("difficult", "0") != "0":
                raise ValueError(f"Review difficult/ignored objects before importing: {path}")
            source_name = obj.findtext("name", "").strip()
            target = mapping.get(source_name, source_name)
            if target not in names:
                raise ValueError(f"Unmapped class {source_name!r} in {path}; provide --class-map")
            bbox = obj.find("bndbox")
            # Standard Pascal VOC: one-based inclusive endpoints.
            x1, y1, x2, y2 = [float(bbox.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or not (1 <= x1 <= x2 <= width and 1 <= y1 <= y2 <= height):
                raise ValueError(f"Invalid VOC box: {path}")
            x1 -= 1
            y1 -= 1
            boxes.append((names.index(target), (x1 + x2) / (2 * width),
                          (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height))
        return boxes
    except (ET.ParseError, TypeError, AttributeError) as exc:
        raise ValueError(f"Malformed VOC annotation: {path}") from exc


def import_frames(args):
    import cv2

    images, labels, output = map(lambda p: Path(p).resolve(), (args.images, args.labels, args.output))
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if not images.is_dir() or not labels.is_dir():
        raise ValueError("--images and --labels must be existing directories")
    if not args.group.strip() or not args.source_id.strip():
        raise ValueError("Recording group and source ID cannot be empty")
    mapping = json.loads(Path(args.class_map).read_text(encoding="utf-8")) if args.class_map else {}
    if not isinstance(mapping, dict) or any(v not in args.names for v in mapping.values()):
        raise ValueError("Class map must map source class names to configured target names")
    if args.format == "yolo":
        if not args.source_classes:
            raise ValueError("YOLO import requires --source-classes to verify original class ID order")
        source_names = json.loads(Path(args.source_classes).read_text(encoding="utf-8"))
        if (not isinstance(source_names, list) or not source_names
                or any(not isinstance(n, str) or not n.strip() for n in source_names)
                or len(set(source_names)) != len(source_names)):
            raise ValueError("Source classes must be a nonempty JSON list of unique names")
    records, seen = [], set()
    for image in sorted(images.iterdir()):
        if image.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
            continue
        if image.stem.lower() in seen:
            raise ValueError(f"Ambiguous duplicate image stem: {image.stem}")
        seen.add(image.stem.lower())
        frame = cv2.imread(str(image))
        if frame is None:
            raise ValueError(f"Unreadable frame: {image}")
        label = labels / (image.stem + (".txt" if args.format == "yolo" else ".xml"))
        if not label.is_file():
            raise ValueError(f"Missing annotation: {label}; absent labels are not negatives")
        if args.format == "voc":
            boxes = voc_boxes(label, frame.shape[1], frame.shape[0], args.names, mapping)
        else:
            boxes = []
            for cls, *coords in parse_label(label, len(source_names)):
                source_name = source_names[cls]
                target = mapping.get(source_name, source_name)
                if target not in args.names:
                    raise ValueError(f"Unmapped class {source_name!r}: {label}")
                boxes.append((args.names.index(target), *coords))
        records.append((image, boxes))
    if not records:
        raise ValueError("No supported full-frame images found (PNG/JPEG/BMP)")
    (output / "images").mkdir(parents=True)
    (output / "labels").mkdir()
    rows = []
    for image, boxes in records:
        shutil.copy2(image, output / "images" / image.name)
        (output / "labels" / f"{image.stem}.txt").write_text(
            "".join(f"{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for c, x, y, w, h in boxes), encoding="utf-8")
        rows.append(dict(image=f"images/{image.name}", source=args.source_id, group=args.group,
                         frame_index="", timestamp_seconds="", split=args.split, status="unreviewed"))
    write_manifest(output / "manifest.csv", rows)
    class_schema(output / "manifest.csv", args.names, create=True)
    (output / "import.json").write_text(json.dumps({"format": args.format, "images": str(images),
        "labels": str(labels), "class_map": mapping, "source_classes": source_names if args.format == "yolo" else None}, indent=2), encoding="utf-8")
    print(f"Imported {len(rows)} labelled frames to {output}. Review before dataset preparation.")
