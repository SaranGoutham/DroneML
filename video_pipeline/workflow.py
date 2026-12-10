"""Dataset readiness reports and a portable Kaggle handoff."""
import json
import zipfile
from pathlib import Path

from .data import SPLITS, parse_label, read_manifest
from .model import runtime_dataset


def readiness(dataset):
    root = Path(dataset).resolve()
    _, config = runtime_dataset(root)
    names = config["names"]
    counts = {s: {"images": 0, "negative_frames": 0, "groups": set(),
                  "boxes_by_class": {n: 0 for n in names.values()}} for s in SPLITS}
    for row in read_manifest(root / "provenance.csv"):
        entry = counts[row["split"]]
        image = Path(row["image"])
        boxes = parse_label(root / "labels" / row["split"] / (image.stem + ".txt"), len(names))
        entry["images"] += 1
        entry["negative_frames"] += int(not boxes)
        entry["groups"].add(row["group"])
        for cls, *_ in boxes:
            entry["boxes_by_class"][names[cls]] += 1
    for entry in counts.values():
        entry["groups"] = sorted(entry["groups"])
    errors, warnings = [], []
    for name, count in counts["train"]["boxes_by_class"].items():
        if not count:
            errors.append(f"No training boxes for class: {name}")
    for name, count in counts["val"]["boxes_by_class"].items():
        if not count:
            errors.append(f"No validation boxes for class: {name}")
    if not counts["test"]["images"]:
        warnings.append("No independent test split; final generalization has not been assessed")
    if not counts["train"]["negative_frames"]:
        warnings.append("No explicit negative training frames; include verified background scenes")
    warnings.append("Format/group checks do not verify ground-truth identity or prove sufficient data diversity")
    return {"dataset": str(root), "classes": names, "splits": counts,
            "ready_for_training": not errors, "errors": errors, "warnings": warnings}


def require_ready(report):
    if not report["ready_for_training"]:
        raise ValueError("Training data incomplete: " + "; ".join(report["errors"]))


def audit(args):
    report = readiness(args.dataset)
    print(json.dumps(report, indent=2))
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    require_ready(report)


def bundle(args):
    report = readiness(args.dataset)
    require_ready(report)
    output = Path(args.output).resolve()
    if output.suffix.lower() != ".zip":
        raise ValueError("Bundle output must end in .zip")
    root = Path(args.dataset).resolve()
    code = Path(__file__).resolve().parent
    output.parent.mkdir(parents=True, exist_ok=True)
    # Whitelist only source/config files and prepared dataset artifacts.
    files = [(p, f"video_pipeline/{p.name}") for p in sorted(code.iterdir())
             if p.is_file() and p.suffix in (".py", ".json", ".txt", ".md", ".ipynb")]
    files += [(root / name, f"thermal_detection/{name}") for name in ("data.yaml", "provenance.csv")]
    for row in read_manifest(root / "provenance.csv"):
        image = Path(row["image"])
        label = Path("labels") / row["split"] / f"{image.stem}.txt"
        files += [(root / image, f"thermal_detection/{image.as_posix()}"),
                  (root / label, f"thermal_detection/{label.as_posix()}")]
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in files:
            archive.write(path, name)
        archive.writestr("readiness.json", json.dumps(report, indent=2))
    print(f"Upload as a private Kaggle dataset: {output}\nSet CODE_ROOT to its mounted root, DATASET_ROOT to CODE_ROOT / 'thermal_detection'.")
