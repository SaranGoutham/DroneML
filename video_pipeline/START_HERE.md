# Add your data, then train on Kaggle

The workflow is prepared; no training data or trained mine detector is included.
The detector learns mine and your chosen non-mine classes together. ByteTrack
associates detections after training; it does not need its own training run.

## What to provide later

1. Original thermal video files, preferably multiple independent recordings.
2. Full-resolution frames with box labels, if already annotated. Supply the
   original full frames, not only object crops or screenshots with boxes painted on.
3. The ordered class list. `mine` is the initial class; add only other classes
   you can label consistently. There is no universal `others`/unknown detector.
4. Which recording each frame came from, and which recordings share a flight,
   scene, or physical targets. Keep related recordings in the same split.

Accepted annotation imports: YOLO `.txt` and Pascal VOC `.xml`. COCO JSON and raw
CVAT XML need conversion first. Images must be PNG, JPEG, or BMP in flat folders.
The video path need not exist when importing labelled frames: `--source-id`
records their original recording identity. Imported frames have blank timestamps
unless you later supply verified frame indices/timestamps in the manifest.

## Setup and class list

Use the installation instructions in [README.md](README.md). Run commands from
the repository root with that environment active.

Create `data/classes.json`, using a JSON list such as `["mine", "rock"]`.
Here `rock` is only an example. The starter [classes.example.json](classes.example.json)
contains only `mine`. Finalize the ordered list before labelling; each recording
locks its class mapping to prevent accidental class-ID changes.

## Route A: video without annotations

```powershell
python -m video_pipeline extract --video data/videos/flight_a.mp4 --group flight_a --split train --every-seconds 1 --output data/annotations/flight_a
python -m video_pipeline annotate --manifest data/annotations/flight_a/manifest.csv --classes data/classes.json
```

Repeat for independent validation and test recordings using `--split val` and
`--split test`. The annotation tool saves boxes and explicit negative frames;
see the controls in README. Do not label uncertain thermal patterns as mines
without independent knowledge of their identity.

## Route B: already labelled frames

Keep images and matching labels in separate folders. Every image needs a label
file, including an explicit empty YOLO file for verified negative frames.

For YOLO, `source_classes.json` describes the ORIGINAL export's class ID order;
the importer remaps those IDs to `data/classes.json` by name:

```powershell
python -m video_pipeline import-frames --images data/incoming/flight_a/images --labels data/incoming/flight_a/labels --format yolo --source-classes data/incoming/source_classes.json --classes data/classes.json --source-id flight_a_original --group flight_a --split train --output data/annotations/flight_a
```

For Pascal VOC (standard one-based, inclusive box coordinates):

```powershell
python -m video_pipeline import-frames --images data/incoming/flight_a/images --labels data/incoming/flight_a/labels --format voc --classes data/classes.json --source-id flight_a_original --group flight_a --split train --output data/annotations/flight_a
```

Optional `--class-map file.json` explicitly merges/renames source categories.
[mine_class_map.example.json](mine_class_map.example.json) maps four AMLID category
names to `mine`; inspect the actual export names before using it. This is only a
label-format adapter, not an automatic downloader or validation of that dataset.
Unmapped categories are rejected, never silently discarded as background.

Imports remain **unreviewed**. Review the boxes with `annotate` (it loads imported
boxes), or, after reviewing the export yourself, accept it explicitly:

```powershell
python -m video_pipeline review --manifest data/annotations/flight_a/manifest.csv --classes data/classes.json --confirm-reviewed
```

Mark uncertain rows `exclude` in the CSV. Do not use `review` to turn unfinished
annotations into ground truth. Repeat for each independent recording.

## Prepare, check, and package

```powershell
python -m video_pipeline prepare --manifests data/annotations/flight_a/manifest.csv data/annotations/flight_b/manifest.csv data/annotations/flight_c/manifest.csv --classes data/classes.json --output data/thermal_detection
python -m video_pipeline audit --dataset data/thermal_detection --report results/data_readiness.json
python -m video_pipeline bundle --dataset data/thermal_detection --output results/thermal_kaggle_bundle.zip
```

The audit reports image counts, negative frames, groups, and boxes per class for
each split. Training is blocked if any configured class has zero training or
validation boxes. These are minimum structural checks, not a guarantee that one
or a few examples per class are sufficient. Background coverage and lack of a
test split are reported separately. Exact duplicate image bytes and conflicting
recording groups are rejected. Related scenes still need correct manual grouping.

The ZIP contains the code, class mapping in `data.yaml`, images, labels, provenance,
and readiness report. It excludes raw videos, environments, model weights, and
unrelated workspace data. It does not upload anything automatically.

## Kaggle training

Upload the bundle as a private Kaggle dataset. Open [kaggle_train.ipynb](kaggle_train.ipynb),
enable GPU, and set `CODE_ROOT` to the mounted dataset root that contains both
`video_pipeline/` and `thermal_detection/`. Then run the notebook. Its audit runs
before training. Output includes weights, run settings, readiness report, and
per-class evaluation; `mine_metrics` is also broken out in evaluation JSON.

No training is scheduled or started merely by adding files. It starts when you
run the training notebook/command after preparing the labelled dataset.

## Later: run an unseen video

```powershell
python -m video_pipeline track --weights results/thermal_run/train/weights/best.pt --video data/videos/unseen.mp4 --output results/video_run --tracker bytetrack --show --realtime
```

For comparison on moving-camera footage, use `--tracker botsort`. Both choices
need evaluation on your videos; no tracker accuracy is promised. Output boxes
show predicted class, score, and ID. Predictions and IDs are saved to CSV alongside
the annotated video. Inputs are recorded video files in this version.
