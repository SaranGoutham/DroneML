# Thermal video detection and tracking

This module extends the project with full-frame object detection. The original
TensorFlow notebook and classification pipeline are unchanged. Train on Kaggle,
then use the trained detector with ByteTrack on recorded thermal videos.

**Start with [START_HERE.md](START_HERE.md)** for the complete later-data handoff,
YOLO/Pascal VOC import, shared class file, readiness audit, and Kaggle bundle.

## 1. Install locally

From the repository root in PowerShell, use a separate Python 3.11 environment:

```powershell
python -m venv video_pipeline/.venv
video_pipeline/.venv/Scripts/python -m pip install -r video_pipeline/requirements.txt
video_pipeline/.venv/Scripts/Activate.ps1
python -m video_pipeline --help
```

The commands below assume this environment is active. The annotation and preview
windows need a desktop; do not use `--show` on Kaggle. Dependencies are bounded
but not locked; save `pip freeze` with a completed experiment.

## 2. Choose classes and independent recording groups

Use `mine` plus the object classes you can independently identify. Throughout the
examples, **`rock` is a placeholder**, not an assertion about your footage. Replace
it with your actual classes, using the same order for every annotation command.
For example, `--names mine rock bottle` means IDs 0, 1, 2 respectively.

Background is not a box class. A verified frame with none of the target classes
gets an empty label file. An uncertain/unreviewed frame must not become a negative.
Draw all visible objects belonging to your classes; exclude frames whose relevant
objects cannot be reliably annotated.

Assign related recordings to the SAME `--group` and split. Use a group broad enough
to keep shared physical targets, related flight clips, and repeated scene captures
together. The tool checks supplied group/source identities, not physical identity
from pixels. Never divide neighboring frames randomly across train/val/test.
One video cannot provide independent train, validation, and test evidence.

## 3. Extract selected full frames

```powershell
python -m video_pipeline extract --video data/videos/train_flight.mp4 --group flight_a --split train --every-seconds 1 --output data/annotations/flight_a
python -m video_pipeline extract --video data/videos/val_flight.mp4 --group flight_b --split val --every-seconds 1 --output data/annotations/flight_b
python -m video_pipeline extract --video data/videos/test_flight.mp4 --group flight_c --split test --every-seconds 1 --output data/annotations/flight_c
```

Outputs are PNG full frames, an empty labels directory, and `manifest.csv`.
No label is inferred. Sampling uses the nominal video frame rate; use constant
frame-rate videos for accurate frame-index timestamps. OpenCV reads rendered
8-bit frames; this is not a raw radiometric/16-bit thermal data pipeline. Keep the
camera palette and image representation consistent across training and inference.

## 4. Annotate

```powershell
python -m video_pipeline annotate --manifest data/annotations/flight_a/manifest.csv --names mine rock
```

Repeat for each recording. Controls:

| Key | Action |
| --- | --- |
| C | Cycle current class |
| A | Draw another box; Enter accepts ROI, Escape cancels ROI |
| U | Undo the last box |
| S | Save positive boxes, mark reviewed, advance |
| B | Explicitly mark frame as background, removing its boxes |
| X | Exclude uncertain frame from dataset |
| N | Skip without saving current edits |
| Q | Quit; previous saved frames remain saved |

Use `--revisit` to inspect/edit previously reviewed or excluded frames. Labels use
YOLO format: `class_id x_center y_center width height`, normalized to [0, 1].
`classes.json` locks the class order for the recording.

For CVAT/other external tools, export **YOLO detection** labels into the recording's
`labels/` folder, preserving image stems. Review all objects and explicitly create
empty files only for verified negatives. Mark uncertain rows `exclude` in the CSV.
Then accept the reviewed annotation set:

```powershell
python -m video_pipeline review --manifest data/annotations/flight_a/manifest.csv --names mine rock --confirm-reviewed
```

This checks format and file completeness; the flag is your confirmation of the
human review, not automated ground-truth verification.

## 5. Prepare the dataset

```powershell
python -m video_pipeline prepare --manifests data/annotations/flight_a/manifest.csv data/annotations/flight_b/manifest.csv data/annotations/flight_c/manifest.csv --names mine rock --output data/thermal_detection
```

Preparation rejects unreviewed/missing labels, invalid boxes, class-order changes,
duplicate image bytes, and groups/sources crossing splits. Outputs are
`images/{train,val,test}`, `labels/{train,val,test}`, `data.yaml`, and
`provenance.csv`. No existing output directory is overwritten. Exact file hashes
cannot identify all near-duplicate scenes; the grouping decision is still yours.
Test is optional for development, but an independent test is needed for final claims.

## 6. Train on Kaggle

Use [kaggle_train.ipynb](kaggle_train.ipynb). Upload the prepared dataset as a private
Kaggle dataset, including `provenance.csv`. Upload this `video_pipeline` code folder
as another dataset. Enable a GPU; Internet is needed for initial package/weight
downloads unless you supply wheels and pretrained weights yourself.

The notebook prompts you to set dataset and code paths, then runs the equivalent of:

```bash
python -m video_pipeline train --dataset /kaggle/input/YOUR_DATASET/thermal_detection --model yolo11n.pt --device 0 --epochs 50 --batch 8 --output /kaggle/working/thermal_run
```

Dataset paths are regenerated for Kaggle without modifying uploaded data. The
starter detector is YOLO11 nano; use `--model` to choose another compatible detection
model. This is a baseline, not a promised accuracy/speed target. Thermal color
augmentation and mosaic are disabled initially. Training uses train/val only.
Inspect per-class performance, object sizes, and false alarms before tuning.
Training now checks that each configured class has positive training and
validation examples. Use `audit` for counts and `bundle` for a single Kaggle upload.

Download `thermal_run/train/weights/best.pt`. The existing `.keras` crop classifier
is not interchangeable with this detection checkpoint.

## 7. Evaluate on labelled data

```powershell
python -m video_pipeline evaluate --dataset data/thermal_detection --weights results/thermal_run/train/weights/best.pt --split val --output results/detector_val
python -m video_pipeline evaluate --dataset data/thermal_detection --weights results/thermal_run/train/weights/best.pt --split test --output results/detector_test
```

Use validation for model/threshold selection, and the test split for the final
evaluation after choices are fixed. Outputs include per-class precision, recall,
AP50, AP50:95, and Ultralytics plots. Detection metrics do not establish tracker
quality: measuring ID switches/IDF1 would require temporally annotated identities
and a separate tracking evaluation (not implemented here).

## 8. Process a video with ByteTrack

```powershell
python -m video_pipeline track --weights results/thermal_run/train/weights/best.pt --video data/videos/unseen.mp4 --output results/video_demo --show --realtime
```

Frames are decoded in memory, passed sequentially to the detector and persistent
ByteTrack, and drawn with suspected class, score, and ID. Outputs:

- `annotated.mp4`: annotated video at the source FPS.
- `detections.csv`: frame, nominal timestamp, ID (blank when unassigned), class,
  confidence, and pixel box coordinates.
- `summary.json`: processing statistics and run settings; accuracy is null because
  inference alone has no ground truth.

Press Q to stop the desktop preview. Omit `--show` for Kaggle/headless processing;
use `--no-save-video` if only CSV results are wanted. `--realtime` paces a fast
desktop preview, but cannot make slow hardware meet source FPS. No frames are
intentionally skipped. The reported processing FPS excludes encoding/display and
is not end-to-end latency. An empty result means no detections at the current
settings, not proof that the scene is mine-free.

ByteTrack does not require a separate training run and does not verify object
identity/class. Track IDs are temporary within one run, not GPS coordinates or
guaranteed unique physical targets. Camera movement can cause ID switches; inspect
your footage before trusting continuity. No confidence threshold is validated yet.
Use `--tracker botsort` to compare the camera-motion-aware alternative; ByteTrack
remains the default.

The current input is a **recorded video file**, matching the requested scope. Camera
URLs, reconnection handling, a browser dashboard, geographic mapping, automatic
annotation propagation, and a custom-trained tracker are not included.

## Checks and references

```powershell
python -m unittest video_pipeline.checks -v
```

These offline checks cover extraction, labels, leakage, class mapping, and Kaggle
path relocation. They do not establish accuracy on real mine footage.

- [Ultralytics detection dataset format](https://docs.ultralytics.com/datasets/detect/)
- [Ultralytics training](https://docs.ultralytics.com/modes/train/)
- [ByteTrack integration](https://docs.ultralytics.com/modes/track/)
