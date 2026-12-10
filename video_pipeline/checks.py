"""Offline checks: python -m unittest video_pipeline.checks -v."""
import csv
import json
import tempfile
import unittest
import zipfile
from unittest.mock import Mock, patch
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .data import class_schema, extract, parse_label, prepare, read_manifest, review, write_manifest
from .model import runtime_dataset
from .inference import track
from .importing import import_frames, voc_boxes
from .workflow import readiness, require_ready, bundle


class DatasetChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def recording(self, name, split, group=None, value=10):
        root = self.root / name
        (root / "images").mkdir(parents=True)
        (root / "labels").mkdir()
        cv2.imwrite(str(root / "images/frame.png"), np.full((32, 32, 3), value, dtype=np.uint8))
        (root / "labels/frame.txt").write_text("0 0.5 0.5 0.25 0.25\n")
        path = root / "manifest.csv"
        write_manifest(path, [dict(image="images/frame.png", source=name + ".mp4", group=group or name,
                                   frame_index=0, timestamp_seconds=0, split=split, status="reviewed")])
        class_schema(path, ["mine", "rock"], create=True)
        return path

    def args(self, manifests):
        return SimpleNamespace(manifests=manifests, output=self.root / "prepared", names=["mine", "rock"])

    def test_prepare_and_kaggle_relocation(self):
        a = self.recording("flight_a", "train", value=10)
        b = self.recording("flight_b", "val", value=20)
        prepare(self.args([a, b]))
        root = self.root / "prepared"
        moved = self.root / "uploaded"
        root.rename(moved)
        out = self.root / "run"
        out.mkdir()
        _, config = runtime_dataset(moved, out)
        self.assertEqual(config["path"], str(moved.resolve()))
        self.assertNotIn("test", config)
        self.assertEqual(config["names"], {0: "mine", 1: "rock"})

    def test_group_leakage_rejected(self):
        a = self.recording("clip_a", "train", "same_flight", 10)
        b = self.recording("clip_b", "val", "same_flight", 20)
        with self.assertRaisesRegex(ValueError, "leakage"):
            prepare(self.args([a, b]))
        self.assertFalse((self.root / "prepared").exists())

    def test_duplicate_images_rejected(self):
        a = self.recording("a", "train")
        b = self.recording("b", "val")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare(self.args([a, b]))

    def test_unreviewed_rejected(self):
        a = self.recording("a", "train")
        rows = read_manifest(a)
        rows[0]["status"] = "unreviewed"
        write_manifest(a, rows)
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            prepare(self.args([a]))

    def test_missing_label_is_not_background(self):
        a = self.recording("a", "train")
        (a.parent / "labels/frame.txt").unlink()
        with self.assertRaisesRegex(ValueError, "Missing annotation"):
            review(SimpleNamespace(manifest=a, names=["mine", "rock"]))

    def test_empty_label_is_valid_negative(self):
        path = self.root / "negative.txt"
        path.write_text("")
        self.assertEqual(parse_label(path, 2), [])

    def test_bad_boxes_rejected(self):
        path = self.root / "label.txt"
        for line in ("0 nan .5 .2 .2", "2 .5 .5 .2 .2", "0 .9 .5 .5 .2", "0 .5 .5 0 .2"):
            path.write_text(line)
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_label(path, 2)

    def test_class_order_locked(self):
        a = self.recording("a", "train")
        with self.assertRaisesRegex(ValueError, "Class order"):
            class_schema(a, ["rock", "mine"], create=True)

    def test_video_extraction_manifest(self):
        path = self.root / "input.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        self.assertTrue(writer.isOpened())
        for i in range(20):
            writer.write(np.full((48, 64, 3), i * 10, dtype=np.uint8))
        writer.release()
        out = self.root / "frames"
        args = SimpleNamespace(video=path, output=out, group="flight_01", split="train", every_seconds=.5)
        extract(args)
        rows = read_manifest(out / "manifest.csv")
        self.assertEqual([int(r["frame_index"]) for r in rows], [0, 5, 10, 15])
        self.assertTrue(all(r["status"] == "unreviewed" for r in rows))
        self.assertEqual(list((out / "labels").iterdir()), [])
        with self.assertRaisesRegex(ValueError, "already exists"):
            extract(args)

    def test_video_loop_logs_tracks_and_writes_video(self):
        # Real decoder/encoder and CSV path; detector is a stub, not an accuracy test.
        video = self.root / "clip.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 48))
        self.assertTrue(writer.isOpened())
        for _ in range(3):
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
        writer.release()
        weights = self.root / "fake.pt"
        weights.write_bytes(b"stub")
        box = SimpleNamespace(cls=np.array(0), conf=np.array(.8), id=np.array(7),
                              xyxy=np.array([[10., 10., 30., 30.]]))
        detector = Mock(task="detect", names={0: "mine"})
        detector.track.side_effect = [[SimpleNamespace(boxes=[box])],
                                      [SimpleNamespace(boxes=[])],
                                      [SimpleNamespace(boxes=[box])]]
        output = self.root / "tracked"
        args = SimpleNamespace(weights=weights, video=video, output=output, conf=.1,
                               iou=.7, imgsz=640, device="cpu", show=False,
                               realtime=False, no_save_video=False)
        with patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=Mock(return_value=detector))}):
            track(args)
        with (output / "detections.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([r["frame_index"] for r in rows], ["0", "2"])
        self.assertTrue(all(r["track_id"] == "7" for r in rows))
        self.assertEqual(detector.track.call_count, 3)
        for call in detector.track.call_args_list:
            self.assertTrue(call.kwargs["persist"])
            self.assertEqual(call.kwargs["tracker"], "bytetrack.yaml")
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["frames_processed"], 3)
        self.assertIsNone(summary["accuracy"])
        cap = cv2.VideoCapture(str(output / "annotated.mp4"))
        try:
            self.assertTrue(cap.isOpened())
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
        finally:
            cap.release()

    def test_voc_import_maps_classes_and_stays_unreviewed(self):
        images, labels = self.root / "input_images", self.root / "input_labels"
        images.mkdir()
        labels.mkdir()
        cv2.imwrite(str(images / "frame.png"), np.zeros((48, 64, 3), dtype=np.uint8))
        (labels / "frame.xml").write_text(
            '<annotation><size><width>64</width><height>48</height></size>'
            '<object><name>AP-metal</name><bndbox><xmin>1</xmin><ymin>1</ymin>'
            '<xmax>64</xmax><ymax>48</ymax></bndbox></object></annotation>')
        mapping = self.root / "map.json"
        mapping.write_text(json.dumps({"AP-metal": "mine"}))
        out = self.root / "imported"
        import_frames(SimpleNamespace(images=images, labels=labels, output=out, format="voc",
                                      class_map=mapping, source_classes=None, names=["mine"],
                                      group="flight_a", source_id="video_a", split="train"))
        self.assertEqual(parse_label(out / "labels/frame.txt", 1), [(0, .5, .5, 1., 1.)])
        row = read_manifest(out / "manifest.csv")[0]
        self.assertEqual(row["status"], "unreviewed")
        self.assertEqual(row["frame_index"], "")
        with self.assertRaisesRegex(ValueError, "Unmapped class"):
            voc_boxes(labels / "frame.xml", 64, 48, ["mine"], {})
        with self.assertRaisesRegex(ValueError, "dimensions"):
            voc_boxes(labels / "frame.xml", 32, 48, ["mine"], {"AP-metal": "mine"})

    def test_yolo_import_remaps_ids_and_preserves_negative(self):
        images, labels = self.root / "input_images", self.root / "input_labels"
        images.mkdir()
        labels.mkdir()
        for name, value in (("positive", 10), ("negative", 20)):
            cv2.imwrite(str(images / f"{name}.png"), np.full((32, 32, 3), value, dtype=np.uint8))
        (labels / "positive.txt").write_text("1 .5 .5 .25 .25\n")
        (labels / "negative.txt").write_text("")
        schema = self.root / "source.json"
        schema.write_text('["rock", "mine"]')
        out = self.root / "imported"
        args = SimpleNamespace(images=images, labels=labels, output=out, format="yolo",
                               class_map=None, source_classes=schema, names=["mine", "rock"],
                               group="a", source_id="a", split="train")
        import_frames(args)
        self.assertEqual(parse_label(out / "labels/positive.txt", 2)[0][0], 0)
        self.assertEqual(parse_label(out / "labels/negative.txt", 2), [])
        args.output = self.root / "second"
        (labels / "negative.txt").unlink()
        with self.assertRaisesRegex(ValueError, "Missing annotation"):
            import_frames(args)
        self.assertFalse(args.output.exists())

    def test_readiness_blocks_classes_with_no_examples(self):
        a = self.recording("a", "train", value=10)
        b = self.recording("b", "val", value=20)
        prepare(self.args([a, b]))
        report = readiness(self.root / "prepared")
        self.assertFalse(report["ready_for_training"])
        self.assertEqual(len(report["errors"]), 2)
        with self.assertRaisesRegex(ValueError, "rock"):
            require_ready(report)

    def test_kaggle_bundle_and_training_arguments(self):
        from .model import train

        a = self.recording("a", "train", value=10)
        b = self.recording("b", "val", value=20)
        for path in (a, b):
            with (path.parent / "labels/frame.txt").open("a") as handle:
                handle.write("1 .5 .5 .5 .5\n")
        prepare(self.args([a, b]))
        dataset = self.root / "prepared"
        archive = self.root / "handoff.zip"
        bundle(SimpleNamespace(dataset=dataset, output=archive))
        with zipfile.ZipFile(archive) as handle:
            files = handle.namelist()
            self.assertIn("video_pipeline/__main__.py", files)
            self.assertIn("thermal_detection/provenance.csv", files)
            self.assertFalse(any(".venv" in p or "__pycache__" in p for p in files))
            self.assertTrue(json.loads(handle.read("readiness.json"))["ready_for_training"])
        detector = Mock()
        args = SimpleNamespace(dataset=dataset, output=self.root / "training", model="yolo11n.pt",
                               epochs=1, imgsz=640, batch=2, device="cpu", workers=0,
                               seed=42, patience=2)
        with patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=Mock(return_value=detector))}):
            train(args)
        self.assertEqual(detector.train.call_args.kwargs["hsv_h"], 0)
        self.assertEqual(detector.train.call_args.kwargs["epochs"], 1)
        self.assertTrue((args.output / "readiness.json").is_file())


if __name__ == "__main__":
    unittest.main()
