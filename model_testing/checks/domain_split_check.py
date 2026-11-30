import importlib.util
import csv
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from model_testing.scripts import build_domain_training_sets as BUILDER
from model_testing.scripts.build_domain_training_sets import labels_for_window, prepare, validate, xeno_id
from model_testing.src.core.config import FIELD_RECORDINGS_DIR
from model_testing.src.data.data_utils import DataLoader
from model_testing.src.data.dataset_builder import build_domain_sources, select_domain_samples
from model_testing.src.data.audio_loader import AudioLoader
from model_testing.src.data.spectrogram_utils import make_spec_processor


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "split_domain_datasets.py"
SPEC = importlib.util.spec_from_file_location("split_domain_datasets", SCRIPT)
SPLITTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SPLITTER)


def build_dataset(root, name):
    folder = root / name
    data = folder / "data"
    data.mkdir(parents=True)
    entries = []
    for index in range(10):
        filename = f"file_{index}.npy"
        (data / filename).write_bytes(b"synthetic spectrogram")
        entries.append({
            "filename": filename,
            "source_file": str(root / name / f"source_{index // 2}.wav"),
            "class_names": ["bird"],
        })
    (folder / "labels.json").write_text(json.dumps({
        "files": entries,
        "categories": ["bird"],
        "spectrogram_config": {"settings": "same"},
    }))
    return folder


def build_field(root):
    field = root / "field_input"
    annotations = field / "HandAnnotations"
    annotations.mkdir(parents=True)
    for index in range(5):
        name = f"recording_{index}.wav"
        (field / name).write_bytes(b"synthetic audio")
        (annotations / f"{name}.data").write_text(json.dumps([
            {},
            [0, 1, 0, 0, [{"species": "Bird"}]],
        ]))
    return field


class DomainSplitTests(unittest.TestCase):
    def test_ogg_audio_loading_and_segment_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stereo.ogg"
            times = np.arange(64000) / 32000
            samples = np.stack((0.2 * np.sin(2 * np.pi * 440 * times),
                                0.1 * np.sin(2 * np.pi * 330 * times)), axis=1)
            sf.write(path, samples, 32000)
            loader = AudioLoader()
            self.assertEqual(loader.get_file_info(str(path))[:3], (32000, 2.0, 2))
            decoded, _ = sf.read(path, start=16000, frames=32000, dtype="float32")
            segment = loader.load_audio(str(path), duration=1, offset=0.5)
            np.testing.assert_array_equal(segment.data, np.max(decoded, axis=1))
            self.assertEqual(segment.sample_rate, 32000)

    def test_domain_selection_caps_multilabel_samples(self):
        samples = [
            {"source_file": f"/{index}.wav", "class_names": labels}
            for index, labels in enumerate([
                ["tui/bellbird", "kaka"], ["kaka"], ["tui/bellbird"],
                ["kaka"], ["tui/bellbird"],
            ])
        ]
        selected = select_domain_samples(samples, 2, 4)
        self.assertEqual(selected, select_domain_samples(list(reversed(samples)), 2, 4))
        for label in ("kaka", "tui/bellbird"):
            self.assertLessEqual(sum(label in entry["class_names"] for entry in selected), 2)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            select_domain_samples(samples, 0, 4)

    def test_raw_build_split_and_prepare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "doc_raw/train_audio/comcha"
            avianz = root / "avianz_raw"
            doc.mkdir(parents=True)
            avianz.mkdir()
            audio = np.sin(np.arange(32000 * 2) * 0.1).astype(np.float32) * 0.1
            for index in range(5):
                sf.write(doc / f"doc_{index}.wav", audio, 32000)
                wav = avianz / f"avianz_{index}.wav"
                sf.write(wav, audio, 32000)
                (avianz / f"{wav.name}.data").write_text(json.dumps([
                    {}, [0, 1, 0, 0, [{"species": "Chaffinch", "certainty": 100}]],
                    [0, 1, 0, 0, [{"species": "Chaffinch", "certainty": 100}]],
                ]))
            mapping = root / "mapping.csv"
            mapping.write_text("CommonName,ExtraName,ListDOCBirds,eBird\nChaffinch,,,comcha\n")
            sources = root / "sources"
            command = [
                sys.executable, str(SCRIPT), "build", "--doc-raw", str(root / "doc_raw"),
                "--avianz-raw", str(avianz), "--avianz-raw", str(avianz),
                "--mapping", str(mapping), "--output", str(sources),
                "--max-per-species", "5", "--seed", "0",
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            for domain in ("doc", "avianz"):
                manifest = json.loads((sources / domain / "labels.json").read_text())
                self.assertEqual(len(manifest["files"]), 5)
                self.assertEqual(manifest["species_counts"], {"chaffinch": 5})
                self.assertEqual(manifest["spectrogram_config"], make_spec_processor().get_metadata())
                for entry in manifest["files"]:
                    self.assertTrue(Path(entry["source_file"]).is_absolute())
                    self.assertTrue((sources / domain / "data" / entry["filename"]).is_file())
            repeated = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("Output already exists", repeated.stderr)
            field = build_field(root)
            for wav in field.glob("*.wav"):
                sf.write(wav, np.tile(audio, 6), 32000)
                (field / "HandAnnotations" / f"{wav.name}.data").write_text(json.dumps([
                    {}, [0, 1, 0, 0, [{"species": "Chaffinch", "certainty": 100}]],
                ]))
            splits = root / "splits"
            subprocess.run([
                sys.executable, str(SCRIPT), "--doc", str(sources / "doc"),
                "--avianz", str(sources / "avianz"), "--field", str(field),
                "--output", str(splits), "--test-fraction", "0.2",
                "--validation-fraction", "0.2", "--seed", "0",
            ], check=True, capture_output=True, text=True)
            birdclef = root / "birdclef"
            (birdclef / "train_audio/other").mkdir(parents=True)
            sf.write(birdclef / "train_audio/other/other.wav", audio, 32000)
            (birdclef / "train.csv").write_text(
                "primary_label,secondary_labels,filename\nother,[],other/other.wav\n"
            )
            work = root / "work"
            subprocess.run([
                sys.executable, str(DOMAIN_ASSEMBLER), "prepare", "--splits", str(splits),
                "--birdclef-root", str(birdclef), "--mapping", str(mapping),
                "--output", str(work),
            ], check=True)
            self.assertTrue((work / "training_sets/doc_avianz_birdclef_field/train/labels.json").is_file())
            self.assertTrue((work / "field/test/labels.json").is_file())

    def test_raw_builder_validates_inputs_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "must be positive"):
                build_domain_sources(root, [root], root / "missing", root / "out", 0, 0, [])
            self.assertFalse((root / "out").exists())

    def test_raw_builder_excludes_field_and_doc_under_avianz_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            doc = drive / "doc/train_audio/comcha"
            field = drive / "field"
            avianz = drive / "avianz"
            for folder in (doc, field, avianz):
                folder.mkdir(parents=True)
                wav = folder / "bird.wav"
                sf.write(wav, np.ones(64000, dtype=np.float32) * 0.1, 32000)
                (folder / "bird.wav.data").write_text(json.dumps([
                    {}, [0, 1, 0, 0, [{"species": "Chaffinch", "certainty": 100}]],
                ]))
            mapping = root / "mapping.csv"
            mapping.write_text("CommonName,ExtraName,ListDOCBirds,eBird\nChaffinch,,,comcha\n")
            output = root / "output"
            build_domain_sources(drive / "doc", [drive], mapping, output, 5, 0, [field])
            labels = json.loads((output / "avianz/labels.json").read_text())
            self.assertEqual([entry["source_file"] for entry in labels["files"]],
                             [str((avianz / "bird.wav").resolve())])

    def test_raw_builder_warns_and_skips_invalid_annotation_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "doc/train_audio/comcha"
            avianz = root / "avianz"
            doc.mkdir(parents=True)
            avianz.mkdir()
            audio = np.ones(64000, dtype=np.float32) * 0.1
            sf.write(doc / "bird.wav", audio, 32000)
            for name, annotation in (
                ("empty", []),
                ("object", {"metadata": "not a segment list"}),
                ("valid", [{}, [0, 1, 0, 0, [{"species": "Chaffinch", "certainty": 100}]]]),
            ):
                sf.write(avianz / f"{name}.wav", audio, 32000)
                (avianz / f"{name}.wav.data").write_text(json.dumps(annotation))
            mapping = root / "mapping.csv"
            mapping.write_text("CommonName,ExtraName,ListDOCBirds,eBird\nChaffinch,,,comcha\n")
            output = root / "output"
            warnings = io.StringIO()
            with contextlib.redirect_stderr(warnings):
                build_domain_sources(root / "doc", [avianz], mapping, output, 5, 0, [])
            self.assertIn(str(avianz / "empty.wav.data"), warnings.getvalue())
            self.assertIn(str(avianz / "object.wav.data"), warnings.getvalue())
            self.assertEqual(warnings.getvalue().count("Invalid annotation file format"), 2)
            labels = json.loads((output / "avianz/labels.json").read_text())
            self.assertEqual([entry["source_file"] for entry in labels["files"]],
                             [str((avianz / "valid.wav").resolve())])

    def test_raw_builder_remaps_and_merges_duplicate_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "doc/train_audio/tui1"
            avianz = root / "avianz"
            doc.mkdir(parents=True)
            avianz.mkdir()
            audio = np.sin(np.arange(64000) * 0.1).astype(np.float32) * 0.1
            sf.write(doc / "bird.wav", audio, 32000)
            sf.write(avianz / "bird.wav", audio, 32000)
            mapping = root / "mapping.csv"
            mapping.write_text(
                "CommonName,ExtraName,ListDOCBirds,eBird\n"
                "Tui,,,tui1\nBellbird,,,nezbel1\nNew Zealand Kaka,,,kaka1\n"
            )
            annotation = avianz / "bird.wav.data"
            annotation.write_text(json.dumps([
                {}, [0, 1, 0, 0, [{"species": "Tui", "certainty": 100}]],
                [0, 1, 0, 0, [{"species": "New Zealand Kaka", "certainty": 100}]],
                [1, 2, 0, 0, [{"species": "Bellbird", "certainty": 100}]],
            ]))
            output = root / "output"
            build_domain_sources(root / "doc", [avianz], mapping, output, 2, 0, [])
            doc_labels = json.loads((output / "doc/labels.json").read_text())
            avianz_labels = json.loads((output / "avianz/labels.json").read_text())
            self.assertEqual(doc_labels["categories"], ["tui/bellbird"])
            self.assertEqual(avianz_labels["species_counts"], {"kaka": 1, "tui/bellbird": 2})
            first = next(entry for entry in avianz_labels["files"] if entry["start_time"] == 0)
            self.assertEqual(first["class_names"], ["kaka", "tui/bellbird"])
            annotation.write_text(json.dumps([
                {}, [1, 3, 0, 0, ["Tui"]], [0, 1, 0, 0, ["Tui"]],
                [1, 1, 0, 0, ["Tui"]], [3, 2, 0, 0, ["Tui"]],
            ]))
            warnings = io.StringIO()
            with contextlib.redirect_stderr(warnings):
                build_domain_sources(root / "doc", [avianz], mapping, root / "bad", 1, 0, [])
            self.assertIn(str(annotation), warnings.getvalue())
            self.assertIn("recording duration 2.0", warnings.getvalue())
            self.assertIn("Skipped 3 AviaNZ segments with invalid times", warnings.getvalue())
            manifest = json.loads((root / "bad/avianz/labels.json").read_text())
            self.assertEqual([(entry["start_time"], entry["end_time"])
                              for entry in manifest["files"]], [(0.0, 1.0)])

    def test_raw_builder_reports_malformed_annotations_and_keeps_valid_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "doc/train_audio/comcha"
            avianz = root / "avianz"
            doc.mkdir(parents=True)
            avianz.mkdir()
            audio = np.ones(64000, dtype=np.float32) * 0.1
            sf.write(doc / "bird.wav", audio, 32000)
            sf.write(avianz / "valid.wav", audio, 32000)
            sf.write(avianz / "corrupt.wav", audio, 32000)
            (avianz / "corrupt.wav.data").write_text("{invalid json")
            (avianz / "valid.wav.data").write_text(json.dumps([
                {}, [0, 1, 0, 0, ["Chaffinch"]], ["bad", 1, 0, 0, ["Chaffinch"]],
                [0, 1, 0], [-1, 1, 0, 0, ["Chaffinch"]],
            ]))
            mapping = root / "mapping.csv"
            mapping.write_text("CommonName,ExtraName,ListDOCBirds,eBird\nChaffinch,,,comcha\n")
            warnings = io.StringIO()
            with contextlib.redirect_stderr(warnings):
                build_domain_sources(root / "doc", [avianz], mapping, root / "out", 5, 0, [])
            self.assertIn(str(avianz / "corrupt.wav.data"), warnings.getvalue())
            self.assertEqual(warnings.getvalue().count("Failed to parse segment"), 3)
            manifest = json.loads((root / "out/avianz/labels.json").read_text())
            self.assertEqual(len(manifest["files"]), 1)

    def test_raw_builder_skips_unrecognized_audio_but_surfaces_system_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "doc/train_audio/comcha"
            avianz = root / "avianz"
            doc.mkdir(parents=True)
            avianz.mkdir()
            audio = np.ones(64000, dtype=np.float32) * 0.1
            sf.write(doc / "bird.wav", audio, 32000)
            sf.write(avianz / "valid.wav", audio, 32000)
            (avianz / "invalid.wav").write_bytes(b"not audio")
            for name in ("valid", "invalid"):
                (avianz / f"{name}.wav.data").write_text(json.dumps([
                    {}, [0, 1, 0, 0, ["Chaffinch"]],
                ]))
            mapping = root / "mapping.csv"
            mapping.write_text("CommonName,ExtraName,ListDOCBirds,eBird\nChaffinch,,,comcha\n")
            warnings = io.StringIO()
            with contextlib.redirect_stderr(warnings):
                build_domain_sources(root / "doc", [avianz], mapping, root / "out", 5, 0, [])
            self.assertIn(str(avianz / "invalid.wav"), warnings.getvalue())
            self.assertIn("Skipped 1 AviaNZ files with unrecognized audio format",
                          warnings.getvalue())
            manifest = json.loads((root / "out/avianz/labels.json").read_text())
            self.assertEqual([entry["source_file"] for entry in manifest["files"]],
                             [str((avianz / "valid.wav").resolve())])
            with patch("model_testing.src.data.dataset_builder.sf.info",
                       side_effect=sf.LibsndfileError(2)):
                with self.assertRaises(sf.LibsndfileError):
                    build_domain_sources(root / "doc", [avianz], mapping, root / "failed", 5, 0, [])
            self.assertFalse((root / "failed").exists())

    def test_default_field_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = build_dataset(root, "doc")
            avianz = build_dataset(root, "avianz")
            args = [
                str(SCRIPT), "--doc", str(doc), "--avianz", str(avianz),
                "--output", str(root / "output"), "--test-fraction", "0.2",
                "--validation-fraction", "0.2", "--seed", "0",
            ]
            with patch.object(sys, "argv", args), patch.object(
                SPLITTER, "load_field", side_effect=ValueError("test stop")
            ) as load_field:
                with self.assertRaisesRegex(ValueError, "test stop"):
                    SPLITTER.main()
            load_field.assert_called_once_with(FIELD_RECORDINGS_DIR)

    def test_group_disjoint_and_deterministic(self):
        entries = [
            {"source_file": f"/recording/{index // 3}", "class_names": ["bird"]}
            for index in range(30)
        ]
        result = SPLITTER.split_groups(entries, SPLITTER.source_key, 0.2, 0.2, 3)
        self.assertEqual(result, SPLITTER.split_groups(entries, SPLITTER.source_key, 0.2, 0.2, 3))
        groups = [{entry["source_file"] for entry in subset} for subset in result.values()]
        self.assertTrue(all(not groups[i] & groups[j] for i in range(3) for j in range(i)))
        self.assertEqual(sorted(len(subset) for subset in result.values()), [6, 6, 18])

    def test_end_to_end_and_existing_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = build_dataset(root, "doc_input")
            avianz = build_dataset(root, "avianz_input")
            field = build_field(root)
            output = root / "output"
            command = [
                sys.executable, str(SCRIPT), "--doc", str(doc), "--avianz", str(avianz),
                "--field", str(field), "--output", str(output), "--test-fraction", "0.2",
                "--validation-fraction", "0.2", "--seed", "0",
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            for dataset in ("doc", "avianz"):
                groups = []
                for split in ("train", "validation", "test"):
                    folder = output / dataset / split
                    manifest = json.loads((folder / "labels.json").read_text())
                    self.assertTrue(all((folder / "data" / e["filename"]).is_file() for e in manifest["files"]))
                    groups.append({e["source_file"] for e in manifest["files"]})
                self.assertTrue(all(not groups[i] & groups[j] for i in range(3) for j in range(i)))
            field_groups = []
            for split in ("train", "validation", "test"):
                folder = output / "field" / split
                entries = json.loads((folder / "recordings.json").read_text())
                for entry in entries:
                    self.assertTrue((folder / entry["filename"]).is_file())
                    self.assertTrue((folder / "HandAnnotations" / (entry["filename"] + ".data")).is_file())
                field_groups.append({e["source_file"] for e in entries})
            self.assertTrue(all(not field_groups[i] & field_groups[j] for i in range(3) for j in range(i)))
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("Output already exists", second.stderr)

            train = output / "doc" / "train"
            validation = output / "doc" / "validation"
            loaded = DataLoader(str(train)).load_data_with_validation(str(validation))
            self.assertEqual(len(loaded["train_filenames"]), 6)
            self.assertEqual(len(loaded["test_filenames"]), 2)
            self.assertEqual(loaded["test_labels"].shape, (2, 1))

            val_path = validation / "labels.json"
            val_labels = json.loads(val_path.read_text())
            train_labels = json.loads((train / "labels.json").read_text())
            val_labels["files"][0]["source_file"] = train_labels["files"][0]["source_file"]
            val_path.write_text(json.dumps(val_labels))
            with self.assertRaisesRegex(ValueError, "recording groups overlap"):
                DataLoader(str(train)).load_data_with_validation(str(validation))

    def test_cross_dataset_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = build_dataset(root, "doc")
            avianz = build_dataset(root, "avianz")
            field = build_field(root)
            doc_labels = json.loads((doc / "labels.json").read_text())
            avianz_labels = json.loads((avianz / "labels.json").read_text())
            avianz_labels["files"][0]["source_file"] = doc_labels["files"][0]["source_file"]
            (avianz / "labels.json").write_text(json.dumps(avianz_labels))
            output = root / "output"
            result = subprocess.run([
                sys.executable, str(SCRIPT), "--doc", str(doc), "--avianz", str(avianz),
                "--field", str(field), "--output", str(output), "--test-fraction", "0.2",
                "--validation-fraction", "0.2", "--seed", "0",
            ], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Source recordings overlap", result.stderr)
            self.assertFalse(output.exists())

    def test_doc_recording_group_and_missing_source(self):
        a = {"source_file": "/DOC_003_XenoCanto/x/nezbel1_123_1.flac"}
        b = {"source_file": "/DOC_003_XenoCanto/x/nezbel1_123_2.flac"}
        self.assertEqual(SPLITTER.doc_group(a), SPLITTER.doc_group(b))
        with tempfile.TemporaryDirectory() as tmp:
            folder = build_dataset(Path(tmp), "doc")
            labels_path = folder / "labels.json"
            labels = json.loads(labels_path.read_text())
            labels["files"][0]["source_file"] = "relative.wav"
            labels_path.write_text(json.dumps(labels))
            with self.assertRaisesRegex(ValueError, "absolute path"):
                SPLITTER.load_dataset(folder)


ROOT = Path(__file__).resolve().parents[2]
DOMAIN_SPLITTER = ROOT / "model_testing/scripts/split_domain_datasets.py"
DOMAIN_ASSEMBLER = ROOT / "model_testing/scripts/build_domain_training_sets.py"
DOMAIN_RUNNER = ROOT / "model_testing/train_domain_regnets.sh"

def build_prepared(root, name, entries, categories):
    folder = root / name
    (folder / "data").mkdir(parents=True)
    for entry in entries:
        (folder / "data" / entry["filename"]).write_bytes(b"synthetic")
    (folder / "labels.json").write_text(json.dumps({
        "files": entries,
        "categories": categories,
        "spectrogram_config": {"settings": "same"},
    }))
    return folder

class DomainTrainingSetsTests(unittest.TestCase):
    def test_downloader_finds_user_local_kaggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            executable = root / ".local/bin/kaggle"
            executable.parent.mkdir(parents=True)
            archive = root / "source.zip"
            with zipfile.ZipFile(archive, "w") as data:
                data.writestr("train.csv", "primary_label,secondary_labels,filename\n")
                data.writestr("train_audio/other/other.wav", "audio")
            executable.write_text(
                f"#!{sys.executable}\n"
                "import os, shutil, sys\n"
                "shutil.copyfile(os.environ['ARCHIVE'], "
                "os.path.join(sys.argv[-1], sys.argv[sys.argv.index('-c') + 1] + '.zip'))\n"
            )
            executable.chmod(0o755)
            environment = dict(os.environ, HOME=str(root), PATH="/usr/bin:/bin",
                               ARCHIVE=str(archive))
            destination = root / "birdclef"
            subprocess.run([
                "bash", str(ROOT / "model_testing/scripts/download_birdclef.sh"),
                "birdclef-2025", str(destination),
            ], check=True, capture_output=True, text=True, env=environment)
            self.assertTrue((destination / ".downloaded-birdclef-2025").is_file())
            self.assertTrue((destination / "train_audio/other/other.wav").is_file())

    def test_runner_downloads_and_runs_full_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("doc", "drive1", "drive2", "drive3", "field/HandAnnotations", "bin"):
                (root / name).mkdir(parents=True)
            weights = root / "weights.pth"
            weights.touch()
            archive = root / "source.zip"
            with zipfile.ZipFile(archive, "w") as data:
                data.writestr("train.csv", "primary_label,secondary_labels,filename\n")
                data.writestr("train_audio/other/other.wav", "audio")
            kaggle = root / "bin/kaggle"
            kaggle.write_text(
                "#!/usr/bin/env python3\n"
                "import os, shutil, sys\n"
                "with open(os.environ['CALL_LOG'], 'a') as f: f.write('kaggle\\n')\n"
                "shutil.copyfile(os.environ['ARCHIVE'], "
                "os.path.join(sys.argv[-1], sys.argv[sys.argv.index('-c') + 1] + '.zip'))\n"
            )
            kaggle.chmod(0o755)
            fake_python = root / "fake-python"
            fake_python.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "with open(os.environ['CALL_LOG'], 'a') as f: f.write(json.dumps(args) + '\\n')\n"
                "def labels(folder):\n"
                "    folder.mkdir(parents=True, exist_ok=True)\n"
                "    (folder / 'labels.json').write_text('{}')\n"
                "if args[0].endswith('split_domain_datasets.py') and args[1] == 'build':\n"
                "    out = Path(args[args.index('--output') + 1])\n"
                "    labels(out / 'doc'); labels(out / 'avianz')\n"
                "elif args[0].endswith('split_domain_datasets.py'):\n"
                "    out = Path(args[args.index('--output') + 1])\n"
                "    labels(out / 'doc/test'); labels(out / 'avianz/test')\n"
                "    (out / 'field/test').mkdir(parents=True)\n"
                "    (out / 'field/test/recordings.json').write_text('[]')\n"
                "elif args[0].endswith('build_domain_training_sets.py') and args[1] == 'prepare':\n"
                "    out = Path(args[args.index('--output') + 1])\n"
                "    labels(out / 'field/test')\n"
                "    for name in ('doc', 'doc_avianz', 'doc_avianz_birdclef', 'doc_avianz_birdclef_field'):\n"
                "        for part in ('train', 'validation'): labels(out / 'training_sets' / name / part)\n"
                "elif args[0] == 'train.py' and '--eval-only' not in args:\n"
                "    out = Path(args[2]); out.mkdir(parents=True)\n"
                "    (out / 'predictions_val.csv').write_text('validation')\n"
                "elif args[0].endswith('compute_combined_thresholds.py'):\n"
                "    (Path(args[1]) / 'thresholds_combined.csv').write_text('threshold')\n"
                "elif args[0].endswith('score_field_test.py'):\n"
                "    Path(args[args.index('--output') + 1]).write_text('{}')\n"
            )
            fake_python.chmod(0o755)
            log = root / "calls"
            environment = dict(
                os.environ, PYTHON=str(fake_python), CALL_LOG=str(log), ARCHIVE=str(archive),
                PATH=str(root / "bin") + os.pathsep + os.environ["PATH"],
                AVIA_NZ_BASE=str(root / "base"), DOC_RAW_DIR=str(root / "doc"),
                AVIANZ_DRIVE1=str(root / "drive1"), AVIANZ_DRIVE2=str(root / "drive2"),
                AVIANZ_DRIVE3=str(root / "drive3"), FIELD_DIR=str(root / "field"),
                BIRDCLEF_PRETRAINED_PATH=str(weights), MAX_PER_SPECIES="7", SEED="4",
            )
            subprocess.run(["bash", str(DOMAIN_RUNNER)], check=True,
                           capture_output=True, text=True, env=environment)
            lines = log.read_text().splitlines()
            self.assertEqual(lines[0], "kaggle")
            calls = [json.loads(line) for line in lines[1:]]
            build, split, prepare = calls[:3]
            self.assertEqual(build[1], "build")
            self.assertEqual(build[build.index("--exclude-dir") + 1], str(root / "field"))
            self.assertEqual(build[build.index("--max-per-species") + 1], "7")
            self.assertEqual(build[build.index("--seed") + 1], "4")
            self.assertEqual(split[split.index("--field") + 1], str(root / "field"))
            self.assertEqual(prepare[1], "prepare")
            self.assertEqual(prepare[prepare.index("--birdclef-root") + 1],
                             str(root / "base/birdclef-2025"))
            self.assertTrue((root / "base/birdclef-2025/.downloaded-birdclef-2025").is_file())
            self.assertEqual(sum(call[0] == "train.py" and "--eval-only" not in call
                                 for call in calls), 4)
            second = subprocess.run(["bash", str(DOMAIN_RUNNER)], capture_output=True,
                                    text=True, env=environment)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("domain run already exists", second.stderr)
            self.assertEqual(lines, log.read_text().splitlines())
            resume = root / "resume"
            shutil.copytree(root / "base/domain_run/splits", resume / "splits")
            (resume / "prepared").mkdir()
            (resume / "prepared/keep").write_text("original")
            environment["DOMAIN_RUN_DIR"] = str(resume)
            subprocess.run(["bash", str(DOMAIN_RUNNER), "--resume-preparation"],
                           check=True, capture_output=True, text=True, env=environment)
            new_calls = [json.loads(line) for line in log.read_text().splitlines()[len(lines):]]
            self.assertEqual(new_calls[0][1], "prepare")
            self.assertFalse(any("split_domain_datasets.py" in call[0] for call in new_calls))
            self.assertEqual((resume / "prepared/keep").read_text(), "original")
            self.assertTrue((resume / "prepared_retry/field/test/labels.json").is_file())
            self.assertTrue((resume / "results").is_dir())
            finished = resume / "results/doc"
            finished.mkdir(exist_ok=True)
            (finished / "field_event_results.json").write_text("{}")
            before = len(log.read_text().splitlines())
            subprocess.run(["bash", str(DOMAIN_RUNNER), "--train-only"],
                           check=True, capture_output=True, text=True, env=environment)
            only = [json.loads(line) for line in log.read_text().splitlines()[before:]]
            self.assertFalse(any(call[1] in ("build", "prepare") for call in only))
            trained = [call for call in only if call[0] == "train.py" and "--eval-only" not in call]
            self.assertEqual(len(trained), 3)
            self.assertFalse(any(call[2].endswith("results/doc") for call in trained))

    def test_prepare_command_builds_complete_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = root / "splits"
            metadata = make_spec_processor().get_metadata()
            for domain in ("doc", "avianz"):
                for partition in ("train", "validation", "test"):
                    folder = splits / domain / partition
                    (folder / "data").mkdir(parents=True)
                    np.save(folder / "data/example.npy", np.ones((2, 2), dtype=np.float32))
                    (folder / "labels.json").write_text(json.dumps({
                        "categories": ["chaffinch"], "spectrogram_config": metadata,
                        "files": [{"filename": "example.npy", "class_names": ["chaffinch"],
                                   "source_file": str(root / f"{domain}_{partition}.wav")}],
                    }))
            for partition in ("train", "validation", "test"):
                folder = splits / "field" / partition
                (folder / "HandAnnotations").mkdir(parents=True)
                wav = folder / "field.wav"
                sf.write(wav, np.zeros(32000 * 11, dtype=np.float32), 32000)
                (folder / "HandAnnotations/field.wav.data").write_text(json.dumps([
                    {}, [1, 2, 0, 0, [{"species": "Chaffinch"}]],
                ]))
                (folder / "recordings.json").write_text(json.dumps([
                    {"filename": wav.name, "source_file": str(wav), "class_names": ["Chaffinch"]},
                ]))
            birdclef = root / "input"
            (birdclef / "train_audio/other").mkdir(parents=True)
            sf.write(birdclef / "train_audio/other/other.ogg",
                     np.sin(np.arange(32000) * 0.1).astype(np.float32) * 0.1, 32000)
            (birdclef / "train.csv").write_text(
                "primary_label,secondary_labels,filename\nother,[],other/other.ogg\n"
            )
            mapping = root / "mapping.csv"
            mapping.write_text("CommonName,ExtraName,ListDOCBirds,eBird\nChaffinch,,,comcha\n")
            output = root / "experiment"
            args = ["build_domain_training_sets.py", "prepare", "--splits", str(splits),
                    "--birdclef-root", str(birdclef), "--mapping", str(mapping),
                    "--output", str(output)]
            with patch.object(sys, "argv", args):
                BUILDER.prepare_main()
            for name in ("doc", "doc_avianz", "doc_avianz_birdclef",
                         "doc_avianz_birdclef_field"):
                for partition in ("train", "validation"):
                    self.assertTrue((output / "training_sets" / name / partition / "labels.json").is_file())
            self.assertTrue((output / "field/test/labels.json").is_file())

    def test_prepare_command_runs_each_stage_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = root / "splits"
            output = root / "experiment"
            args = [
                "build_domain_training_sets.py", "prepare", "--splits", str(splits),
                "--birdclef-root", str(root / "birdclef-input"),
                "--mapping", str(root / "mapping.csv"), "--output", str(output),
            ]
            with patch.object(sys, "argv", args), \
                    patch.object(BUILDER, "prepare_birdclef") as birdclef, \
                    patch.object(BUILDER, "prepare") as field, \
                    patch.object(BUILDER, "assemble_main") as assemble:
                BUILDER.prepare_main()
            self.assertEqual(birdclef.call_count, 1)
            self.assertEqual(field.call_count, 3)
            self.assertEqual([call.args[0].name for call in field.call_args_list],
                             ["train", "validation", "test"])
            self.assertIn(str(output / "training_sets"), assemble.call_args.args[0])
            with patch.object(sys, "argv", args):
                with self.assertRaises(FileExistsError):
                    BUILDER.prepare_main()

    def test_combinations_and_explicit_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = build_dataset(root, "doc_input")
            avianz = build_dataset(root, "avianz_input")
            field = build_field(root)
            splits = root / "splits"
            subprocess.run([
                sys.executable, str(DOMAIN_SPLITTER), "--doc", str(doc), "--avianz", str(avianz),
                "--field", str(field), "--output", str(splits), "--test-fraction", "0.2",
                "--validation-fraction", "0.2", "--seed", "0",
            ], check=True, capture_output=True, text=True)
            field_inputs = []
            for split in ("train", "validation"):
                recording = json.loads((splits / "field" / split / "recordings.json").read_text())[0]
                field_inputs.append(build_prepared(root, "prepared_" + split, [{
                    "filename": "file.npy", "source_file": recording["source_file"],
                    "class_names": ["bird"], "start_time": 0.0, "end_time": 1.0,
                }], ["bird"]))
            birdclef = build_prepared(root, "birdclef", [{
                "filename": "file.npy", "source_file": str(root / "other.wav"), "class_names": [],
                "birdclef_primary_label": "other",
            }], [])
            output = root / "combined"
            command = [
                sys.executable, str(DOMAIN_ASSEMBLER), "--splits", str(splits),
                "--birdclef", str(birdclef), "--field-train", str(field_inputs[0]),
                "--field-validation", str(field_inputs[1]), "--output", str(output),
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            test_recording = json.loads((splits / "field/test/recordings.json").read_text())[0]
            field_test = build_prepared(root, "prepared_test", [{
                "filename": "file.npy", "source_file": test_recording["source_file"],
                "class_names": ["bird"],
            }], ["bird"])
            validate(output, splits, field_test)
            fake_python = root / "fake-python"
            fake_python.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, subprocess, sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "with open(os.environ['CALL_LOG'], 'a') as f: f.write(json.dumps(args) + '\\n')\n"
                "if args[0].endswith('build_domain_training_sets.py') and args[1] == 'validate':\n"
                "    sys.exit(subprocess.call([sys.executable] + args))\n"
                "if args[0] == 'train.py' and '--eval-only' not in args:\n"
                "    out = Path(args[2]); out.mkdir(parents=True)\n"
                "    (out / 'predictions_val.csv').write_text('filename,bird,true_bird\\n')\n"
                "elif args[0].endswith('compute_combined_thresholds.py'):\n"
                "    (Path(args[1]) / 'thresholds_combined.csv').write_text('class,threshold\\n')\n"
                "elif args[0].endswith('score_field_test.py'):\n"
                "    Path(args[args.index('--output') + 1]).write_text('{}')\n"
            )
            fake_python.chmod(0o755)
            weights = root / "weights.pth"
            weights.touch()
            log = root / "calls.jsonl"
            environment = dict(os.environ, PYTHON=str(fake_python), CALL_LOG=str(log))
            models = root / "models"
            subprocess.run([
                "bash", str(DOMAIN_RUNNER), str(output), str(splits), str(field_test),
                str(weights), str(models),
            ], check=True, capture_output=True, text=True, env=environment)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(sum(call[0] == "train.py" and "--eval-only" not in call for call in calls), 4)
            self.assertEqual(sum("--eval-only" in call for call in calls), 12)
            self.assertEqual(sum(call[0].endswith("compute_combined_thresholds.py") for call in calls), 4)
            self.assertEqual(sum(call[0].endswith("score_field_test.py") for call in calls), 4)
            expected = {
                "doc": (6, 2),
                "doc_avianz": (12, 4),
                "doc_avianz_birdclef": (13, 4),
                "doc_avianz_birdclef_field": (14, 5),
            }
            for name, sizes in expected.items():
                data = DataLoader(str(output / name / "train")).load_data_with_validation(
                    str(output / name / "validation")
                )
                self.assertEqual((len(data["train_filenames"]), len(data["test_filenames"])), sizes)
                self.assertEqual(data["categories"], ["bird"])
            manifest = json.loads((output / "doc_avianz_birdclef_field/train/labels.json").read_text())
            self.assertTrue(any(e.get("birdclef_primary_label") == "other" and not e["class_names"]
                                for e in manifest["files"]))
            self.assertTrue(any(e.get("start_time") == 0.0 for e in manifest["files"]))
            test_path = field_test / "labels.json"
            test_manifest = json.loads(test_path.read_text())
            test_manifest["files"][0]["source_file"] = json.loads(
                (splits / "field/train/recordings.json").read_text()
            )[0]["source_file"]
            test_path.write_text(json.dumps(test_manifest))
            with self.assertRaisesRegex(ValueError, "held-out field recordings"):
                validate(output, splits, field_test)
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Output already exists", result.stderr)

    def test_xeno_recording_identity(self):
        self.assertEqual(xeno_id("/birdclef/a/XC858135.ogg"), "858135")
        self.assertEqual(xeno_id("/DOC_003_XenoCanto/a/nezbel1_858135_2.flac"), "858135")

class FieldDatasetTests(unittest.TestCase):
    def test_window_labels_and_ambiguity(self):
        segments = [
            [1, 2, 0, 0, [{"species": "Chaffinch"}]],
            [3, 4, 0, 0, [{"species": "Kiwi (spp)"}]],
            [5, 6, 0, 0, [{"species": "Don't Know"}]],
        ]
        categories = {"chaffinch", "north island brown kiwi"}
        self.assertEqual(labels_for_window(segments, 0, 3, categories), (["chaffinch"], []))
        self.assertEqual(labels_for_window(segments, 3, 5, categories), ([], ["Kiwi (spp)"]))
        self.assertEqual(labels_for_window(segments, 5, 7, categories), ([], ["Don't Know"]))
        with self.assertRaisesRegex(ValueError, "Unmapped field label"):
            labels_for_window([[0, 1, 0, 0, [{"species": "unknown species"}]]], 0, 1, categories)

    def test_real_spectrogram_and_split_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            field = root / "train"
            annotations = field / "HandAnnotations"
            annotations.mkdir(parents=True)
            wav = field / "example.wav"
            sr = 32000
            time = np.arange(sr * 22, dtype=np.float32) / sr
            sf.write(wav, 0.1 * np.sin(2 * np.pi * 1000 * time), sr)
            (annotations / "example.wav.data").write_text(json.dumps([
                {}, [1, 2, 0, 0, [{"species": "Chaffinch"}]],
                [12, 13, 0, 0, [{"species": "Don't Know"}]],
            ]))
            (field / "recordings.json").write_text(json.dumps([
                {"filename": wav.name, "source_file": str(wav), "class_names": ["Chaffinch"]}
            ]))
            target = root / "target.json"
            metadata = make_spec_processor().get_metadata()
            target.write_text(json.dumps({"categories": ["chaffinch"], "spectrogram_config": metadata}))
            output = root / "prepared"
            prepare(field, [target], output)
            labels = json.loads((output / "labels.json").read_text())
            self.assertEqual(len(labels["files"]), 1)
            self.assertEqual(labels["files"][0]["class_names"], ["chaffinch"])
            self.assertEqual(labels["skipped_uncertain_windows"], {"Don't Know": 1})
            saved = np.load(output / "data" / "file_00000000.npy")
            expected = make_spec_processor().process_audio_segment(
                str(wav), labels["files"][0]["start_time"], labels["files"][0]["end_time"]
            )
            np.testing.assert_array_equal(saved, expected.astype(np.float32))
            self.assertGreaterEqual(saved.min(), 0)
            self.assertTrue((output / "audio" / "file_00000000.wav").is_file())
            with self.assertRaises(FileExistsError):
                prepare(field, [target], output)

class BirdclefBuilderTests(unittest.TestCase):
    def test_target_mapping_and_exact_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mapping = root / "mapping.csv"
            mapping.write_text(
                "CommonName,eBird,ExtraName,ListDOCBirds\n"
                "Tui,tui1,,\nBellbird,nezbel1,,\nBlackbird,eurbla,,\n"
            )
            labels = root / "labels.json"
            labels.write_text(json.dumps({"categories": ["tui/bellbird", "blackbird"]}))
            codes = BUILDER.target_codes(mapping, [labels])
            self.assertEqual(codes, {"tui1", "nezbel1", "eurbla"})
            for name in ("other1/duplicate.ogg", "other2/duplicate.ogg"):
                path = root / "train_audio" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            metadata = root / "train.csv"
            with metadata.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["primary_label", "secondary_labels", "filename"])
                writer.writerow(["other1", "[]", "other1/duplicate.ogg"])
                writer.writerow(["other2", "[]", "other2/duplicate.ogg"])
                writer.writerow(["other3", "['tui1']", "missing.ogg"])
            selected, excluded = BUILDER.select_recordings(root, metadata, codes)
            self.assertEqual(len(selected), 2)
            self.assertEqual(excluded, 1)
            self.assertNotEqual(selected[0][0], selected[1][0])

    def test_missing_invalid_or_duplicate_files_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "train_audio" / "bird" / "sample.ogg"
            audio.parent.mkdir(parents=True)
            audio.touch()
            metadata = root / "train.csv"
            for rows in (
                "bird,[],missing.ogg\n",
                "bird,not_a_list,bird/sample.ogg\n",
                "bird,[],../outside.ogg\n",
                "bird,[],bird/sample.ogg\nbird,[],bird/sample.ogg\n",
            ):
                metadata.write_text("primary_label,secondary_labels,filename\n" + rows)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    BUILDER.select_recordings(root, metadata, set())

if __name__ == "__main__":
    unittest.main()
