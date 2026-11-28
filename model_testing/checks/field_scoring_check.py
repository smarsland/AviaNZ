import tempfile
import unittest
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf

from model_testing.scripts import score_field_test
from model_testing.scripts.evaluate_kaytoo import score_windows as kaytoo_scores
from model_testing.scripts.compute_combined_thresholds import compute_combined_thresholds
from model_testing.scripts.score_field_test import check_disjoint, materialize, regnet_scores
from model_testing.src.core.config import FIELD_RECORDINGS_DIR
from model_testing.src.evaluation.evaluation_utils import EvaluationManager, score_comparison


class FakeModel:
    def __init__(self, path, window_rms=False):
        self.class_idx = {"chaffinch": 0}
        self.class_names = ["chaffinch"]
        self.thresholds = {"chaffinch": 0.5}
        self.time_bins = 10
        self.incr = 1
        self.sample_rate = 10

    def window_probs(self, audio, sr):
        yield 0.0, np.array([0.9])


class FieldScoringTests(unittest.TestCase):
    def test_threshold_tuning_does_not_fall_back_to_test_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "predictions_test.csv").write_text(
                "filename,bird,true_bird\nsample,0.9,1\n"
            )
            with self.assertRaisesRegex(FileNotFoundError, "Validation predictions"):
                compute_combined_thresholds(folder)

    def test_existing_reports_use_model_probabilities_and_thresholds(self):
        import torch

        model = torch.nn.Identity()
        batch = [(torch.tensor([[0.0, 0.0]]), torch.tensor([[1.0, 0.0]]))]
        evaluator = EvaluationManager(".", ["bird", "other"], is_multilabel=True)
        evaluator.set_scoring(lambda outputs: torch.sigmoid(outputs) / 2, [0.25, 0.3])
        with patch.object(evaluator, "_save_multilabel_metrics") as save, \
                patch.object(evaluator, "_plot_multilabel_confusion_matrices"):
            evaluator.evaluate_model(model, batch, "test")
        args = save.call_args.args
        np.testing.assert_array_equal(args[1], [[1, 0]])
        np.testing.assert_array_equal(args[2], [[0.25, 0.25]])
        with self.assertRaises(ValueError):
            evaluator.set_scoring(torch.sigmoid, [float("nan"), 0.5])

    def test_default_field_directory(self):
        self.assertEqual(score_field_test.FIELD_DIR, Path(FIELD_RECORDINGS_DIR))

    def test_unsupported_classes_are_reported_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            sf.write(path / "field.wav", np.zeros(20), 10)
            annotations = {"field.wav": [
                (0.0, 0.5, ["Chaffinch"]),
                (0.0, 0.5, ["Kiwi (spp)"]),
            ]}
            with patch.object(score_field_test, "FieldModel", FakeModel):
                _, stats, _, windows, per_recording, unsupported = score_field_test.score_model(
                    "fake", annotations, field_dir=path
                )
            self.assertEqual(windows, 1)
            self.assertEqual(stats["Chaffinch"]["hit"], 1)
            self.assertEqual(per_recording["field.wav"]["Chaffinch"]["pos"], 1)
            self.assertEqual(unsupported["Kiwi (spp)"], 1)

    def test_missing_annotation_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "field.wav").touch()
            with self.assertRaises(FileNotFoundError):
                score_field_test.load_field_annotations(root)


class SharedComparisonTests(unittest.TestCase):
    def test_thresholds_unsupported_species_and_full_test_vocabulary(self):
        entries = [
            {"id": "v1", "partition": "validation", "domain": "doc", "labels": ["bird"],
             "annotated_species": ["bird", "rare", "unknown"]},
            {"id": "v2", "partition": "validation", "domain": "doc", "labels": [],
             "annotated_species": ["bird", "rare", "unknown"]},
            {"id": "t1", "partition": "test", "domain": "field", "labels": ["bird", "unknown"],
             "annotated_species": ["bird", "rare", "unknown"]},
            {"id": "t2", "partition": "test", "domain": "doc", "labels": ["rare"],
             "annotated_species": ["bird", "rare", "unknown"]},
        ]
        predictions = {
            "supported": ["bird", "rare"],
            "scores": {
                "v1": {"bird": 0.8, "rare": 0.2},
                "v2": {"bird": 0.3, "rare": 0.1},
                "t1": {"bird": 0.7, "rare": 0.1},
                "t2": {"bird": 0.1, "rare": 0.8},
            },
        }
        result = score_comparison(entries, predictions)
        self.assertEqual(result["thresholds"]["bird"]["threshold"], 0.3)
        self.assertEqual(result["thresholds"]["rare"]["threshold"], 0.5)
        self.assertEqual(result["thresholds"]["rare"]["status"], "no_validation_positives")
        self.assertIsNone(result["thresholds"]["unknown"]["threshold"])
        self.assertEqual(result["pooled"]["per_species"]["unknown"]["fn"], 1)
        self.assertEqual(result["pooled"]["micro_f1"], 0.8)
        self.assertEqual(result["pooled"]["exact_match"], 0.5)
        entries[3]["annotated_species"].remove("bird")
        predictions["scores"]["t2"]["bird"] = 0.9
        result = score_comparison(entries, predictions)
        self.assertEqual(result["pooled"]["per_species"]["bird"]["unannotated"], 1)
        self.assertEqual(result["pooled"]["per_species"]["bird"]["fp"], 0)
        self.assertEqual(result["pooled"]["exact_match"], 0.5)
        predictions["scores"].pop("t1")
        with self.assertRaisesRegex(ValueError, "window IDs"):
            score_comparison(entries, predictions)

    def test_center_crop_and_recording_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.wav"
            samples = np.linspace(-0.2, 0.2, 3000, dtype=np.float32)
            sf.write(source, samples, 1000, subtype="FLOAT")
            output = root / "output"
            output.mkdir()
            entry = {
                "id": "1", "source_file": str(source), "start_time": 0.2, "end_time": 2.8,
                "domain": "doc",
            }
            config = {"sample_rate": 1000, "window_seconds": 0.1,
                      "hop_seconds": 0.1, "time_bins": 10}
            materialize([entry], output, config)
            audio, sr = sf.read(entry["audio"], dtype="float32")
            self.assertEqual(sr, 1000)
            np.testing.assert_array_equal(audio, samples[1000:2000])
            self.assertEqual((entry["window_start"], entry["window_end"]), (1.0, 2.0))
            self.assertTrue(entry["center_cropped"])
            manifest = root / "train.json"
            manifest.write_text(json.dumps({"files": [{"source_file": str(source)}]}))
            with self.assertRaisesRegex(ValueError, "overlap"):
                check_disjoint([entry], [{"source_file": str(root / "test.wav"), "domain": "doc"}], manifest)

    def test_adapters_score_the_same_audio_and_include_supported_zero_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "one.wav", root / "two.wav"]
            for path in paths:
                sf.write(path, np.ones(1000, dtype=np.float32) * 0.1, 1000)
            entries = [{"id": str(i), "audio": str(path)} for i, path in enumerate(paths)]
            species = {"fantail", "unknown"}
            seen = []

            class FakeFieldModel:
                def __init__(self, model_dir, window_rms):
                    self.class_names = ["Fantail"]
                    self.config = {"spec_transform": "Log"}
                    self.model = types.SimpleNamespace(load_state_dict=lambda state, strict: None)

                def window_probs(self, audio, sr):
                    seen.append(("regnet", len(audio)))
                    yield 0, np.array([0.6])

            (root / "regnet_model_best.pt").touch()
            with patch.object(score_field_test, "FieldModel", FakeFieldModel), \
                    patch("torch.load", return_value={}):
                supported, scores = regnet_scores(entries, species, root)
            self.assertEqual(supported, ["fantail"])
            self.assertEqual(len(scores), 2)

            class Recording:
                def __init__(self, analyzer, path, lat, lon, min_conf):
                    seen.append(("birdnet", path))
                    self.detections = [{"scientific_name": "Bird", "confidence": 0.7}]
                    self.min_conf = min_conf

                def analyze(self):
                    self.assertion = self.min_conf == 0.0
                    if not self.assertion:
                        raise ValueError("BirdNET scores were censored")

            birdnet = types.ModuleType("birdnetlib")
            birdnet.Recording = Recording
            analyzer = types.ModuleType("birdnetlib.analyzer")
            analyzer.Analyzer = lambda: object()
            with patch.dict(sys.modules, {"birdnetlib": birdnet, "birdnetlib.analyzer": analyzer}):
                from model_testing.scripts import evaluate_birdnet
                with patch.object(evaluate_birdnet, "SCIENTIFIC_TO_CODE", {"Bird": "code"}), \
                        patch.object(evaluate_birdnet, "SPECIES_MAPPING", {"code": "Fantail"}):
                    supported, scores = evaluate_birdnet.score_windows(entries, species)
            self.assertEqual(supported, ["fantail"])
            self.assertEqual(scores["0"]["fantail"], 0.7)

            kaytoo = types.ModuleType("kaytoo_infer")
            kaytoo.DefaultConfig = lambda **kwargs: object()
            kaytoo.ModelParameters = lambda **kwargs: object()
            kaytoo.Models = lambda **kwargs: object()

            def infer(audio_paths, models, model_idx, cores):
                seen.extend(("kaytoo", str(path)) for path in audio_paths)
                return pd.DataFrame({"File_Path": [str(path) for path in audio_paths],
                                     "code": [0.8, 0.2]})

            kaytoo.inference = infer
            namer = types.ModuleType("bird_naming_utils")
            namer.BirdNamer = lambda frame: object()
            (root / "bird_map.csv").write_text("name\nbird\n")
            mapping = root / "mapping.csv"
            mapping.write_text("CommonName,ExtraName,ListDOCBirds,eBird\nFantail,,,code\n")
            with patch.dict(sys.modules, {"kaytoo_infer": kaytoo, "bird_naming_utils": namer}):
                supported, scores = kaytoo_scores(entries, species, root, mapping)
            self.assertEqual(supported, ["fantail"])
            self.assertEqual(scores["1"]["fantail"], 0.2)
            self.assertEqual([item[1] for item in seen if item[0] == "birdnet"],
                             [str(path) for path in paths])
            self.assertEqual([item[1] for item in seen if item[0] == "kaytoo"],
                             [str(path) for path in paths])
            self.assertEqual([item[1] for item in seen if item[0] == "regnet"], [1000, 1000])

    def test_driver_writes_one_contract_for_all_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "validation", "test"):
                sf.write(root / f"{split}.wav", np.ones(1500, dtype=np.float32) * 0.1, 1000)
                folder = root / split
                folder.mkdir()
                (folder / "labels.json").write_text(json.dumps({
                    "categories": ["bird"],
                    "files": [{"filename": "one.npy", "source_file": str(root / f"{split}.wav"),
                               "class_names": ["bird"]}],
                }))
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "regnet_model_config.json").write_text(json.dumps({
                "model_type": "RegNet", "sample_rate": 1000, "window_seconds": 0.1,
                "hop_seconds": 0.1, "time_bins": 10,
            }))
            out = root / "output"
            calls = []

            def fake_run(command, check, cwd):
                name = Path(command[1]).stem.removeprefix("evaluate_")
                manifest = json.loads(Path(command[3]).read_text())
                calls.append((name, [entry["audio"] for entry in manifest["windows"]]))
                scores = {entry["id"]: {"bird": 0.8} for entry in manifest["windows"]}
                Path(command[4]).write_text(json.dumps({
                    "model": name, "supported": ["bird"], "scores": scores,
                }))

            arguments = [
                "score_field_test.py", "compare",
                "--validation", f"doc={root / 'validation'}", "--test", f"doc={root / 'test'}",
                "--train-manifest", str(root / "train/labels.json"), "--model-dir", str(model_dir),
                "--kaytoo-root", str(root), "--kaytoo-python", "python-kaytoo",
                "--birdnet-python", "python-birdnet", "--mapping", str(root / "map.csv"),
                "--output", str(out),
            ]
            def fake_regnet(entries, species, model_dir):
                calls.append(("regnet", [entry["audio"] for entry in entries]))
                return ["bird"], {entry["id"]: {"bird": 0.8} for entry in entries}

            with patch.object(sys, "argv", arguments), patch.object(
                score_field_test.subprocess, "run", side_effect=fake_run
            ), patch.object(score_field_test, "regnet_scores", side_effect=fake_regnet):
                score_field_test.comparison_main()
            self.assertEqual([name for name, _ in calls], ["regnet", "birdnet", "kaytoo"])
            self.assertTrue(all(paths == calls[0][1] for _, paths in calls))
            result = json.loads((out / "comparison.json").read_text())
            self.assertEqual(set(result["models"]), {"regnet", "birdnet", "kaytoo"})
            self.assertTrue(all(model["pooled"]["exact_match"] == 1
                                for model in result["models"].values()))

    def test_regnet_inference_with_synthetic_checkpoint_and_audio(self):
        import torch
        from model_testing.src.core.models import RegNetModel

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(RegNetModel(1, pretrained_path=None).state_dict(), root / "regnet_model_best.pt")
            (root / "regnet_model_config.json").write_text(json.dumps({
                "model_type": "RegNet", "model_name": "regnety_008", "num_classes": 1,
                "class_names": ["bird"], "sample_rate": 32000, "window_seconds": 0.064,
                "hop_seconds": 0.01, "time_bins": 128, "freq_bins": 64,
                "spec_transform": "Log", "spectrogram_params": {
                    "windowType": "Hamming", "sgType": "Standard",
                    "sgScale": "Mel Frequency", "nfilters": 64,
                    "mean_normalise": False, "equal_loudness": False,
                },
            }))
            path = root / "audio.wav"
            samples = np.random.default_rng(42).normal(0, 0.01, 42752).astype(np.float32)
            sf.write(path, samples, 32000, subtype="FLOAT")
            old_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                supported, scores = regnet_scores(
                    [{"id": "window", "audio": str(path)}], {"bird"}, root
                )
            finally:
                torch.set_num_threads(old_threads)
            self.assertEqual(supported, ["bird"])
            self.assertTrue(0 <= scores["window"]["bird"] <= 1)

if __name__ == "__main__":
    unittest.main()
