#!/usr/bin/env python3
"""
Score a trained model against hand-labelled field recordings.

This mirrors the app's inference path exactly (src/core/nn_segmenter.py):
sliding non-overlapping time_bins windows, RMS audio normalisation, mel
spectrogram, optional fg/bg self-reconstruction, sigmoid + kbird max-k
normalisation, then per-class thresholds.

A model window scores a hit for a GT segment if it temporally overlaps the
segment and assigns that class a probability >= the operating threshold.

Usage:
    python3 scripts/score_field_test.py \
        model_testing/selected_models/regnet_combined_bgprob50

    # multiple models, flat 0.5 instead of tuned thresholds
    python3 scripts/score_field_test.py <model_dir> [<model_dir>...] --flat 0.5

    # restrict which GT species are scored
    python3 scripts/score_field_test.py <model_dir> --only chaffinch,blackbird
"""

import argparse
import glob
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src.core.spectrogram import Spectrogram
from src.core.audio_data import AudioData
from src.models import inference, model_loader
from model_testing.src.core.config import FIELD_RECORDINGS_DIR
from model_testing.src.data.data_pipeline import GT_TO_MODEL
from model_testing.src.data.normalizer import split_spectrogram_components, normalize_spectrogram
from model_testing.src.evaluation.evaluation_utils import normalize_label, score_comparison
from model_testing.scripts.build_domain_training_sets import xeno_id
from model_testing.scripts.split_domain_datasets import doc_group

FIELD_DIR = Path(FIELD_RECORDINGS_DIR)

def load_field_annotations(field_dir):
    """Return {wav_basename: [(start, end, [gt_label, ...]), ...]}."""
    out = {}
    for wav in sorted(glob.glob(str(field_dir / '*.wav'))):
        name = os.path.basename(wav)
        data_file = field_dir / 'HandAnnotations' / f'{name}.data'
        if not data_file.exists():
            raise FileNotFoundError(f'Missing field annotation: {data_file}')
        with open(data_file) as handle:
            segs = json.load(handle)[1:]
        out[name] = [(s[0], s[1], [lab['species'] for lab in s[4]]) for s in segs]
    return out


class FieldModel:
    """Load a model_testing model and run app-parity windowed inference."""

    def __init__(self, model_dir, window_rms=False):
        self.model_dir = Path(model_dir)
        stem = self._find_stem()
        with open(self.model_dir / f'{stem}_config.json') as f:
            self.config = json.load(f)
        self.class_names = self.config['class_names']
        self.class_idx = {c: i for i, c in enumerate(self.class_names)}
        self.model = model_loader.loadModel(stem, str(self.model_dir)).eval()

        self.sample_rate = self.config.get('sample_rate', 32000)
        self.window_width = int(self.config.get('window_seconds', 0.064) * self.sample_rate)
        self.incr = int(self.config.get('hop_seconds', 0.01) * self.sample_rate)
        self.time_bins = self.config.get('time_bins', 1024)
        self.freq_bins = self.config.get('freq_bins', 224)
        self.spec_params = self.config.get('spectrogram_params', {})
        self.fg_bg_swap = self.config.get('fg_bg_swap', False)
        self.bg_subtract = self.config.get('bg_subtract', False)
        self.use_deltas = self.config.get('use_deltas', False)
        self.kbird_prior = self.config.get('kbird_prior', 0.0)
        self.window_rms = window_rms

        thresh_path = self.model_dir / 'thresholds_combined.csv'
        self.thresholds = None
        if thresh_path.exists():
            df = pd.read_csv(thresh_path)
            self.thresholds = dict(zip(df['class'], df['threshold'].astype(float)))

    def _find_stem(self):
        for cfg in glob.glob(str(self.model_dir / '*_config.json')):
            stem = os.path.basename(cfg).replace('_config.json', '')
            for cand in (stem + '_best.pt', stem + '.pt', stem + '.pth'):
                if (self.model_dir / cand).exists():
                    return stem
        raise FileNotFoundError(f'No model weights found in {self.model_dir}')

    def window_probs(self, audio, sr):
        """Yield (start_s, prob_vector) per non-overlapping window."""
        audio = np.asarray(audio, dtype=np.float64)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != self.sample_rate:
            import resampy
            audio = resampy.resample(audio, sr, self.sample_rate)
            sr = self.sample_rate
        if not self.window_rms:
            rms = np.sqrt(np.mean(audio ** 2))
            if rms > 1e-8:
                audio = audio / rms * 0.1

        clip_len = (self.time_bins - 1) * self.incr + self.window_width
        hop = self.time_bins * self.incr

        for s0 in range(0, len(audio) - self.window_width, hop):
            clip = audio[s0:s0 + clip_len]
            if len(clip) <= self.window_width:
                break
            if self.window_rms:
                rms = np.sqrt(np.mean(clip ** 2))
                if rms > 1e-8:
                    clip = clip / rms * 0.1
            sp = Spectrogram(self.window_width, self.incr)
            sp.audio_data = AudioData(data=clip, sample_rate=sr, sample_format='float32',
                                      sample_size=32, channels=1)
            sp.spectrogram(
                window_width=self.window_width, incr=self.incr,
                window=self.spec_params.get('windowType', 'Hamming'),
                sgType=self.spec_params.get('sgType', 'Standard'),
                sgScale=self.spec_params.get('sgScale', 'Mel Frequency'),
                nfilters=self.spec_params.get('nfilters', 224),
                mean_normalise=self.spec_params.get('mean_normalise', False),
                equal_loudness=self.spec_params.get('equal_loudness', False),
                onesided=True)

            raw = np.rot90(sp.sg).copy()
            fb = min(self.freq_bins, raw.shape[0])
            if self.fg_bg_swap:
                comp = split_spectrogram_components(raw[:fb], stochastic=False)
                combined = comp['norm_bg'].copy()
                combined[comp['fg_mask']] += comp['fg_diff'][comp['fg_mask']]
                raw[:fb] = np.clip(
                    combined * (comp['true_sigma'] + 1e-8) + comp['true_mu'], 0, None)

            proc = np.log(np.maximum(raw[:fb], 0.0) + 1e-7).astype(np.float32)
            if self.bg_subtract:
                proc = normalize_spectrogram(proc)
            x = np.zeros((fb, self.time_bins), dtype=np.float32)
            n = min(proc.shape[1], self.time_bins)
            x[:, :n] = proc[:, :n]
            if self.use_deltas:
                from model_testing.src.data.data_utils import SpectrogramDataset
                d1 = SpectrogramDataset._compute_delta(x)
                d2 = SpectrogramDataset._compute_delta(d1)
                x = np.stack([x, d1, d2], axis=-1).reshape(1, fb, self.time_bins, 3)
                x = np.transpose(x, (0, 3, 1, 2))
            else:
                x = x.reshape(1, fb, self.time_bins, 1)

            probs = torch.sigmoid(
                torch.from_numpy(inference.predict_batch(self.model, x)[0])).numpy()
            if self.kbird_prior > 0:
                total = max(float(probs.sum()), 1e-7)
                probs = np.clip(probs / max(total / self.kbird_prior, 1.0), 0.0, 1.0)
            yield s0 / sr, probs


def score_model(model_dir, gt_by_file, flat=None, only=None, field_dir=FIELD_DIR,
                window_rms=False):
    """Return (per-GT recall stats, FP counts, window count) for one model."""
    fm = FieldModel(model_dir, window_rms=window_rms)
    cidx = fm.class_idx

    def threshold_for(cls):
        if flat is not None:
            return flat
        if fm.thresholds is None:
            return 0.5
        return fm.thresholds.get(cls, 1.0)

    stats = defaultdict(lambda: {'pos': 0, 'hit': 0, 'top1': 0})
    recording_stats = {}
    unsupported = defaultdict(int)
    fp_counts = defaultdict(int)
    n_windows = 0

    only = set(only) if only else None

    for wav_name, gts in gt_by_file.items():
        file_stats = defaultdict(lambda: {'pos': 0, 'hit': 0, 'top1': 0})
        audio, sr = sf.read(str(field_dir / wav_name))
        starts, prob_rows = [], []
        for st, probs in fm.window_probs(audio, sr):
            starts.append(st)
            prob_rows.append(probs)
        if not starts:
            continue
        prob_rows = np.stack(prob_rows)
        n_windows += len(starts)
        win_len = fm.time_bins * fm.incr / fm.sample_rate

        for si, st in enumerate(starts):
            en = st + win_len
            active = set()
            for g0, g1, names in gts:
                if g0 < en and g1 > st:
                    for nm in names:
                        active.update(GT_TO_MODEL.get(nm, []))
            for ci, cname in enumerate(fm.class_names):
                if prob_rows[si][ci] >= threshold_for(cname) and cname not in active:
                    fp_counts[cname] += 1

        for g0, g1, names in gts:
            mapped = [mc for nm in names for mc in GT_TO_MODEL.get(nm, []) if mc in cidx]
            if not mapped:
                for name in names:
                    unsupported[name] += 1
                continue
            key = '|'.join(sorted(set(names)))
            if only and not any(mc in only for mc in mapped):
                continue
            stats[key]['pos'] += 1
            file_stats[key]['pos'] += 1
            best = {mc: 0.0 for mc in mapped}
            top1_hit = False
            for si, st in enumerate(starts):
                en = st + win_len
                if not (g0 < en and g1 > st):
                    continue
                for mc in mapped:
                    best[mc] = max(best[mc], prob_rows[si][cidx[mc]])
                if fm.class_names[int(np.argmax(prob_rows[si]))] in mapped:
                    top1_hit = True
            if any(best[mc] >= threshold_for(mc) for mc in mapped):
                stats[key]['hit'] += 1
                file_stats[key]['hit'] += 1
            stats[key]['top1'] += int(top1_hit)
            file_stats[key]['top1'] += int(top1_hit)
        recording_stats[wav_name] = dict(file_stats)

    return fm, stats, fp_counts, n_windows, recording_stats, unsupported


def regnet_scores(entries, species, model_dir):
    model = FieldModel(model_dir, window_rms=True)
    if model.config["spec_transform"] != "Log":
        raise ValueError("Shared RegNet inference requires a Log spectrogram transform")
    model_dir = Path(model_dir)
    checkpoint = next(
        (model_dir / name for name in
         ("regnet_model.pth", "regnet_model_best.pt", "regnet_model.pt")
         if (model_dir / name).is_file()),
        None,
    )
    if checkpoint is None:
        raise FileNotFoundError(f"No RegNet checkpoint in {model_dir}")
    model.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True),
                                strict=True)
    names = [normalize_label(name) for name in model.class_names]
    if len(set(names)) != len(names):
        raise ValueError("Model class names are not unique after normalization")
    indices = {name: index for index, name in enumerate(names) if name in species}
    scores = {}
    for entry in entries:
        audio, sr = sf.read(entry["audio"], dtype="float32")
        windows = list(model.window_probs(audio, sr))
        if len(windows) != 1:
            raise ValueError(f"Expected one RegNet window for {entry['audio']}, got {len(windows)}")
        values = windows[0][1]
        scores[entry["id"]] = {name: float(values[index]) for name, index in indices.items()}
    return sorted(indices), scores


def parse_datasets(values):
    datasets = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in datasets:
            raise ValueError(f"Expected a unique DOMAIN=DATASET: {value}")
        datasets[name] = Path(path).resolve()
    return datasets


def read_entries(datasets, partition):
    entries = []
    for domain, folder in datasets.items():
        with open(folder / "labels.json") as handle:
            manifest = json.load(handle)
        categories = [normalize_label(label) for label in manifest["categories"]]
        if len(set(categories)) != len(categories):
            raise ValueError(f"Duplicate normalized categories: {folder}")
        filenames = set()
        for sample in manifest["files"]:
            filename = sample["filename"]
            if Path(filename).name != filename or filename in filenames:
                raise ValueError(f"Invalid or duplicate filename: {filename}")
            filenames.add(filename)
            source = Path(sample["source_file"])
            if not source.is_absolute() or not source.is_file():
                raise FileNotFoundError(f"Missing absolute source audio: {source}")
            labels = sorted({normalize_label(label) for label in sample["class_names"]})
            if not set(labels).issubset(categories):
                raise ValueError(f"Unknown sample label: {filename}")
            if ("start_time" in sample) != ("end_time" in sample):
                raise ValueError(f"Incomplete segment times: {filename}")
            entries.append({
                "id": f"{len(entries):08d}", "partition": partition, "domain": domain,
                "labels": labels, "annotated_species": categories,
                "source_file": str(source.resolve()),
                "source_filename": filename,
                "start_time": sample.get("start_time"), "end_time": sample.get("end_time"),
            })
        if not manifest["files"]:
            raise ValueError(f"Empty dataset: {folder}")
    return entries


def check_disjoint(validation, test, train_manifest):
    with open(train_manifest) as handle:
        train = json.load(handle)["files"]
    groups = []
    ids = []
    for entries in (train, validation, test):
        if not entries:
            raise ValueError("Training, validation and test must not be empty")
        for entry in entries:
            if not Path(entry["source_file"]).is_absolute():
                raise ValueError("All source_file paths must be absolute")
        groups.append({doc_group(entry) for entry in entries})
        ids.append({xeno_id(os.path.realpath(entry["source_file"])) for entry in entries} - {None})
    for first, second in ((0, 1), (0, 2), (1, 2)):
        if groups[first] & groups[second] or ids[first] & ids[second]:
            raise ValueError("Training, validation and test recording groups or Xeno-canto IDs overlap")
    for entries in (validation, test):
        domains = {entry["domain"] for entry in entries}
        grouped = {domain: [entry for entry in entries if entry["domain"] == domain]
                   for domain in domains}
        for first in sorted(domains):
            for second in sorted(name for name in domains if name > first):
                first_groups = {doc_group(entry) for entry in grouped[first]}
                second_groups = {doc_group(entry) for entry in grouped[second]}
                first_ids = {xeno_id(entry["source_file"]) for entry in grouped[first]} - {None}
                second_ids = {xeno_id(entry["source_file"]) for entry in grouped[second]} - {None}
                if first_groups & second_groups or first_ids & second_ids:
                    raise ValueError(f"Recording overlap between domains {first} and {second}")


def materialize(entries, output, config):
    sample_rate = config["sample_rate"]
    frame = int(config["window_seconds"] * sample_rate)
    hop = int(config["hop_seconds"] * sample_rate)
    duration = ((config["time_bins"] - 1) * hop + frame) / sample_rate
    audio_dir = output / "audio"
    audio_dir.mkdir()
    for entry in entries:
        info = sf.info(entry["source_file"])
        start = entry["start_time"] if entry["start_time"] is not None else 0
        end = entry["end_time"] if entry["end_time"] is not None else info.frames / info.samplerate
        if not 0 <= start < end <= info.frames / info.samplerate:
            raise ValueError(f"Invalid source segment: {entry['source_file']}")
        first = int(start * info.samplerate)
        last = int(end * info.samplerate)
        max_frames = int(duration * info.samplerate)
        cropped = last - first > max_frames
        if cropped:
            first += (last - first - max_frames) // 2
            last = first + max_frames
        audio, sr = sf.read(entry["source_file"], start=first, stop=last, dtype="float32")
        if len(audio) <= int(config["window_seconds"] * sr):
            raise ValueError(f"Audio window too short: {entry['source_file']}")
        path = audio_dir / f"{entry['id']}.wav"
        sf.write(path, audio, sr, subtype="FLOAT")
        entry.update({
            "audio": str(path.resolve()), "window_start": first / sr,
            "window_end": last / sr, "center_cropped": cropped,
        })


def comparison_main():
    parser = argparse.ArgumentParser(description="Compare models on identical labelled audio windows")
    parser.add_argument("--validation", action="append", required=True, metavar="DOMAIN=DATASET")
    parser.add_argument("--test", action="append", required=True, metavar="DOMAIN=DATASET")
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--kaytoo-root", required=True)
    parser.add_argument("--kaytoo-python", required=True)
    parser.add_argument("--birdnet-python", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(sys.argv[2:])

    validation = parse_datasets(args.validation)
    test = parse_datasets(args.test)
    if set(validation) != set(test):
        raise ValueError("Validation and test must have the same domain names")
    val_entries = read_entries(validation, "validation")
    test_entries = read_entries(test, "test")
    for index, entry in enumerate(test_entries, len(val_entries)):
        entry["id"] = f"{index:08d}"
    check_disjoint(val_entries, test_entries, args.train_manifest)
    model_dir = Path(args.model_dir).resolve()
    configs = sorted(model_dir.glob("*_config.json"))
    if len(configs) != 1 or configs[0].name != "regnet_model_config.json":
        raise ValueError("Expected exactly one regnet_model_config.json in the model directory")
    with open(configs[0]) as handle:
        config = json.load(handle)
    if config["model_type"].lower() != "regnet":
        raise ValueError("The model configuration is not for RegNet")
    output = Path(args.output).resolve()
    output.mkdir()
    entries = val_entries + test_entries
    materialize(entries, output, config)
    manifest_path = output / "windows.json"
    with open(manifest_path, "x") as handle:
        coverage = {
            f"{entry['partition']}/{entry['domain']}": entry["annotated_species"]
            for entry in entries
        }
        windows = [{key: value for key, value in entry.items() if key != "annotated_species"}
                   for entry in entries]
        json.dump({"annotation_coverage": coverage, "windows": windows}, handle, indent=2)

    species = {label for entry in entries for label in entry["labels"]}
    supported, scores = regnet_scores(entries, species, model_dir)
    predictions = {"model": "regnet", "supported": supported, "scores": scores}
    with open(output / "regnet_scores.json", "x") as handle:
        json.dump(predictions, handle)
    results = {"regnet": score_comparison(entries, predictions)}
    models = (
        ("birdnet", args.birdnet_python, []),
        ("kaytoo", args.kaytoo_python, ["--kaytoo-root", str(Path(args.kaytoo_root).resolve()),
                                        "--mapping", str(Path(args.mapping).resolve())]),
    )
    for name, python, extra in models:
        prediction_path = output / f"{name}_scores.json"
        worker = Path(__file__).with_name(f"evaluate_{name}.py")
        subprocess.run([python, str(worker), "score-windows", str(manifest_path),
                        str(prediction_path), *extra], check=True, cwd=REPO_ROOT)
        with open(prediction_path) as handle:
            predictions = json.load(handle)
        if predictions["model"] != name:
            raise ValueError(f"Unexpected model in {prediction_path}")
        results[name] = score_comparison(entries, predictions)
    with open(output / "comparison.json", "x") as handle:
        json.dump({
            "protocol": {
                "windows": "same center-cropped source audio for all models",
                "vocabulary": "all species observed in test labels",
                "annotation_coverage": "score a species only where it is in the dataset categories",
                "thresholds": "per-model per-species validation F1; 0.5 without validation positives",
                "unmapped": "always negative; reported separately from mapped species",
                "score_aggregation": "RegNet single window; BirdNET and Kaytoo maximum over chunks",
                "probabilities": {
                    "regnet": "sigmoid logits followed by configured k-bird normalization",
                    "birdnet": "detection confidence, no geographic filter, minimum confidence 0",
                    "kaytoo": "model-provided species probabilities",
                },
                "warning": "Crop-level labels are inherited from the original labelled clip.",
            },
            "inputs": {
                "validation": {name: str(path) for name, path in validation.items()},
                "test": {name: str(path) for name, path in test.items()},
                "train_manifest": str(Path(args.train_manifest).resolve()),
                "model_dir": str(model_dir),
                "regnet_config": config,
                "kaytoo_root": str(Path(args.kaytoo_root).resolve()),
                "mapping": str(Path(args.mapping).resolve()),
            },
            "models": results,
        }, handle, indent=2, allow_nan=False)
    print(f"Shared comparison saved to {output / 'comparison.json'}")
    print("Inspect cropped-window labels and unmapped species before interpreting results.")



def field_main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Use 'compare --help' for the shared model comparison.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model_dirs', nargs='+', help='Model dir(s) with *_config.json + weights')
    parser.add_argument('--field-dir', type=Path, default=FIELD_DIR,
                        help=f'Field recording directory containing WAVs and HandAnnotations (default: {FIELD_DIR})')
    parser.add_argument('--flat', type=float, default=None,
                        help='Use this flat threshold for all classes instead of thresholds_combined.csv')
    parser.add_argument('--only', type=str, default=None,
                        help='Comma-separated model class names to restrict scoring')
    parser.add_argument('--output', type=Path,
                        help='Write scoring results to JSON (one model only)')
    parser.add_argument('--window-rms', action='store_true',
                        help='Normalize each window like the field training processor')
    args = parser.parse_args()

    if args.output and len(args.model_dirs) != 1:
        parser.error('--output requires exactly one model')
    field_dir = args.field_dir
    gt_by_file = load_field_annotations(field_dir)
    if not gt_by_file:
        raise ValueError(f'No annotated field recordings found in {field_dir}')
    n_segs = sum(len(v) for v in gt_by_file.values())
    print(f'Field test: {len(gt_by_file)} files, {n_segs} annotated segments '
          f'from {field_dir}')
    if args.flat is not None:
        print(f'Using FLAT threshold {args.flat} for all classes')

    for model_dir in args.model_dirs:
        fm, stats, fp_counts, n_windows, recording_stats, unsupported = score_model(
            model_dir, gt_by_file, flat=args.flat,
            only=args.only.split(',') if args.only else None,
            field_dir=field_dir, window_rms=args.window_rms)

        if args.flat is not None:
            mode = f'flat {args.flat}'
        elif fm.thresholds is not None:
            mode = 'tuned thresholds'
        else:
            mode = 'FLAT 0.5 - thresholds_combined.csv MISSING, run compute_combined_thresholds.py first!'
        print(f'\n{"=" * 60}\n{fm.model_dir.name}  ({mode}, {n_windows} windows)\n{"=" * 60}')
        print(f'{"GT species":45s} {"n":>4s} {"recall":>8s} {"top1":>6s}')
        for key in sorted(stats, key=lambda k: -stats[k]['pos']):
            s = stats[key]
            print(f'{key:45s} {s["pos"]:>4d} {s["hit"] / s["pos"]:>8.2f} '
                  f'{s["top1"] / s["pos"]:>6.2f}')

        # overall recall over all scored GT segments
        tot = sum(s['pos'] for s in stats.values())
        hit = sum(s['hit'] for s in stats.values())
        t1 = sum(s['top1'] for s in stats.values())
        if tot:
            print(f'\n{"OVERALL":45s} {tot:>4d} {hit / tot:>8.2f} {t1 / tot:>6.2f}')

        print('\nTop alerts outside mapped annotations (not necessarily false positives):')
        for c, n in sorted(fp_counts.items(), key=lambda kv: -kv[1])[:10]:
            thr = args.flat if args.flat is not None else (fm.thresholds or {}).get(c, 0.5)
            print(f'  {c:30s} {n:>5d}  (thr={thr:.3f})')
        if unsupported:
            print(f'\nSegments with no supported mapped class: {dict(unsupported)}')
        if args.output:
            if not n_windows:
                raise ValueError('No field windows were scored')
            with open(args.output, 'x') as handle:
                json.dump({
                    'model': str(fm.model_dir),
                    'field_dir': str(field_dir),
                    'threshold_mode': mode,
                    'windows': n_windows,
                    'segments_by_label': dict(stats),
                    'segments_by_recording': recording_stats,
                    'unsupported_labels': dict(unsupported),
                    'alerts_outside_annotations': dict(fp_counts),
                }, handle, indent=2)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'compare':
        comparison_main()
    else:
        field_main()
