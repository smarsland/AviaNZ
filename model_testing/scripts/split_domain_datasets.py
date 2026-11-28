#!/usr/bin/env python3
"""Create independent recording-level splits for DOC, AviaNZ and field data."""

import argparse
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from model_testing.src.data.data_pipeline import get_doc_recording_group
from model_testing.src.core.config import FIELD_RECORDINGS_DIR


def split_groups(entries, group_for_entry, test_fraction, validation_fraction, seed):
    if not 0 < test_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Test and validation fractions must both be between 0 and 1")
    if test_fraction + validation_fraction >= 1:
        raise ValueError("Test and validation fractions must add up to less than 1")

    groups = defaultdict(list)
    class_groups = defaultdict(set)
    for entry in entries:
        group = group_for_entry(entry)
        if not group:
            raise ValueError(f"Missing recording group: {entry}")
        groups[group].append(entry)
        for label in entry["class_names"]:
            class_groups[label].add(group)
    if len(groups) < 3:
        raise ValueError("At least three recording groups are required")

    n_test = math.ceil(len(groups) * test_fraction)
    n_validation = math.ceil(len(groups) * validation_fraction)
    if n_test + n_validation >= len(groups):
        raise ValueError("Requested fractions leave no recording groups for training")

    order = sorted(groups)
    random.Random(seed).shuffle(order)
    reserved = set()
    partitions = {}
    for split, count in (("test", n_test), ("validation", n_validation)):
        selected = []
        for group in order:
            if group in reserved:
                continue
            labels = {label for entry in groups[group] for label in entry["class_names"]}
            if any(not (class_groups[label] - reserved - {group}) for label in labels):
                continue
            selected.append(group)
            reserved.add(group)
            if len(selected) == count:
                break
        if len(selected) != count:
            raise ValueError(
                f"The seeded split could not reserve {count} {split} recording groups "
                "while retaining every represented class in training; try another seed "
                "or fractions, or add recordings"
            )
        partitions[split] = [entry for group in selected for entry in groups[group]]
    partitions["train"] = [
        entry for group in order if group not in reserved for entry in groups[group]
    ]
    return partitions


def load_dataset(folder):
    folder = Path(folder).resolve()
    with open(folder / "labels.json") as handle:
        labels = json.load(handle)
    if not labels.get("files") or "categories" not in labels:
        raise ValueError(f"Empty or invalid dataset: {folder}")
    names = set()
    for entry in labels["files"]:
        name = entry["filename"]
        if Path(name).name != name or name in names:
            raise ValueError(f"Invalid or duplicate sample filename in {folder}: {name}")
        names.add(name)
        if not entry.get("source_file") or not isinstance(entry.get("class_names"), list):
            raise ValueError(f"Missing source_file or class_names in {folder}: {name}")
        if not os.path.isabs(entry["source_file"]):
            raise ValueError(f"source_file must be an absolute path in {folder}: {name}")
        if not set(entry["class_names"]).issubset(labels["categories"]):
            raise ValueError(f"Sample labels missing from categories in {folder}: {name}")
        if not (folder / "data" / name).is_file():
            raise FileNotFoundError(f"Missing spectrogram: {folder / 'data' / name}")
    return folder, labels


def load_field(folder):
    folder = Path(folder).resolve()
    entries = []
    for wav in sorted(folder.glob("*.wav")):
        annotation = folder / "HandAnnotations" / f"{wav.name}.data"
        if not annotation.is_file():
            raise FileNotFoundError(f"Missing field annotation: {annotation}")
        with open(annotation) as handle:
            segments = json.load(handle)[1:]
        labels = sorted({
            label["species"]
            for segment in segments
            for label in segment[4]
            if label["species"] != "Don't Know"
        })
        entries.append({
            "filename": wav.name,
            "source_file": str(wav),
            "class_names": labels,
        })
    if not entries:
        raise ValueError(f"No field WAV recordings found in {folder}")
    return folder, entries


def source_key(entry):
    return os.path.realpath(entry["source_file"])


def doc_group(entry):
    source = source_key(entry)
    if any(part in source for part in (
        "DOC_001_Tier1", "DOC_002_DuncanBayParinga", "DOC_003_XenoCanto"
    )):
        return get_doc_recording_group(source)
    return source


def write_dataset_splits(folder, labels, splits, output):
    for split, entries in splits.items():
        target = output / split
        data = target / "data"
        data.mkdir(parents=True)
        audio = folder / "audio"
        for entry in entries:
            os.symlink(folder / "data" / entry["filename"], data / entry["filename"])
            wav_name = Path(entry["filename"]).with_suffix(".wav").name
            if (audio / wav_name).is_file():
                (target / "audio").mkdir(exist_ok=True)
                os.symlink(audio / wav_name, target / "audio" / wav_name)
        result = dict(labels)
        result["files"] = entries
        result["dataset"] = f"{labels.get('dataset', folder.name)}_{split}"
        result["split_species_counts"] = dict(sorted(Counter(
            label for entry in entries for label in entry["class_names"]
        ).items()))
        with open(target / "labels.json", "x") as handle:
            json.dump(result, handle, indent=2)


def write_field_splits(folder, splits, output):
    for split, entries in splits.items():
        target = output / split
        annotations = target / "HandAnnotations"
        annotations.mkdir(parents=True)
        for entry in entries:
            name = entry["filename"]
            os.symlink(folder / name, target / name)
            os.symlink(
                folder / "HandAnnotations" / f"{name}.data",
                annotations / f"{name}.data",
            )
        with open(target / "recordings.json", "x") as handle:
            json.dump(entries, handle, indent=2)


def build_main():
    parser = argparse.ArgumentParser(
        description="Prepare DOC and AviaNZ audio for domain splitting",
        epilog="Malformed annotations, out-of-bounds segments and unrecognized AviaNZ "
               "audio files are skipped with warnings. "
               "AviaNZ WAV scans are cached for 24 hours; set AVIANZ_WAV_SCAN_CACHE_HOURS=0 "
               "to rescan.",
    )
    parser.add_argument("--doc-raw", required=True)
    parser.add_argument("--avianz-raw", action="append", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-per-species", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--exclude-dir", action="append",
                        help="Exclude recordings under this directory from the AviaNZ scan")
    args = parser.parse_args(sys.argv[2:])
    from model_testing.src.data.dataset_builder import build_domain_sources
    build_domain_sources(args.doc_raw, args.avianz_raw, args.mapping, args.output,
                         args.max_per_species, args.seed, args.exclude_dir or [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.epilog = "Use 'build --help' to prepare datasets from raw DOC and AviaNZ audio."
    parser.add_argument("--doc", required=True, help="Prepared DOC dataset folder")
    parser.add_argument("--avianz", required=True, help="Prepared AviaNZ dataset folder")
    parser.add_argument(
        "--field", default=FIELD_RECORDINGS_DIR,
        help=f"WAVs and HandAnnotations folder (default: {FIELD_RECORDINGS_DIR})",
    )
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--test-fraction", required=True, type=float)
    parser.add_argument("--validation-fraction", required=True, type=float)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()

    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    doc_dir, doc = load_dataset(args.doc)
    avianz_dir, avianz = load_dataset(args.avianz)
    field_dir, field = load_field(args.field)
    sources = {
        "doc": {source_key(entry) for entry in doc["files"]},
        "avianz": {source_key(entry) for entry in avianz["files"]},
        "field": {source_key(entry) for entry in field},
    }
    for first, second in (("doc", "avianz"), ("doc", "field"), ("avianz", "field")):
        overlap = sources[first] & sources[second]
        if overlap:
            raise ValueError(f"Source recordings overlap between {first} and {second}: {sorted(overlap)[:5]}")
    if doc.get("spectrogram_config") != avianz.get("spectrogram_config"):
        raise ValueError("DOC and AviaNZ spectrogram configurations differ")
    if not doc.get("spectrogram_config"):
        raise ValueError("DOC and AviaNZ datasets must record spectrogram_config")

    split_args = (args.test_fraction, args.validation_fraction, args.seed)
    doc_splits = split_groups(doc["files"], doc_group, *split_args)
    avianz_splits = split_groups(avianz["files"], source_key, *split_args)
    field_splits = split_groups(field, source_key, *split_args)

    output.mkdir(parents=True)
    write_dataset_splits(doc_dir, doc, doc_splits, output / "doc")
    write_dataset_splits(avianz_dir, avianz, avianz_splits, output / "avianz")
    write_field_splits(field_dir, field_splits, output / "field")
    for name, splits in (("doc", doc_splits), ("avianz", avianz_splits), ("field", field_splits)):
        print(f"{name}: " + ", ".join(f"{key}={len(splits[key])}" for key in ("train", "validation", "test")))
    print("Inspect per-split species coverage before training; rare species may be absent from evaluation.")
    print("Cross-dataset source paths were checked; renamed or copied recordings require additional provenance checks.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build_main()
    else:
        main()
