#!/usr/bin/env python3
"""Prepare and assemble domain experiment datasets."""

import argparse
import ast
import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from model_testing.scripts.split_domain_datasets import doc_group, load_dataset, source_key
from model_testing.src.core import config
from model_testing.src.data.data_pipeline import GT_TO_MODEL
from model_testing.src.data.spectrogram_utils import (
    make_spec_processor, trim_spectrogram_to_length,
)


def xeno_id(source):
    match = re.search(r"(?i)(?:^|[^a-z])xc(\d+)(?:[^0-9]|$)", Path(source).name)
    if match:
        return match.group(1).lstrip("0") or "0"
    if "DOC_003_XenoCanto" in source:
        match = re.search(r"_(\d+)(?:_\d+)?\.[^.]+$", Path(source).name)
        if match:
            return match.group(1).lstrip("0") or "0"
    return None


def check_disjoint(partitions):
    for domain, splits in partitions.items():
        group_fn = doc_group if domain == "doc" else source_key
        groups = {
            split: {group_fn(entry) for entry in labels["files"]}
            for split, (_, labels) in splits.items()
        }
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
            overlap = groups[first] & groups[second]
            if overlap:
                raise ValueError(f"{domain} {first}/{second} recording overlap: {sorted(overlap)[:5]}")
    for split1 in ("train", "validation", "test"):
        for split2 in ("train", "validation", "test"):
            first = {source_key(e) for e in partitions["doc"][split1][1]["files"]}
            second = {source_key(e) for e in partitions["avianz"][split2][1]["files"]}
            if first & second:
                raise ValueError("DOC and AviaNZ source paths overlap")


def create_dataset(inputs, output, categories, spec_config):
    data = output / "data"
    data.mkdir(parents=True)
    entries = []
    for folder, labels in inputs:
        if labels.get("spectrogram_config") != spec_config:
            raise ValueError(f"Spectrogram configuration differs: {folder}")
        for entry in labels["files"]:
            name = f"file_{len(entries):08d}.npy"
            sample = dict(entry)
            sample["filename"] = name
            os.symlink((folder / "data" / entry["filename"]).resolve(), data / name)
            entries.append(sample)
    if not entries:
        raise ValueError(f"No training or validation entries for {output}")
    with open(output / "labels.json", "x") as handle:
        json.dump({
            "dataset": str(output.name),
            "files": entries,
            "categories": categories,
            "num_classes": len(categories),
            "spectrogram_config": spec_config,
            "source_datasets": [str(folder) for folder, _ in inputs],
        }, handle, indent=2)


def target_codes(mapping_path, labels_paths):
    categories = set()
    for path in labels_paths:
        with open(path) as handle:
            categories.update(json.load(handle)["categories"])
    categories = {name.strip().lower() for name in categories}
    aliases = {
        "tui/bellbird": {"tui", "bellbird"},
        "kaka": {"new zealand kaka"},
    }
    for name in list(categories):
        categories.update(aliases.get(name, set()))

    codes = set()
    with open(mapping_path, newline="") as handle:
        for row in csv.DictReader(handle):
            names = {
                row[key].strip().lower()
                for key in ("CommonName", "ExtraName", "ListDOCBirds")
                if row.get(key)
            }
            if names & categories and row.get("eBird"):
                codes.add(row["eBird"].strip().lower())
    return codes


def select_recordings(root, metadata, excluded_codes):
    root = Path(root).resolve()
    audio_root = (root / "train_audio").resolve()
    selected = []
    seen = set()
    excluded = 0
    with open(metadata, newline="") as handle:
        rows = csv.DictReader(handle)
        required = {"primary_label", "secondary_labels", "filename"}
        if not required.issubset(rows.fieldnames or []):
            raise ValueError(f"Metadata must contain {sorted(required)}")
        for row in rows:
            primary = row["primary_label"].strip().lower()
            secondary = ast.literal_eval(row["secondary_labels"])
            if not primary or not isinstance(secondary, list) or not all(
                isinstance(code, str) for code in secondary
            ):
                raise ValueError(f"Invalid BirdCLEF labels for {row['filename']}")
            codes = {primary} | {code.strip().lower() for code in secondary}
            if codes & excluded_codes:
                excluded += 1
                continue
            path = (audio_root / row["filename"]).resolve()
            if not path.is_relative_to(audio_root) or not path.is_file():
                raise FileNotFoundError(f"Invalid or missing training audio: {row['filename']}")
            if path in seen:
                raise ValueError(f"Duplicate metadata audio path: {path}")
            seen.add(path)
            selected.append((path, primary, sorted(codes - {primary})))
    if not selected:
        raise ValueError("No BirdCLEF recordings remain after filtering")
    return selected, excluded


def birdclef_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("birdclef_root")
    parser.add_argument("output")
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--target-labels", nargs="+", required=True)
    args = parser.parse_args(sys.argv[2:])
    prepare_birdclef(args.birdclef_root, args.output, args.mapping, args.target_labels)


def prepare_birdclef(birdclef_root, output, mapping, target_labels):
    root = Path(birdclef_root)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a new path: {output}")
    codes = target_codes(mapping, target_labels)
    if not codes:
        raise ValueError("No target species resolved to eBird codes; check the mapping")
    recordings, excluded = select_recordings(root, root / "train.csv", codes)

    processor = make_spec_processor()
    data = output / "data"
    data.mkdir(parents=True)
    entries = []
    for audio, primary, secondary in recordings:
        sg = processor.process_audio_file(str(audio))
        if sg is None:
            raise RuntimeError(f"Failed to process {audio}; incomplete output at {output}")
        if sg.shape[1] > config.DEFAULT_TIME_BINS:
            sg = trim_spectrogram_to_length(sg, config.DEFAULT_TIME_BINS)
        name = f"file_{len(entries):08d}"
        processor.save_spectrogram(sg, str(data), name)
        entries.append({
            "filename": f"{name}.npy",
            "class_names": [],
            "source_file": str(audio),
            "birdclef_primary_label": primary,
            "birdclef_secondary_labels": secondary,
        })

    with open(output / "labels.json", "x") as handle:
        json.dump({
            "dataset": "BirdCLEF no-target-class",
            "files": entries,
            "categories": [],
            "num_classes": 0,
            "spectrogram_config": processor.get_metadata(),
            "excluded_target_codes": sorted(codes),
        }, handle, indent=2)
    print(f"Saved {len(entries)} no-target examples; excluded {excluded} known target recordings")
    print("BirdCLEF labels may omit secondary species; exclusion is not a guarantee.")



def labels_for_window(segments, start, end, categories):
    labels = set()
    uncertain = set()
    for segment in segments:
        if segment[0] >= end or segment[1] <= start:
            continue
        for item in segment[4]:
            name = item["species"]
            if name not in GT_TO_MODEL:
                raise ValueError(f"Unmapped field label: {name}")
            mapped = GT_TO_MODEL[name]
            if not mapped or len(mapped) > 1:
                uncertain.add(name)
            else:
                labels.update(set(mapped) & categories)
    return sorted(labels), sorted(uncertain)


def prepare(field_dir, target_labels, output):
    field_dir = Path(field_dir).resolve()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    categories = set()
    expected_config = None
    for labels_path in target_labels:
        with open(labels_path) as handle:
            manifest = json.load(handle)
        categories.update(manifest["categories"])
        spec_config = manifest.get("spectrogram_config")
        if not spec_config:
            raise ValueError(f"Missing spectrogram_config: {labels_path}")
        if expected_config is not None and spec_config != expected_config:
            raise ValueError(f"Spectrogram configuration differs: {labels_path}")
        expected_config = spec_config
    processor = make_spec_processor()
    if processor.get_metadata() != expected_config:
        raise ValueError("Target spectrogram configuration does not match the field processor")
    recordings_path = field_dir / "recordings.json"
    with open(recordings_path) as handle:
        recordings = json.load(handle)
    if not recordings:
        raise ValueError(f"No recordings in {recordings_path}")

    hop = config.DEFAULT_TIME_BINS * config.DEFAULT_HOP_SECONDS
    duration = (config.DEFAULT_TIME_BINS - 1) * config.DEFAULT_HOP_SECONDS + config.DEFAULT_WINDOW_SECONDS
    data = output / "data"
    audio_dir = output / "audio"
    data.mkdir(parents=True)
    audio_dir.mkdir()
    entries = []
    skipped = Counter()
    for recording in recordings:
        wav = field_dir / recording["filename"]
        annotation_path = field_dir / "HandAnnotations" / f"{wav.name}.data"
        with open(annotation_path) as handle:
            segments = json.load(handle)[1:]
        info = sf.info(wav)
        file_duration = info.frames / info.samplerate
        index = 0
        while index * hop + duration <= file_duration:
            start = index * hop
            end = start + duration
            labels, uncertain = labels_for_window(segments, start, end, categories)
            if uncertain:
                skipped.update(uncertain)
                index += 1
                continue
            sg = processor.process_audio_segment(str(wav), start, end)
            if sg is None:
                raise RuntimeError(f"Spectrogram failed: {wav} at {start:.3f}s")
            name = f"file_{len(entries):08d}"
            processor.save_spectrogram(sg, str(data), name)
            start_frame = int(start * info.samplerate)
            end_frame = min(int(end * info.samplerate), info.frames)
            audio, sr = sf.read(wav, start=start_frame, stop=end_frame, dtype="float32")
            sf.write(audio_dir / f"{name}.wav", audio, sr, subtype="PCM_16")
            entries.append({
                "filename": f"{name}.npy",
                "source_file": str(wav.resolve()),
                "start_time": start,
                "end_time": end,
                "class_names": labels,
            })
            index += 1
    if not entries:
        raise ValueError(f"No usable field windows in {field_dir}; incomplete output at {output}")
    with open(output / "labels.json", "x") as handle:
        json.dump({
            "dataset": f"field_{field_dir.name}",
            "files": entries,
            "categories": sorted(categories),
            "num_classes": len(categories),
            "spectrogram_config": expected_config,
            "skipped_uncertain_windows": dict(sorted(skipped.items())),
        }, handle, indent=2)
    print(f"Saved {len(entries)} windows to {output}")
    print(f"Skipped windows containing uncertain or ambiguous labels: {dict(skipped)}")


def field_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field_split")
    parser.add_argument("output")
    parser.add_argument("--target-labels", nargs="+", required=True)
    args = parser.parse_args(sys.argv[2:])
    prepare(args.field_split, args.target_labels, args.output)



def validate(training_sets, splits, field_windows):
    root = Path(training_sets)
    splits = Path(splits)
    test_sets = [
        load_dataset(splits / "doc" / "test"),
        load_dataset(splits / "avianz" / "test"),
        load_dataset(field_windows),
    ]
    with open(splits / "field" / "test" / "recordings.json") as handle:
        field_sources = {source_key(e) for e in json.load(handle)}
    window_sources = {source_key(e) for e in test_sets[2][1]["files"]}
    if not window_sources or not window_sources.issubset(field_sources):
        raise ValueError("Field test windows do not come from held-out field recordings")

    tests = [entry for _, labels in test_sets for entry in labels["files"]]
    test_sources = {source_key(entry) for entry in tests} | field_sources
    test_groups = {doc_group(entry) for entry in tests}
    test_ids = {xeno_id(source) for source in test_sources} - {None}
    for combo in ("doc", "doc_avianz", "doc_avianz_birdclef", "doc_avianz_birdclef_field"):
        train = load_dataset(root / combo / "train")[1]
        validation = load_dataset(root / combo / "validation")[1]
        if train["categories"] != validation["categories"]:
            raise ValueError(f"{combo}: training and validation categories differ")
        spec_config = train.get("spectrogram_config")
        if not spec_config or validation.get("spectrogram_config") != spec_config:
            raise ValueError(f"{combo}: training and validation spectrogram configurations differ")
        for folder, labels in test_sets:
            if labels.get("spectrogram_config") != spec_config:
                raise ValueError(f"{combo}: test spectrogram configuration differs: {folder}")
        for split, labels in (("train", train), ("validation", validation)):
            sources = {source_key(e) for e in labels["files"]}
            groups = {doc_group(e) for e in labels["files"]}
            ids = {xeno_id(source) for source in sources} - {None}
            if sources & test_sources or groups & test_groups or ids & test_ids:
                raise ValueError(f"{combo} {split} overlaps a held-out test recording")
    print("Validated recording groups, known Xeno-canto IDs and spectrogram configurations.")
    print("Renamed or otherwise unrecognized copies require additional provenance checks.")


def validate_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_sets")
    parser.add_argument("splits")
    parser.add_argument("field_test_windows")
    args = parser.parse_args(sys.argv[2:])
    validate(args.training_sets, args.splits, args.field_test_windows)



def assemble_main(arguments):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Commands: prepare (build all inputs), birdclef, field, validate. "
               "Without a command, assemble previously prepared inputs.",
    )
    parser.add_argument("--splits", required=True)
    parser.add_argument("--birdclef", required=True)
    parser.add_argument("--field-train", required=True)
    parser.add_argument("--field-validation", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(arguments)

    splits = Path(args.splits).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    partitions = {
        domain: {
            split: load_dataset(splits / domain / split)
            for split in ("train", "validation", "test")
        }
        for domain in ("doc", "avianz")
    }
    check_disjoint(partitions)
    birdclef = load_dataset(args.birdclef)
    field = {
        "train": load_dataset(args.field_train),
        "validation": load_dataset(args.field_validation),
    }
    if any(entry["class_names"] for entry in birdclef[1]["files"]):
        raise ValueError("BirdCLEF must contain only no-target-class examples")
    if birdclef[1]["categories"]:
        raise ValueError("BirdCLEF no-target dataset must have no categories")
    other_sources = {
        source_key(e) for domain in partitions.values()
        for _, labels in domain.values() for e in labels["files"]
    }
    for split, (_, labels) in field.items():
        with open(splits / "field" / split / "recordings.json") as handle:
            allowed = {os.path.realpath(e["source_file"]) for e in json.load(handle)}
        actual = {source_key(e) for e in labels["files"]}
        if not actual or not actual.issubset(allowed):
            raise ValueError(f"Field {split} samples are not from the specified recording split")
        if actual & other_sources:
            raise ValueError(f"Field {split} sources overlap DOC or AviaNZ")

    protected_sources = set()
    for domain in partitions.values():
        for split in ("validation", "test"):
            protected_sources.update(source_key(e) for e in domain[split][1]["files"])
    with open(splits / "field" / "test" / "recordings.json") as handle:
        field_test_sources = {source_key(e) for e in json.load(handle)}
    for domain in partitions.values():
        for split in ("train", "validation", "test"):
            if field_test_sources & {source_key(e) for e in domain[split][1]["files"]}:
                raise ValueError(f"Field test overlaps another dataset: {split}")
    test_sources = {
        source_key(e) for domain in partitions.values() for e in domain["test"][1]["files"]
    } | field_test_sources
    for folder, labels in (birdclef, field["train"], field["validation"]):
        overlap = test_sources & {source_key(e) for e in labels["files"]}
        if overlap:
            raise ValueError(f"Training/validation source overlaps with test: {folder}: {sorted(overlap)[:5]}")

    bird_ids = {xeno_id(e["source_file"]) for e in birdclef[1]["files"]} - {None}
    protected_sources.update(field_test_sources)
    other_sources.update(protected_sources)
    other_sources.update(source_key(e) for _, labels in field.values() for e in labels["files"])
    if other_sources & {source_key(e) for e in birdclef[1]["files"]}:
        raise ValueError("BirdCLEF overlaps another dataset's source recordings")
    other_ids = {xeno_id(source) for source in other_sources} - {None}
    if bird_ids & other_ids:
        raise ValueError(f"BirdCLEF overlaps Xeno-canto IDs: {sorted(bird_ids & other_ids)[:10]}")

    spec_config = partitions["doc"]["train"][1].get("spectrogram_config")
    if not spec_config:
        raise ValueError("Missing DOC spectrogram configuration")
    all_inputs = [item for domain in partitions.values() for item in domain.values()]
    all_inputs.extend([birdclef, field["train"], field["validation"]])
    for folder, labels in all_inputs:
        if labels.get("spectrogram_config") != spec_config:
            raise ValueError(f"Spectrogram configuration differs: {folder}")

    combinations = {
        "doc": ("doc",),
        "doc_avianz": ("doc", "avianz"),
        "doc_avianz_birdclef": ("doc", "avianz", "birdclef"),
        "doc_avianz_birdclef_field": ("doc", "avianz", "birdclef", "field"),
    }
    output.mkdir(parents=True)
    for name, sources in combinations.items():
        train_inputs = []
        validation_inputs = []
        for source in sources:
            if source == "birdclef":
                train_inputs.append(birdclef)
            elif source == "field":
                train_inputs.append(field["train"])
                validation_inputs.append(field["validation"])
            else:
                train_inputs.append(partitions[source]["train"])
                validation_inputs.append(partitions[source]["validation"])
        categories = sorted({
            category for _, labels in train_inputs for category in labels["categories"]
        })
        create_dataset(train_inputs, output / name / "train", categories, spec_config)
        create_dataset(validation_inputs, output / name / "validation", categories, spec_config)
        print(f"{name}: {sum(len(labels['files']) for _, labels in train_inputs)} training, "
              f"{sum(len(labels['files']) for _, labels in validation_inputs)} validation")
    print("Source paths and recognizable Xeno-canto IDs checked; copied or unrecognized duplicates may remain.")


def prepare_main():
    parser = argparse.ArgumentParser(description="Prepare BirdCLEF, field windows and training combinations")
    parser.add_argument("--splits", required=True)
    parser.add_argument("--birdclef-root", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(sys.argv[2:])
    splits = Path(args.splits).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.mkdir(parents=True)
    targets = [splits / "doc/train/labels.json", splits / "avianz/train/labels.json"]
    prepare_birdclef(args.birdclef_root, output / "birdclef", args.mapping, targets)
    for partition in ("train", "validation", "test"):
        prepare(splits / "field" / partition, targets, output / "field" / partition)
    assemble_main([
        "--splits", str(splits), "--birdclef", str(output / "birdclef"),
        "--field-train", str(output / "field/train"),
        "--field-validation", str(output / "field/validation"),
        "--output", str(output / "training_sets"),
    ])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "birdclef":
        birdclef_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "field":
        field_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "validate":
        validate_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "prepare":
        prepare_main()
    else:
        assemble_main(sys.argv[1:])
