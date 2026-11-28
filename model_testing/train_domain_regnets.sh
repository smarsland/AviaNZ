#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 ]]; then
  echo "Usage: bash model_testing/train_domain_regnets.sh TRAINING_SETS SPLITS FIELD_TEST_WINDOWS PRETRAINED_WEIGHTS OUTPUT" >&2
  exit 2
fi

training_sets="$(realpath -e "$1")"
splits="$(realpath -e "$2")"
field_windows="$(realpath -e "$3")"
pretrained="$(realpath -e "$4")"
output="$(realpath -m "$5")"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
python="${PYTHON:-python3}"

if [[ -e "$output" ]]; then
  echo "ERROR: output already exists: $output" >&2
  exit 1
fi
if [[ ! -f "$pretrained" ]]; then
  echo "ERROR: pretrained weights not found: $pretrained" >&2
  exit 1
fi
for combo in doc doc_avianz doc_avianz_birdclef doc_avianz_birdclef_field; do
  for part in train validation; do
    [[ -f "$training_sets/$combo/$part/labels.json" ]] || {
      echo "ERROR: missing $combo/$part labels" >&2
      exit 1
    }
  done
done
for test in "$splits/doc/test" "$splits/avianz/test" "$field_windows"; do
  [[ -f "$test/labels.json" ]] || {
    echo "ERROR: missing test labels in $test" >&2
    exit 1
  }
done
[[ -f "$splits/field/test/recordings.json" ]] || {
  echo "ERROR: missing held-out field recording manifest" >&2
  exit 1
}

cd "$script_dir"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
"$python" scripts/build_domain_training_sets.py validate "$training_sets" "$splits" "$field_windows"
mkdir -p "$output"
output="$(realpath -e "$output")"

for combo in doc doc_avianz doc_avianz_birdclef doc_avianz_birdclef_field; do
  train="$training_sets/$combo/train"
  validation="$training_sets/$combo/validation"
  model="$output/$combo"
  common=(
    --validation-folder "$validation"
    --model-type regnet --pretrained "$pretrained" --spec-transform Log
    --fg-bg-swap --apply-reverb --kbird-prior 2.0 --seed 0
  )

  "$python" train.py "$train" "$model" "${common[@]}" --epochs 40 --patience 15
  [[ -s "$model/predictions_val.csv" ]] || {
    echo "ERROR: training did not produce validation predictions: $model" >&2
    exit 1
  }
  "$python" scripts/compute_combined_thresholds.py "$model" \
    --prediction-csv "$model/predictions_val.csv"
  [[ -s "$model/thresholds_combined.csv" ]] || {
    echo "ERROR: validation thresholds missing: $model" >&2
    exit 1
  }

  for test in "$splits/doc/test" "$splits/avianz/test" "$field_windows"; do
    "$python" train.py "$train" "$model" "${common[@]}" --eval-only --test-folder "$test"
  done
  "$python" scripts/score_field_test.py "$model" --field-dir "$splits/field/test" \
    --window-rms --output "$model/field_event_results.json"
done

echo "RegNet training and evaluation complete: $output"
echo "Kaytoo and BirdNET are not run by this script."
