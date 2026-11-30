#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
python="${PYTHON:-python3}"
seed="${SEED:-0}"
train_only=false

if [[ $# -eq 0 || ( $# -eq 1 && "$1" == "--resume-preparation" ) ]]; then
  resume_preparation=false
  if [[ $# -eq 1 ]]; then
    resume_preparation=true
  fi
  server="/media/smb-vuwstocoissrin1.vuw.ac.nz-ECS_acoustic"
  base="${AVIA_NZ_BASE:-/local/scratch/freangi}"
  doc="${DOC_RAW_DIR:-${server}_02/NZBirds}"
  drive1="${AVIANZ_DRIVE1:-${server}_01}"
  drive2="${AVIANZ_DRIVE2:-${server}_02}"
  drive3="${AVIANZ_DRIVE3:-${server}_03}"
  field="${FIELD_DIR:-${server}_01/freangi/FinalTestData}"
  pretrained="${BIRDCLEF_PRETRAINED_PATH:-$script_dir/BirdClefModels/model_fold0.pth}"
  birdclef="${BIRDCLEF_DIR:-$base/birdclef-2025}"
  competition="${BIRDCLEF_COMPETITION:-birdclef-2025}"
  run="${DOMAIN_RUN_DIR:-$base/domain_run}"
  maximum="${MAX_PER_SPECIES:-500}"
  mapping="$script_dir/data/DOC_bird_naming_map.csv"

  [[ -f "$pretrained" ]] || { echo "ERROR: pretrained weights not found: $pretrained" >&2; exit 1; }
  if [[ "$resume_preparation" == false ]]; then
    for directory in "$doc" "$drive1" "$drive2" "$drive3" "$field"; do
      [[ -d "$directory" ]] || { echo "ERROR: input directory not found: $directory" >&2; exit 1; }
    done
    [[ -d "$field/HandAnnotations" ]] || {
      echo "ERROR: field HandAnnotations directory not found: $field/HandAnnotations" >&2
      exit 1
    }
    [[ ! -e "$run" ]] || { echo "ERROR: domain run already exists: $run" >&2; exit 1; }
    doc="$(realpath -e "$doc")"
    drive1="$(realpath -e "$drive1")"
    drive2="$(realpath -e "$drive2")"
    drive3="$(realpath -e "$drive3")"
    field="$(realpath -e "$field")"
    prepared="$run/prepared"
  else
    [[ -d "$run/splits" ]] || { echo "ERROR: split directory not found: $run/splits" >&2; exit 1; }
    prepared="${DOMAIN_PREPARED_DIR:-$run/prepared_retry}"
    [[ ! -e "$prepared" ]] || {
      echo "ERROR: preparation output already exists: $prepared; set DOMAIN_PREPARED_DIR to a new path" >&2
      exit 1
    }
    [[ ! -e "$run/results" ]] || { echo "ERROR: results already exist: $run/results" >&2; exit 1; }
  fi
  pretrained="$(realpath -e "$pretrained")"
  birdclef="$(realpath -m "$birdclef")"
  run="$(realpath -m "$run")"
  prepared="$(realpath -m "$prepared")"

  if [[ "$resume_preparation" == false ]]; then
    echo "DOC: $doc"
    echo "AviaNZ: $drive1, $drive2, $drive3"
    echo "Field: $field"
  else
    echo "Reusing splits: $run/splits"
    echo "New preparation output: $prepared"
  fi
  echo "BirdCLEF: $competition -> $birdclef"
  echo "Run: $run (max per species: $maximum, seed: $seed)"
  bash "$script_dir/scripts/download_birdclef.sh" "$competition" "$birdclef"
  cd "$script_dir"
  export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
  if [[ "$resume_preparation" == false ]]; then
    "$python" scripts/split_domain_datasets.py build \
      --doc-raw "$doc" --avianz-raw "$drive1" --avianz-raw "$drive2" \
      --avianz-raw "$drive3" --exclude-dir "$field" --exclude-dir "$birdclef" --mapping "$mapping" \
      --output "$run/sources" --max-per-species "$maximum" --seed "$seed"
    "$python" scripts/split_domain_datasets.py \
      --doc "$run/sources/doc" --avianz "$run/sources/avianz" --field "$field" \
      --output "$run/splits" --test-fraction 0.2 --validation-fraction 0.2 --seed "$seed"
  fi
  "$python" scripts/build_domain_training_sets.py prepare \
    --splits "$run/splits" --birdclef-root "$birdclef" --mapping "$mapping" \
    --output "$prepared"
  training_sets="$prepared/training_sets"
  splits="$run/splits"
  field_windows="$prepared/field/test"
  output="$run/results"
elif [[ $# -eq 1 && "$1" == "--train-only" ]]; then
  base="${AVIA_NZ_BASE:-/local/scratch/freangi}"
  run="${DOMAIN_RUN_DIR:-$base/domain_run}"
  pretrained="${BIRDCLEF_PRETRAINED_PATH:-$script_dir/BirdClefModels/model_fold0.pth}"
  if [[ -n "${DOMAIN_PREPARED_DIR:-}" ]]; then
    prepared="$DOMAIN_PREPARED_DIR"
  elif [[ -d "$run/prepared_retry" ]]; then
    prepared="$run/prepared_retry"
  else
    prepared="$run/prepared"
  fi
  training_sets="$prepared/training_sets"
  splits="$run/splits"
  field_windows="$prepared/field/test"
  output="$run/results"
  train_only=true
  echo "Training only. Prepared: $prepared; results: $output (finished models are skipped)"
elif [[ $# -eq 5 ]]; then
  training_sets="$1"
  splits="$2"
  field_windows="$3"
  pretrained="$4"
  output="$5"
else
  echo "Usage: bash train_domain_regnets.sh [--resume-preparation | --train-only | TRAINING_SETS SPLITS FIELD_TEST_WINDOWS PRETRAINED_WEIGHTS OUTPUT]" >&2
  exit 2
fi

training_sets="$(realpath -e "$training_sets")"
splits="$(realpath -e "$splits")"
field_windows="$(realpath -e "$field_windows")"
pretrained="$(realpath -e "$pretrained")"
output="$(realpath -m "$output")"

if [[ "$train_only" == false && -e "$output" ]]; then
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
  if [[ -s "$model/field_event_results.json" ]]; then
    echo "Skipping finished model: $combo"
    continue
  fi
  common=(
    --validation-folder "$validation"
    --model-type regnet --pretrained "$pretrained" --spec-transform Log
    --fg-bg-swap --apply-reverb --kbird-prior 2.0 --seed "$seed"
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
