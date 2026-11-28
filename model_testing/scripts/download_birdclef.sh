#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: bash model_testing/scripts/download_birdclef.sh <competition> <destination>" >&2
  exit 2
fi

competition="$1"
destination="$2"
if [[ ! "$competition" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  echo "ERROR: invalid competition name: $competition" >&2
  exit 2
fi
archive="$destination/$competition.zip"
marker="$destination/.downloaded-$competition"
source_file="$destination/.birdclef-competition"

mkdir -p "$destination"
if [[ -f "$source_file" ]]; then
  if [[ "$(<"$source_file")" != "$competition" ]]; then
    echo "ERROR: $destination belongs to a different competition" >&2
    exit 1
  fi
else
  if [[ -n "$(find "$destination" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "ERROR: destination is not empty and has no download provenance: $destination" >&2
    exit 1
  fi
  printf '%s\n' "$competition" > "$source_file"
fi

if [[ -f "$marker" && -f "$destination/train.csv" && -d "$destination/train_audio" ]]; then
  echo "BirdCLEF download already completed: $destination"
  exit 0
fi

if command -v kaggle >/dev/null; then
  kaggle_cli="$(command -v kaggle)"
elif [[ -x "${HOME}/.local/bin/kaggle" ]]; then
  kaggle_cli="${HOME}/.local/bin/kaggle"
else
  echo "ERROR: kaggle CLI not found on PATH or in $HOME/.local/bin." >&2
  echo "Install the kaggle CLI or add its executable directory to PATH." >&2
  exit 1
fi
command -v unzip >/dev/null || { echo "ERROR: unzip not found" >&2; exit 1; }

"$kaggle_cli" competitions download -c "$competition" -p "$destination"
if [[ ! -f "$archive" ]]; then
  echo "ERROR: expected competition archive not found: $archive" >&2
  exit 1
fi
unzip -n "$archive" -d "$destination"
if [[ -f "$destination/train_audio.zip" ]]; then
  unzip -n "$destination/train_audio.zip" -d "$destination"
fi

if [[ ! -f "$destination/train.csv" || ! -d "$destination/train_audio" ]]; then
  echo "ERROR: expected train.csv and train_audio/ in $destination; check the competition archive layout" >&2
  exit 1
fi
if [[ -z "$(find "$destination/train_audio" -type f \( -iname '*.ogg' -o -iname '*.wav' -o -iname '*.flac' -o -iname '*.mp3' \) -print -quit)" ]]; then
  echo "ERROR: no training audio found in $destination/train_audio" >&2
  exit 1
fi

touch "$marker"
echo "BirdCLEF download complete: $destination"
