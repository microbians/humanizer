#!/bin/bash
# Train every piano model from the data in <dir> (build-piano-data, build-pianocore-data, split-waves).
# Usage: train-all.sh <humanizer-dir> <data-dir> <out-dir> [everything PHRASES_BASE PHRASES NOTES_BASE NOTES]
# Without "everything" the exam pieces stay unseen and every model keeps its best epoch. With it, the four numbers
# are the epochs that were best without it. Stops at the first step that fails.
set -euo pipefail
cd "$(dirname "$0")/.."
H=$1 DATA=$2 OUT=$3 ALL=${4:-}
EPOCHS=(${5:-8} ${6:-15} ${7:-8} ${8:-15})
PY="$H/venv/bin/python -W ignore"
mkdir -p "$OUT"
[ -z "$ALL" ] || [ $# -eq 8 ] || { echo "FAILED: everything needs its four epochs"; exit 1; }

train() {  # data, model, options
    local data=$1 model=$2; shift 2
    echo "== $model"
    python3 tools/memory-guard.py 14 $PY tools/train-piano.py "$DATA/$data" "$OUT/$model" --generate ${ALL:+--everything} "$@" || { echo "FAILED: $model"; exit 1; }
}
train pianocore-phrases.npz phrases-base.pt --width 192 --layers 5 --epochs "${EPOCHS[0]}"
train asap-phrases.npz phrases.pt --start-from "$OUT/phrases-base.pt" --rate 2e-4 --epochs "${EPOCHS[1]}"
train pianocore-notes.npz notes-base.pt --width 256 --layers 5 --epochs "${EPOCHS[2]}"
train asap-notes.npz notes.pt --start-from "$OUT/notes-base.pt" --rate 2e-4 --epochs "${EPOCHS[3]}"
for step in "train-breath.py $DATA/asap.npz $OUT/breath.npz" "train-repetition.py $H/datasets/asap $DATA/asap.npz $OUT/repeats.npz" \
            "train-voicing.py $H/datasets/asap $DATA/asap.npz $OUT/voicing.npz" "train-foot.py $DATA/asap.npz $H/datasets/pianocore $DATA/pianocore.npz $OUT/foot.npz"; do
    echo "== ${step%% *}"
    python3 tools/memory-guard.py 14 $PY tools/$step $ALL || { echo "FAILED: ${step%% *}"; exit 1; }
done
echo "ALL TRAINED"
