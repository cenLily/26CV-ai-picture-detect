#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")/../.."
source env.sh
export OMP_NUM_THREADS=2
exp=experiments/full_scratch
test ! -e "$exp/run"
test ! -e release/full_scratch_e44
test ! -e release/full_scratch_e44.tar
calibration=experiments/distill7/calibration_utils.py
if [ ! -f "$calibration" ]; then calibration=src/calibration_utils.py; fi
test -f "$calibration"
python -Bu "$exp/train_full.py"
d=release/full_scratch_e44
mkdir -p "$d/src"
cp src/models.py src/infer_test.py "$d/src/"
cp experiments/distill7/predict.py "$calibration" "$d/"
cp "$exp/run/e44.pt" "$d/student.pt"
cp "$exp/run/config.json" "$exp/run/history.csv" "$d/"
cp "$exp/USAGE.md" "$d/"
python -Bu "$d/predict.py" --data data/raw --out "$d/full_scratch_e44.csv" --scores "$exp/run/scores.csv"
python -Bu "$d/predict.py" --data data/raw --out "$exp/run/replay.csv"
cmp "$d/full_scratch_e44.csv" "$exp/run/replay.csv"
(
 cd "$d"
 sha256sum *.py src/*.py *.pt *.csv config.json USAGE.md > SHA256SUMS.txt
 sha256sum -c SHA256SUMS.txt
)
tar -C release -cf "$d.tar" full_scratch_e44
tar -C release -df "$d.tar"
sha256sum "$d.tar" "$d/full_scratch_e44.csv"
echo VERIFIED
