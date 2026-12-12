#!/bin/bash
# StreakClean, synthetic trails version 2: build the new dataset, check it, train, fine-tune.
#
# From the src/ folder, with the .venv active:
#   bash ../run_v2.sh            build the dataset and compare it with the real trails
#   bash ../run_v2.sh train      also train (about 3 h) and fine-tune (about 10 min)
#
# It never deletes anything. Old data and models stay where they are.

set -e
cd "$(dirname "$0")/src"

if ! grep -q "MASK_THRESHOLD" streakclean/synth.py; then
  echo "src/streakclean/synth.py is the old version. Replace it with the new one first."
  exit 1
fi

echo "== 1/4 Gathering the clean sky pieces"
mkdir -p ../data/raw/clean_asta
for s in train val test; do
  cp -n ../data/synthetic/$s/clean/*.png ../data/raw/clean_asta/ 2>/dev/null || true
done
echo "   $(ls ../data/raw/clean_asta | wc -l | tr -d ' ') clean pieces"

echo "== 2/4 New data folder (reuses data/real)"
mkdir -p ../data_v2
[ -e ../data_v2/real ] || ln -s ../data/real ../data_v2/real

echo "== 3/4 Generating the version 2 synthetic dataset"
if [ -d ../data_v2/synthetic/train/images ] && [ -n "$(ls ../data_v2/synthetic/train/images | head -1)" ]; then
  echo "   already there, skipping (delete data_v2/synthetic to rebuild)"
else
  python -m streakclean.make_dataset --input ../data/raw/clean_asta --output ../data_v2/synthetic \
    --variants 14 --bits 8
fi

echo "== 4/4 Comparing with the real trails"
python -m streakclean.compare_trails --data ../data_v2 --out ../outputs/analysis_v2

if [ "$1" = "train" ]; then
  echo "== Training on 10,000 version 2 images (same settings as before)"
  caffeinate -i python -m streakclean.train --data ../data_v2 --train-limit 10000 --val-limit 2000 \
    --epochs 30 --out ../outputs_v2_10k
  echo "== Fine-tuning on real trails (same split as before)"
  caffeinate -i python -m streakclean.finetune --data ../data_v2 \
    --base ../outputs_v2_10k/checkpoints/best.pt --out ../outputs_finetune_v2
fi
echo "Done."
