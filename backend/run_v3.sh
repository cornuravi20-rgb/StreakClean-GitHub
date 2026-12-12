#!/bin/bash
# StreakClean v3 dataset: adds beaded trails, fainter faint trails, long star spikes
# as look-alikes (now in 45% of images), and reference images for exact scoring.
# Run from the project folder:   bash run_v3.sh
set -e
cd "$(dirname "$0")/src"

echo "1) Clean pieces: $(ls ../data/raw/clean_asta | wc -l | tr -d ' ') in data/raw/clean_asta"

echo "2) Building data_v3/synthetic (about 44,000 images, takes a while)..."
python -m streakclean.make_dataset --input ../data/raw/clean_asta --output ../data_v3/synthetic \
  --variants 14 --bits 8 --overwrite

echo "3) Real data link"
mkdir -p ../data_v3
[ -e ../data_v3/real ] || ln -s ../data/real ../data_v3/real

echo
echo "Done. Check outputs/previews/dataset_preview.png, then zip data_v3 for Kaggle."
