# StreakClean

Detect satellite trails in astrophotography. Remove them and restore the image.

## Setup
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Layout
- `data/raw/clean/`: clean astrophotographs. Training source.
- `data/raw/real_trails/`: real trail images. Validation and testing only.
- `data/patches/{train,val,test}/`: 256x256 patches. Split by source image.
- `src/streakclean/model.py`: U-Net and BCE+Dice loss.
- `src/streakclean/synth.py`: synthetic trail generator and dataset.
- `configs/default.yaml`: settings.
- `outputs/`: checkpoints, previews, logs.

## Quick checks (run from `src/`)
    python -m streakclean.model
    python -m streakclean.synth
