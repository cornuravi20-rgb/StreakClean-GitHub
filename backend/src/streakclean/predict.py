"""Run the trained U-Net on images and save the trail masks.

Run from the src/ folder:

    # one image (any size, it is cut into 256x256 pieces and stitched back)
    python -m streakclean.predict path/to/photo.png

    # 12 images from the real test set, compared with the true masks
    python -m streakclean.predict ../data/real/images --masks ../data/real/masks --limit 12

    # use the 10k model
    python -m streakclean.predict ../data/real/images --masks ../data/real/masks --limit 12 \
        --checkpoint ../outputs_10k/checkpoints/best.pt

For each image it saves, in outputs/predictions/ (or --out):

    <name>_mask.png      the predicted trail mask, white = trail
    <name>_compare.png   image | trail probability | mask | overlay (| true mask)

With several images it also saves overview.png, a grid of all the comparisons.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import UNet
from .train import pick_device

ROOT = Path(__file__).resolve().parents[2]
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


# ---------------------------------------------------------------- model

def load_model(checkpoint, device):
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    model = UNet(in_channels=cfg.get("in_channels", 1), base=cfg.get("base", 16))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def read_gray(path):
    """Read any image as grayscale float32 in [0, 1]."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    return img.astype(np.float32) / scale


@torch.no_grad()
def predict_prob(model, img, device, tile=256, overlap=32, batch=16):
    """Trail probability (0 to 1) for every pixel of an image of any size.

    Cuts the image into overlapping tile x tile pieces, runs the model on each,
    and averages the overlaps. Pieces are weighted toward their centres so no
    seams show where they meet.
    """
    h, w = img.shape
    step = tile - overlap
    H = max(tile, int(np.ceil((h - tile) / step)) * step + tile) if h > tile else tile
    W = max(tile, int(np.ceil((w - tile) / step)) * step + tile) if w > tile else tile
    padded = np.pad(img, ((0, H - h), (0, W - w)), mode="reflect")

    ramp = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1).astype(np.float32)
    weight = np.minimum.outer(ramp, ramp)
    weight /= weight.max()

    prob = np.zeros((H, W), np.float32)
    norm = np.zeros((H, W), np.float32)
    coords = [(y, x) for y in range(0, H - tile + 1, step) for x in range(0, W - tile + 1, step)]
    for i in range(0, len(coords), batch):
        part = coords[i:i + batch]
        x = torch.from_numpy(np.stack([padded[y:y + tile, x_:x_ + tile] for y, x_ in part]))[:, None]
        p = torch.sigmoid(model(x.to(device))).cpu().numpy()[:, 0]
        for (y, x_), pi in zip(part, p):
            prob[y:y + tile, x_:x_ + tile] += pi * weight
            norm[y:y + tile, x_:x_ + tile] += weight
    return (prob / np.maximum(norm, 1e-6))[:h, :w]


# ---------------------------------------------------------------- pictures

def stretch(img):
    """Contrast stretch for viewing: dim telescope images become visible."""
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)


def label(tile, text):
    out = tile.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(out, text, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def comparison(img, prob, mask, true_mask=None, size=256):
    def fit(a):
        return cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)

    base = (stretch(img) * 255).astype(np.uint8)
    gray3 = cv2.cvtColor(fit(base), cv2.COLOR_GRAY2BGR)
    heat = cv2.applyColorMap(fit((prob * 255).astype(np.uint8)), cv2.COLORMAP_INFERNO)
    mask3 = cv2.cvtColor(fit(mask), cv2.COLOR_GRAY2BGR)
    overlay = gray3.copy()
    overlay[fit(mask) > 127] = (0, 0, 255)  # red where the model sees a trail
    overlay = cv2.addWeighted(gray3, 0.55, overlay, 0.45, 0)
    tiles = [label(gray3, "image"), label(heat, "probability"),
             label(mask3, "predicted mask"), label(overlay, "overlay")]
    if true_mask is not None:
        tiles.append(label(cv2.cvtColor(fit(true_mask), cv2.COLOR_GRAY2BGR), "true mask"))
    return np.hstack(tiles)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Predict trail masks with the trained U-Net.")
    ap.add_argument("inputs", nargs="+", help="image files and/or folders")
    ap.add_argument("--checkpoint", default=str(ROOT / "outputs/checkpoints/best.pt"))
    ap.add_argument("--masks", help="folder of true masks with the same file names (optional)")
    ap.add_argument("--out", default=str(ROOT / "outputs/predictions"))
    ap.add_argument("--threshold", type=float, help="trail if probability is above this "
                                                    "(default: the value used in training, 0.5)")
    ap.add_argument("--limit", type=int, help="with a folder, use only this many images")
    ap.add_argument("--seed", type=int, default=0, help="which images --limit picks")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    ck_path = Path(a.checkpoint)
    if not ck_path.exists():
        sys.exit(f"Model not found: {ck_path}\nTrain first, or point --checkpoint at best.pt.")

    files = []
    for item in a.inputs:
        p = Path(item)
        if p.is_dir():
            found = sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
            if a.limit and a.limit < len(found):
                rng = np.random.default_rng(a.seed)
                found = sorted(rng.choice(found, a.limit, replace=False).tolist())
            files += found
        elif p.is_file():
            files.append(p)
        else:
            print(f"Skipped (not found): {p}")
    if not files:
        sys.exit("No images to process.")

    device = pick_device(a.device)
    model, ck = load_model(ck_path, device)
    thr = a.threshold if a.threshold is not None else ck.get("config", {}).get("threshold", 0.5)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mask_dir = Path(a.masks) if a.masks else None
    print(f"Model: {ck_path} (epoch {ck.get('epoch', '?')}) | device {device} | threshold {thr}")

    rows, tp, fp, fn = [], 0, 0, 0
    for f in files:
        img = read_gray(f)
        if img is None:
            print(f"Skipped (cannot read): {f.name}")
            continue
        prob = predict_prob(model, img, device)
        mask = ((prob > thr) * 255).astype(np.uint8)
        cv2.imwrite(str(out / f"{f.stem}_mask.png"), mask)

        true = None
        note = f"trail pixels {int((mask > 0).sum()):,}"
        if mask_dir is not None and (mask_dir / f.name).exists():
            true = cv2.imread(str(mask_dir / f.name), cv2.IMREAD_GRAYSCALE)
            pt, tt = mask > 127, true > 127
            a_tp, a_fp, a_fn = int((pt & tt).sum()), int((pt & ~tt).sum()), int((~pt & tt).sum())
            tp, fp, fn = tp + a_tp, fp + a_fp, fn + a_fn
            union = a_tp + a_fp + a_fn
            note += f" | IoU {a_tp / union:.3f}" if union else " | no trail, none found"

        comp = comparison(img, prob, mask, true)
        cv2.imwrite(str(out / f"{f.stem}_compare.png"), comp)
        rows.append(comp)
        print(f"{f.name}: {note}")

    if mask_dir is not None and tp + fp + fn:
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * p * r / (p + r) if p + r else 0
        print(f"All images: P {p:.3f} R {r:.3f} F1 {f1:.3f} IoU {tp / (tp + fp + fn):.3f}")
    if len(rows) > 1:
        cv2.imwrite(str(out / "overview.png"), np.vstack(rows[:20]))
        print(f"Overview: {out / 'overview.png'}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
