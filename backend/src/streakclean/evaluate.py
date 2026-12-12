"""Tune post-processing on real validation frames, then score the real test frames once.

Run from the src/ folder, after finetune.py:

    python -m streakclean.evaluate --model ../outputs_finetune_v2

It tries, on the real VALIDATION frames only:
    threshold     probability that counts as trail (0.20 to 0.70)
    TTA           averaging the model over 4 flipped/rotated copies of each image
    widen         growing the predicted mask by 0, 1 or 2 pixels
and keeps the settings with the best F1. Then it scores the real TEST frames
(never used for training or for choosing settings) with the default settings
and with the chosen ones, so the gain is honest.

Uses the frame split saved by finetune.py (logs/real_split.json).
Writes logs/postprocess.json and logs/postprocess.csv to the model folder.
"""

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from streakclean.model import UNet
from streakclean.train import PairDataset, pick_device

ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = [round(t, 2) for t in np.arange(0.20, 0.71, 0.05)]
WIDEN = [0, 1, 2]


def frame_of(name):
    return name.split("__")[0]


@torch.no_grad()
def predict(model, ds, device, tta, batch=32):
    """Probabilities and true masks for a dataset, as uint8 (prob x 255) to save memory."""
    probs, truths = [], []
    for i in range(0, len(ds), batch):
        xs, ys = zip(*(ds[j] for j in range(i, min(i + batch, len(ds)))))
        x = torch.stack(xs).to(device)
        if tta:
            p = torch.sigmoid(model(x))
            p += torch.flip(torch.sigmoid(model(torch.flip(x, [3]))), [3])
            p += torch.flip(torch.sigmoid(model(torch.flip(x, [2]))), [2])
            p += torch.rot90(torch.sigmoid(model(torch.rot90(x, 1, [2, 3]))), -1, [2, 3])
            p /= 4
        else:
            p = torch.sigmoid(model(x))
        probs.append((p[:, 0].cpu().numpy() * 255).astype(np.uint8))
        truths.append((torch.stack(ys)[:, 0].numpy() > 0.5))
    return np.concatenate(probs), np.concatenate(truths)


def score(probs, truths, thr, widen):
    tp = fp = fn = 0
    k = np.ones((2 * widen + 1, 2 * widen + 1), np.uint8) if widen else None
    cut = int(round(thr * 255))
    for p, t in zip(probs, truths):
        m = (p > cut).astype(np.uint8)
        if k is not None and m.any():
            m = cv2.dilate(m, k)
        m = m.astype(bool)
        tp += int((m & t).sum())
        fp += int((m & ~t).sum())
        fn += int((~m & t).sum())
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    I = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": P, "recall": R, "f1": F, "iou": I}


def main():
    ap = argparse.ArgumentParser(description="Tune post-processing on real val frames, score real test frames.")
    ap.add_argument("--model", default=str(ROOT / "outputs_finetune"),
                    help="fine-tune output folder (holds checkpoints/best.pt and logs/real_split.json)")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder holding real/")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    mdir, data = Path(a.model), Path(a.data)
    ck_path, split_path = mdir / "checkpoints/best.pt", mdir / "logs/real_split.json"
    for p in (ck_path, split_path, data / "real/images"):
        if not p.exists():
            sys.exit(f"Not found: {p}")
    with open(split_path) as f:
        split = json.load(f)["frames"]
    img_dir, mask_dir = data / "real/images", data / "real/masks"
    names = sorted(p.name for p in img_dir.iterdir() if p.suffix.lower() == ".png")
    files = {k: [n for n in names if frame_of(n) in set(split[k])] for k in ("val", "test")}
    print(f"Real val: {len(files['val'])} pieces ({len(split['val'])} frames) | "
          f"real test: {len(files['test'])} pieces ({len(split['test'])} frames)")

    device = pick_device(a.device)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    model = UNet(in_channels=cfg.get("in_channels", 1), base=cfg.get("base", 16))
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    print(f"Model: {ck_path} | device {device}")

    val_ds = PairDataset(img_dir, mask_dir, files=files["val"])
    test_ds = PairDataset(img_dir, mask_dir, files=files["test"])

    print("Tuning on real val frames...")
    rows, best = [], None
    for tta in (False, True):
        probs, truths = predict(model, val_ds, device, tta)
        for thr, w in itertools.product(THRESHOLDS, WIDEN):
            r = score(probs, truths, thr, w)
            rows.append({"tta": tta, "threshold": thr, "widen": w, **{k: round(v, 4) for k, v in r.items()}})
            if best is None or r["f1"] > best[1]["f1"]:
                best = ((tta, thr, w), r)
    (b_tta, b_thr, b_w), b_val = best
    print(f"  best on val: TTA {'on' if b_tta else 'off'}, threshold {b_thr}, widen {b_w} px "
          f"-> F1 {b_val['f1']:.3f} (P {b_val['precision']:.3f} R {b_val['recall']:.3f})")
    with open(mdir / "logs/postprocess.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
        w_.writeheader()
        w_.writerows(rows)

    print("Scoring real test frames (untouched)...")
    p0, t0 = predict(model, test_ds, device, False)
    default = score(p0, t0, 0.5, 0)
    p1, t1 = (p0, t0) if not b_tta else predict(model, test_ds, device, True)
    tuned = score(p1, t1, b_thr, b_w)

    print("\nReal test frames:")
    print(f"  {'settings':38s} {'P':>6s} {'R':>6s} {'F1':>6s} {'IoU':>6s}")
    for label, r in (("default (threshold 0.5, no TTA)", default),
                     (f"tuned (TTA {'on' if b_tta else 'off'}, thr {b_thr}, widen {b_w})", tuned)):
        print(f"  {label:38s} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f} {r['iou']:6.3f}")
    with open(mdir / "logs/postprocess.json", "w") as f:
        json.dump({"chosen": {"tta": b_tta, "threshold": b_thr, "widen": b_w}, "val_best": b_val,
                   "test_default": default, "test_tuned": tuned}, f, indent=2)
    print(f"\nSaved {mdir / 'logs/postprocess.json'} and postprocess.csv (every setting tried on val)")


if __name__ == "__main__":
    main()
