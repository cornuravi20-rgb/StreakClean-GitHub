"""Turn the StreaksYolo dataset (trail BOXES) into trail MASKS for training.

StreaksYolo: Zenodo 14047944, CC BY 4.0 (cite it). Real Stellina smart-telescope
frames, 640x640 JPEG. Each label line is: class cx cy w h (0-1 of the image).
Images with no label file have no trail.

A trail is a straight line through its box, along one of the two diagonals
(or along the box itself when the box is very thin). For each box this script:
  1. measures the light along both diagonals and keeps the brighter one
  2. fits the line more exactly on the brightest pixels near it
  3. measures the trail's width across the line
  4. draws the mask, and scores how sure it is (z: light along the line
     compared with the grain). Low scores are listed so you can look at them.

Run from the src/ folder:

    python -m streakclean.streaksyolo ../data/raw/streaksyolo/StreaksYoloDataset --out ../data/real_sy

Output:
    <out>/<split>/images/   grey PNG (same as our other real data)
    <out>/<split>/masks/    0 / 255
    <out>/clean/            the images with no trail (backgrounds for v4)
    <out>/check_<split>.png an overview (image | mask) of 24 examples to check by eye
    <out>/unsure.csv        boxes the script was not sure about
The original train / validation / test split is kept: test stays a real test set.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

EXTS = (".jpeg", ".jpg", ".png")
SPLITS = {"train": "train", "validation": "val", "test": "test"}


def _excess(gray):
    """Light above the local sky, lightly smoothed, and the grain level."""
    u8 = np.clip(gray * 255, 0, 255).astype(np.uint8)
    sky = cv2.medianBlur(u8, 31).astype(np.float32) / 255.0
    ex = cv2.GaussianBlur(gray - sky, (0, 0), 1.0)
    sigma = 1.4826 * float(np.median(np.abs(ex - np.median(ex)))) + 1e-6
    return ex, sigma


def _profile(ex, p0, p1, offsets=(0,)):
    """Light along the segment p0-p1 (max over the given sideways offsets)."""
    p0, p1 = np.asarray(p0, np.float32), np.asarray(p1, np.float32)
    n = int(max(np.hypot(*(p1 - p0)), 2))
    t = np.linspace(0, 1, n)[:, None]
    pts = p0 + (p1 - p0) * t
    d = (p1 - p0) / (np.hypot(*(p1 - p0)) + 1e-6)
    nrm = np.array([-d[1], d[0]], np.float32)
    h, w = ex.shape
    vals = []
    for o in offsets:
        q = pts + nrm * o
        x = np.clip(np.round(q[:, 0]).astype(int), 0, w - 1)
        y = np.clip(np.round(q[:, 1]).astype(int), 0, h - 1)
        vals.append(ex[y, x])
    return np.max(vals, axis=0)


def trail_in_box(ex, sigma, box, shape):
    """Best line for one YOLO box. Returns (p0, p1, width, z)."""
    h, w = shape
    cx, cy, bw, bh = box
    x0, x1 = (cx - bw / 2) * w, (cx + bw / 2) * w
    y0, y1 = (cy - bh / 2) * h, (cy + bh / 2) * h
    cands = [((x0, y0), (x1, y1)), ((x0, y1), (x1, y0))]
    if bw * w < 12:                                   # thin box: a vertical line
        cands = [((cx * w, y0), (cx * w, y1))]
    elif bh * h < 12:                                 # flat box: a horizontal line
        cands = [((x0, cy * h), (x1, cy * h))]

    def score(p0, p1):
        on = _profile(ex, p0, p1, (-1, 0, 1))
        side = 0.5 * (_profile(ex, p0, p1, (-7,)) + _profile(ex, p0, p1, (7,)))
        return float(np.median(on - side))

    scores = [score(*c) for c in cands]
    best = int(np.argmax(scores))
    p0, p1 = cands[best]
    # how clearly the chosen diagonal beat the other one (1 = only one candidate)
    margin = 1.0 if len(scores) == 1 else (scores[best] - min(scores)) / (abs(scores[best]) + 1e-6)
    # refine: fit a line to the bright pixels within 6 px of the chosen diagonal
    yy, xx = np.mgrid[0:h, 0:w]
    a, b = np.array(p0, np.float32), np.array(p1, np.float32)
    d = (b - a) / (np.hypot(*(b - a)) + 1e-6)
    nrm = np.array([-d[1], d[0]])
    tt = (xx - a[0]) * d[0] + (yy - a[1]) * d[1]
    ss = (xx - a[0]) * nrm[0] + (yy - a[1]) * nrm[1]
    near = (np.abs(ss) <= 6) & (tt >= 0) & (tt <= np.hypot(*(b - a)))
    bright = near & (ex > 2 * sigma)
    if bright.sum() > 20:
        pts = np.stack([xx[bright], yy[bright]], 1).astype(np.float32)
        wts = ex[bright]
        m = (pts * wts[:, None]).sum(0) / wts.sum()
        cov = ((pts - m) * wts[:, None]).T @ (pts - m) / wts.sum()
        _, vecs = np.linalg.eigh(cov)
        d2 = vecs[:, -1]
        if abs(float(d2 @ d)) > 0.97:                 # only accept a small correction
            d2 = d2 if d2 @ d > 0 else -d2
            L = float(np.hypot(*(b - a)))
            ta = float((a - m) @ d2)
            a, b = m + d2 * ta, m + d2 * (ta + L)
    # width: across-line profile, median along the line, half of its peak
    offs = np.arange(-10, 11)
    across = np.array([np.median(_profile(ex, a, b, (o,))) for o in offs])
    peak = across[8:13].max()
    base = np.median(np.r_[across[:4], across[-4:]])
    width = int(np.clip(((across - base) > 0.5 * (peak - base)).sum() + 1, 3, 15))
    on = _profile(ex, a, b, (-1, 0, 1))
    side = 0.5 * (_profile(ex, a, b, (-8,)) + _profile(ex, a, b, (8,)))
    z = float(np.median(on - side)) / sigma * np.sqrt(max(len(on), 1)) / 10
    return tuple(a), tuple(b), width, z, margin


def convert_one(img_path, label_path):
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, None, []
    g = gray.astype(np.float32) / 255.0
    ex, sigma = _excess(g)
    mask = np.zeros(gray.shape, np.uint8)
    info = []
    for line in Path(label_path).read_text().split("\n"):
        parts = line.split()
        if len(parts) < 5:
            continue
        box = tuple(float(v) for v in parts[1:5])
        p0, p1, width, z, margin = trail_in_box(ex, sigma, box, gray.shape)
        cv2.line(mask, tuple(int(round(v)) for v in p0), tuple(int(round(v)) for v in p1),
                 255, width, cv2.LINE_8)
        info.append((width, z, margin))
    return gray, mask, info


def overview(rows, path):
    tiles = []
    for gray, mask, name in rows[:24]:
        g = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
        over = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        over[m > 0] = (0.5 * over[m > 0] + [0, 0, 128]).astype(np.uint8)
        t = np.hstack([cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), over])
        cv2.putText(t, name, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
        tiles.append(t)
    if not tiles:
        return
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows2 = [np.hstack([tiles[i], np.zeros((256, 8, 3), np.uint8), tiles[i + 1]])
             for i in range(0, len(tiles), 2)]
    cv2.imwrite(str(path), np.vstack(rows2))


def cut_patches(out, size=256, starts=(0, 192, 384), p_empty=0.15, seed=0):
    """Cut the 640x640 trail images into 256x256 tiles (the size the model trains on).

    Keeps every tile with a trail, and a few tiles without one (real grain and
    stars, so the model also sees real skies where it must mark nothing).
    Writes <out>/patches/<split>/images and masks.
    """
    rng = np.random.default_rng(seed)
    counts = {}
    for split in ("train", "val", "test"):
        src = out / split
        if not (src / "images").is_dir():
            continue
        dst = out / "patches" / split
        (dst / "images").mkdir(parents=True, exist_ok=True)
        (dst / "masks").mkdir(parents=True, exist_ok=True)
        n_trail = n_empty = 0
        for p in sorted((src / "images").glob("*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(str(src / "masks" / p.name), cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                continue
            h, w = img.shape
            for y in starts:
                for x in starts:
                    if y + size > h or x + size > w:
                        continue
                    m = mask[y:y + size, x:x + size]
                    has = int((m > 127).sum()) >= 30
                    if not has and rng.random() > p_empty:
                        continue
                    name = f"{p.stem}_y{y}x{x}.png"
                    cv2.imwrite(str(dst / "images" / name), img[y:y + size, x:x + size])
                    cv2.imwrite(str(dst / "masks" / name), m if has else np.zeros_like(m))
                    n_trail += has
                    n_empty += not has
        counts[split] = (n_trail, n_empty)
        print(f"patches {split:5s}: {n_trail:5,} with a trail | {n_empty:4,} without -> {dst}")
    return counts


def main():
    ap = argparse.ArgumentParser(description="StreaksYolo boxes -> trail masks")
    ap.add_argument("root", help="the StreaksYoloDataset folder (holding train/ validation/ test/)")
    ap.add_argument("--out", default="../data/real_sy")
    ap.add_argument("--min-z", type=float, default=3.0, help="list boxes below this score as unsure")
    ap.add_argument("--patches-only", action="store_true",
                    help="skip the conversion; only cut <out>/<split> into 256x256 patches")
    ap.add_argument("--skip-unsure", action="store_true",
                    help="put images with an unsure box in <out>/<split>_unsure/ instead of the main set")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    if a.patches_only:
        cut_patches(out)
        return
    (out / "clean").mkdir(parents=True, exist_ok=True)
    unsure, unsure_rows = [], []
    for src, dst in SPLITS.items():
        img_dir, lab_dir = root / src / "images", root / src / "labels"
        if not img_dir.exists():
            print(f"skip {src}: {img_dir} not found")
            continue
        (out / dst / "images").mkdir(parents=True, exist_ok=True)
        (out / dst / "masks").mkdir(parents=True, exist_ok=True)
        n_trail = n_clean = 0
        rows = []
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in EXTS:
                continue
            lab = lab_dir / (p.stem + ".txt")
            name = f"sy_{dst}_{p.stem}.png"
            if not lab.exists() or not lab.read_text().strip():
                gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if gray is not None:
                    cv2.imwrite(str(out / "clean" / name), gray)
                    n_clean += 1
                continue
            gray, mask, info = convert_one(p, lab)
            if gray is None:
                continue
            bad = [(w_, z_, m_) for w_, z_, m_ in info if z_ < a.min_z or m_ < 0.5]
            for width, z, margin in bad:
                unsure.append((dst, name, width, round(z, 2), round(margin, 2)))
            if bad and len(unsure_rows) < 24:
                unsure_rows.append((gray, mask, name))
            target = out / (dst + "_unsure") if (bad and a.skip_unsure) else out / dst
            (target / "images").mkdir(parents=True, exist_ok=True)
            (target / "masks").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target / "images" / name), gray)
            cv2.imwrite(str(target / "masks" / name), mask)
            if bad and a.skip_unsure:
                continue
            n_trail += 1
            if len(rows) < 24 and n_trail % max(1, 7) == 1:
                rows.append((gray, mask, name))
        overview(rows, out / f"check_{dst}.png")
        print(f"{dst:5s}: {n_trail:5,} trail images -> masks | {n_clean:4,} clean -> {out / 'clean'}")
    overview(unsure_rows, out / "check_unsure.png")
    with open(out / "unsure.csv", "w", newline="") as f:
        csv.writer(f).writerows([("split", "file", "width", "z", "diagonal_margin")] + unsure)
    print(f"Unsure boxes (z < {a.min_z}): {len(unsure)}  -> {out / 'unsure.csv'}")
    print(f"Check by eye: {out}/check_train.png, check_val.png, check_test.png, check_unsure.png")
    cut_patches(out)


if __name__ == "__main__":
    main()
