"""Measure how real and synthetic trails differ.

Run from the src/ folder:

    python -m streakclean.compare_trails

For each trail (one connected piece of a mask) it measures:

    mask width     how wide the mask is, in pixels (area / length)
    visible width  how wide the trail looks in the image: the full width at half
                   of its peak brightness (FWHM), from its brightness profile
    mask / visible how much wider the mask is than the visible trail
    contrast (SNR) how far the trail's peak rises above the sky, in units of the
                   sky's noise. 3 or less is barely visible.
    sky noise      the background's noise level (0 to 1 scale)

and prints real against synthetic, with what to change in the generator.

Saves to outputs/analysis/:
    trail_measurements.csv   one row per trail
    trail_comparison.png     histograms, real against synthetic
    trail_examples.png       a few trails with their masks and measured widths
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MIN_LENGTH = 30        # pixels: shorter pieces are too short to measure
BAND = 20              # pixels each side of the trail axis used for the profile


# ---------------------------------------------------------------- measuring

def read_pair(img_dir, mask_dir, name):
    img = cv2.imread(str(img_dir / name), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(mask_dir / name), cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        return None, None
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    return img.astype(np.float32) / scale, mask > 127


def sky_noise(img, mask):
    """Robust noise level of the sky: pixels well away from any trail."""
    away = ~cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    sky = img[away]
    if sky.size < 500:
        sky = img.ravel()
    med = np.median(sky)
    return float(med), float(1.4826 * np.median(np.abs(sky - med)) + 1e-6)


def measure_trails(img, mask):
    """One dict per measurable trail piece in a mask."""
    out = []
    bg, noise = sky_noise(img, mask)
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for k in range(1, n):
        ys, xs = np.nonzero(labels == k)
        if len(xs) < 20:
            continue
        pts = np.stack([xs, ys], 1).astype(np.float32)
        centre = pts.mean(0)
        cov = np.cov((pts - centre).T)
        evals, evecs = np.linalg.eigh(cov)
        axis = evecs[:, 1]                      # along the trail
        normal = np.array([-axis[1], axis[0]])  # across the trail
        along = (pts - centre) @ axis
        length = float(along.max() - along.min() + 1)
        if length < MIN_LENGTH or evals[1] < 4 * evals[0]:  # too short or not line-like
            continue
        mask_width = len(xs) / length

        # brightness profile across the trail, over the stretch the mask covers
        a = (xx - centre[0]) * axis[0] + (yy - centre[1]) * axis[1]
        d = (xx - centre[0]) * normal[0] + (yy - centre[1]) * normal[1]
        sel = (a >= along.min()) & (a <= along.max()) & (np.abs(d) <= BAND)
        dist = np.abs(d[sel])
        vals = img[sel] - bg
        bins = np.arange(0, BAND + 1)
        prof = np.array([np.median(vals[(dist >= b) & (dist < b + 1)])
                         if np.any((dist >= b) & (dist < b + 1)) else np.nan for b in bins[:-1]])
        if np.isnan(prof[0]):
            continue
        peak = float(np.nanmax(prof[:3]))
        snr = peak / noise
        visible = np.nan
        if snr >= 2:  # half-maximum width only means something for a visible trail
            below = np.nonzero(prof < peak / 2)[0]
            if len(below):
                i = below[0]
                # interpolate where the profile crosses half its peak
                p0, p1 = prof[i - 1] if i > 0 else peak, prof[i]
                frac = (p0 - peak / 2) / (p0 - p1) if p0 != p1 else 0.0
                visible = 2 * ((i - 1 if i > 0 else 0) + 0.5 + frac)
        out.append({"mask_width": mask_width, "visible_width": visible,
                    "ratio": mask_width / visible if visible and visible > 0 else np.nan,
                    "snr": snr, "noise": noise, "length": length})
    return out


def collect(img_dir, mask_dir, n, seed, label):
    if not img_dir.is_dir() or not mask_dir.is_dir():
        sys.exit(f"Folder not found: {img_dir} or {mask_dir}")
    files = sorted(p.name for p in img_dir.iterdir() if p.suffix.lower() == ".png")
    random.Random(seed).shuffle(files)
    rows, examples, checked = [], [], 0
    for name in files:
        img, mask = read_pair(img_dir, mask_dir, name)
        if img is None or not mask.any():
            continue
        checked += 1
        for t in measure_trails(img, mask):
            t.update({"set": label, "file": name})
            rows.append(t)
            if len(examples) < 4 and not np.isnan(t["visible_width"]):
                examples.append((img, mask, t))
        if checked >= n:
            break
    return rows, examples, checked


# ---------------------------------------------------------------- report

def stats(values):
    v = np.array([x for x in values if x is not None and not np.isnan(x)])
    if not len(v):
        return None
    return np.percentile(v, 25), np.median(v), np.percentile(v, 75), len(v)


def fmt(s):
    return "      n/a" if s is None else f"{s[1]:6.2f} ({s[0]:.2f}-{s[2]:.2f})"


def stretch(img):
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)


def save_plots(real, syn, ex_real, ex_syn, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    keys = [("mask_width", "Mask width (px)", (0, 40)),
            ("visible_width", "Visible width, FWHM (px)", (0, 20)),
            ("ratio", "Mask width / visible width", (0, 8)),
            ("snr", "Trail contrast (peak / sky noise)", (0, 60))]
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for a, (k, title, rng) in zip(ax, keys):
        for rows, name, color in ((real, "real", "#d1495b"), (syn, "synthetic", "#2e86ab")):
            v = [r[k] for r in rows if not np.isnan(r[k])]
            if v:
                a.hist(np.clip(v, *rng), bins=30, range=rng, alpha=0.55, density=True,
                       label=f"{name} (n={len(v)})", color=color)
        a.set_title(title)
        a.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "trail_comparison.png", dpi=150)
    plt.close(fig)

    rows = []
    for label, exs in (("REAL", ex_real), ("SYNTHETIC", ex_syn)):
        for img, mask, t in exs:
            pic = cv2.cvtColor((stretch(img) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            over = pic.copy()
            over[edge > 0] = (0, 255, 255)  # mask outline in yellow
            text = f"{label} mask {t['mask_width']:.1f}px vis {t['visible_width']:.1f}px"
            for p in (pic, over):
                cv2.rectangle(p, (0, 0), (256, 18), (0, 0, 0), -1)
            cv2.putText(over, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
            rows.append(np.hstack([pic, over]))
    if rows:
        cv2.imwrite(str(out_dir / "trail_examples.png"), np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description="Compare real and synthetic trails.")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--synthetic-split", default="test", help="which synthetic split to sample")
    ap.add_argument("--n", type=int, default=400, help="images with a trail to measure from each set")
    ap.add_argument("--out", default=str(ROOT / "outputs/analysis"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    syn = data / "synthetic" / a.synthetic_split
    print("Measuring real trails...")
    real, ex_real, n_real = collect(data / "real/images", data / "real/masks", a.n, a.seed, "real")
    print("Measuring synthetic trails...")
    synth, ex_syn, n_syn = collect(syn / "images", syn / "masks", a.n, a.seed, "synthetic")
    if not real or not synth:
        sys.exit("No measurable trails found in one of the sets.")

    with open(out / "trail_measurements.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["set", "file", "mask_width", "visible_width", "ratio",
                                          "snr", "noise", "length"])
        w.writeheader()
        for r in real + synth:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    save_plots(real, synth, ex_real, ex_syn, out)

    rows = [("Mask width (px)", "mask_width"), ("Visible width, FWHM (px)", "visible_width"),
            ("Mask / visible width", "ratio"), ("Contrast, peak / sky noise", "snr"),
            ("Sky noise (0-1 scale)", "noise")]
    print(f"\nTrails measured: real {len(real)} (from {n_real} images), "
          f"synthetic {len(synth)} (from {n_syn} images)")
    print("Median (middle half of trails in brackets):\n")
    print(f"  {'':28s} {'REAL':>22s}   {'SYNTHETIC':>22s}")
    S = {}
    for title, k in rows:
        sr, ss = stats([r[k] for r in real]), stats([r[k] for r in synth])
        S[k] = (sr, ss)
        print(f"  {title:28s} {fmt(sr):>22s}   {fmt(ss):>22s}")
    faint = lambda rs: 100 * np.mean([r["snr"] < 5 for r in rs])
    print(f"  {'Faint trails (contrast < 5)':28s} {faint(real):21.0f}%   {faint(synth):21.0f}%")

    print("\nWhat this suggests for the generator:")
    (rr, rs) = S["ratio"]
    if rr and rs:
        f = rr[1] / rs[1]
        if f > 1.25:
            print(f"  - Real masks are about {f:.1f}x wider than the trail compared with synthetic ones. "
                  f"Make synthetic masks wider (lower the mask threshold or widen them by ~{f:.1f}x).")
        elif f < 0.8:
            print(f"  - Real masks are tighter than synthetic ones (x{f:.1f}). "
                  "Make synthetic masks narrower (raise the mask threshold).")
        else:
            print("  - Mask width relative to the trail is similar. No change needed.")
    (sr, ss) = S["snr"]
    if sr and ss:
        if sr[1] < 0.7 * ss[1]:
            print(f"  - Real trails are fainter against the noise (median contrast {sr[1]:.1f} vs {ss[1]:.1f}). "
                  "Add more faint trails, with brightness set relative to each image's noise.")
        elif sr[1] > 1.4 * ss[1]:
            print(f"  - Real trails are brighter against the noise (median {sr[1]:.1f} vs {ss[1]:.1f}). "
                  "Shift synthetic brightness up.")
        else:
            print("  - Trail contrast against the noise is similar.")
    print(f"\nSaved to {out}: trail_measurements.csv, trail_comparison.png, trail_examples.png")


if __name__ == "__main__":
    main()
