"""v4 generator: real ASTA trails transplanted onto new backgrounds, plus painted
trails, heavier grain and cut (broken or partial) trails.

Run from the src/ folder:

    # preview only (one picture, nothing else written)
    python -m streakclean.transplant --backgrounds ../data/real_sy/clean --real-extra ../data/real_sy/train --preview ../outputs/v4_preview.png

    # build the dataset
    python -m streakclean.transplant --backgrounds ../data/real_sy/clean ../data/raw/clean_asta \\
        --real-extra ../data/real_sy/train --output ../data_v4_extra --variants 3

How a transplant works
  1. Each real trail piece from the ASTA *training* frames (never the real
     val/test frames, so the real scores stay honest) is split into sky and
     trail light with the subtraction method: trail light = image - cleaned image.
     Its brightness is stored in units of that image's grain.
  2. That trail layer, with its mask, is flipped, rotated, shifted, made
     brighter or fainter and sometimes cut into pieces.
  3. It is added onto a clean background patch. The mask moves with it, so it
     still fits exactly.

Output (same layout as make_dataset, so training works unchanged):
    <output>/<split>/images/  masks/  clean/  (reference/ for test)  metadata.csv
File names start with v4_, so these folders can be copied into an existing
dataset (for example data_v3/synthetic) without overwriting anything.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .make_dataset import (EXTS, SPLITS, group_name, load_image, prepare_output,
                           save_image, split_sources)
from .synth import add_distractors, add_trails, extract_patches, sky_level

ROOT = Path(__file__).resolve().parents[2]
PATCH = 256
MIN_SIGMA = 0.004   # trail brightness floor on smooth skies (--min-sigma; v5 smooth set: 0.012)
GAIN = (0.5, 1.6)   # transplants: brightness relative to the original trail (--gain)
P_FAINT = 0.0       # share of samples kept faint/thin even in a bright set (--p-faint)
BOOST = 1.0         # painted-trail brightness in the bright samples (--painted-boost)
VIS_MIN = 1.5       # below this (in grain units) a trail counts as unseen and the sample is redone
MIN_SEEN = 1.5      # faintest trail, in units of the final grain (same as the painted "faint" type)


# ---------------------------------------------------------------- the real split

def train_frames(real_dir, split_json=None, test_share=0.25, val_share=0.15, seed=42):
    """Telescope frames that the fine-tuning used for TRAINING only.

    Uses the real_split.json written by finetune.py when given, otherwise
    repeats finetune.py's split with its default settings (same result).
    """
    if split_json:
        with open(split_json) as f:
            return set(json.load(f)["frames"]["train"])
    from .finetune import split_by_frame
    files = sorted(p.name for p in Path(real_dir).iterdir() if p.suffix.lower() == ".png")
    frames, _ = split_by_frame(files, test_share, val_share, seed)
    return set(frames["train"])


# ---------------------------------------------------------------- trail bank

def extract_trail(img, mask):
    """Split a real trail piece into its trail light (no sky, no stars) and mask.

    Returns (layer in units of the image's grain, mask 0/1), or None if the
    piece has no usable trail.
    """
    from .pipeline import grow, sky_noise, subtract_trail
    m = (mask > 127).astype(np.uint8)
    if m.sum() < 30:
        return None
    fill = grow(m * 255, 3)
    sigma = sky_noise(img[fill == 0]) if (fill == 0).any() else 0.0
    if sigma <= 1e-4:
        return None
    cleaned = subtract_trail(img, fill)
    layer = np.clip(img - cleaned, 0, None) * (fill > 0)
    if np.median(layer[m > 0]) < 0.5 * sigma:
        return None                                   # too faint to separate (it is brightened later anyway)
    return (layer / sigma).astype(np.float16), m


def build_bank(real_dir, frames, limit=None, seed=0):
    """Trail layers from the real pieces of the given frames (frames=None: all)."""
    img_dir, mask_dir = Path(real_dir) / "images", Path(real_dir) / "masks"
    files = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in EXTS and (frames is None or p.stem.split("__")[0] in frames))
    if limit and len(files) > limit:
        files = list(np.random.default_rng(seed).choice(files, limit, replace=False))
    bank = []
    for p in files:
        mp = mask_dir / p.name
        if not mp.exists():
            continue
        img = load_image(p, color=False)
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None or img.shape != mask.shape:
            continue
        got = extract_trail(img, mask)
        if got is not None:
            bank.append(got)
    return bank


# ---------------------------------------------------------------- moving and cutting

def _place(layer, mask, rng, size=PATCH):
    """Random flip, rotation, shift and crop/pad to the patch size."""
    layer = layer.astype(np.float32)
    mask = mask.astype(np.float32)
    if layer.shape[0] > size or layer.shape[1] > size:
        # bigger piece (e.g. 640x640 StreaksYolo): take a patch-sized window on the trail
        ys, xs = np.nonzero(mask)
        k = int(rng.integers(len(ys)))
        y0 = int(np.clip(ys[k] - size // 2, 0, max(layer.shape[0] - size, 0)))
        x0 = int(np.clip(xs[k] - size // 2, 0, max(layer.shape[1] - size, 0)))
        layer, mask = layer[y0:y0 + size, x0:x0 + size], mask[y0:y0 + size, x0:x0 + size]
    if rng.random() < 0.5:
        layer, mask = layer[:, ::-1], mask[:, ::-1]
    if rng.random() < 0.5:
        layer, mask = layer[::-1], mask[::-1]
    h, w = layer.shape
    angle = float(rng.uniform(0, 360))
    dx, dy = rng.uniform(-0.25, 0.25, 2) * size
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[:, 2] += (dx + (size - w) / 2, dy + (size - h) / 2)
    layer = cv2.warpAffine(np.ascontiguousarray(layer), M, (size, size), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (size, size), flags=cv2.INTER_LINEAR)
    return layer, (mask > 0.5).astype(np.uint8)


def cut_trail(layer, mask, rng):
    """Break a trail into pieces, or let it stop partway, like a real one that
    flickers, passes behind cloud, or enters/leaves the field mid-exposure."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return layer, mask
    pts = np.stack([xs, ys], 1).astype(np.float32)
    mean = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - mean, full_matrices=False)
    d = vt[0]                                         # direction along the trail
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    u = (xx - mean[0]) * d[0] + (yy - mean[1]) * d[1]
    lo, hi = float(u[mask > 0].min()), float(u[mask > 0].max())
    length = hi - lo
    keep = np.ones(mask.shape, np.float32)
    if rng.random() < 0.4:
        # stops partway: keep one stretch of 30-85 % of the length
        frac = rng.uniform(0.3, 0.85)
        a = rng.uniform(lo, hi - frac * length)
        keep[(u < a) | (u > a + frac * length)] = 0
    else:
        # broken: 1-4 gaps of 6-40 px
        for _ in range(int(rng.integers(1, 5))):
            g = rng.uniform(6, 40)
            a = rng.uniform(lo, max(lo, hi - g))
            keep[(u >= a) & (u <= a + g)] = 0
    keep = cv2.GaussianBlur(keep, (0, 0), 1.0)        # soft ends, like real ones
    new_mask = ((mask > 0) & (keep > 0.5)).astype(np.uint8)
    if new_mask.sum() < 20:
        return layer, mask
    return layer * keep, new_mask


# ---------------------------------------------------------------- grain

def degrade_params(rng, p_grain=0.5, p_stretch=0.3, p_jpeg=0.4):
    """One random set of camera/compression effects (applied the same way to
    the image, its clean version and its reference)."""
    return {
        "grain": float(rng.uniform(0.5, 2.5)) if rng.random() < p_grain else 0.0,
        "stretch": float(rng.uniform(1.3, 2.5)) if rng.random() < p_stretch else 1.0,
        "jpeg": int(rng.integers(35, 86)) if rng.random() < p_jpeg else 0,
        "seed": int(rng.integers(1 << 30)),
    }


def degrade(img, prm, sigma):
    """Heavier grain, a harsh contrast stretch (phone and WhatsApp look, which
    pushes grain to pure black/white) and JPEG blocks."""
    out = img.astype(np.float32)
    if prm["grain"]:
        noise = np.random.default_rng(prm["seed"]).normal(0, prm["grain"] * max(sigma, 0.004), out.shape)
        out = out + noise.astype(np.float32)
    if prm["stretch"] != 1.0:
        mid = float(np.median(img))
        out = (out - mid) * prm["stretch"] + mid
    out = np.clip(out, 0, 1)
    if prm["jpeg"]:
        u8 = (out * 255 + 0.5).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, prm["jpeg"]])
        out = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
    return out


# ---------------------------------------------------------------- trails over stars

def bright_stars(patch, min_area=6):
    """Centres and radii of bright, round stars in a patch."""
    sky = float(np.median(patch))
    sigma = 1.4826 * float(np.median(np.abs(patch - sky))) + 1e-6
    bright = (patch > sky + 8 * sigma).astype(np.uint8)
    n, _, stats, cents = cv2.connectedComponentsWithStats(bright, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area or max(w, h) / max(1, min(w, h)) > 2.5 or area / float(w * h) < 0.3:
            continue
        cx, cy = cents[i]
        if 20 <= cx <= patch.shape[1] - 20 and 20 <= cy <= patch.shape[0] - 20:
            out.append((float(cx), float(cy), float(np.sqrt(area / np.pi))))
    return out


def through_star(layer, mask, star):
    """Shift a placed trail so it runs straight over the given star (as in real
    frames, where a satellite crosses a bright star or a cluster)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return layer, mask
    pts = np.stack([xs, ys], 1).astype(np.float32)
    mean = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - mean, full_matrices=False)
    d = vt[0]
    nrm = np.array([-d[1], d[0]], np.float32)
    c = np.array(star[:2], np.float32)
    u = (pts - mean) @ d
    t_star = float((c - mean) @ d)
    along = 0.0
    if not (u.min() + 10 <= t_star <= u.max() - 10):   # star beyond the trail's ends: slide it along
        along = t_star - float(np.clip(t_star, u.min() + 10, u.max() - 10))
    shift = nrm * float((c - mean) @ nrm) + d * along
    M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    h, w = mask.shape
    layer = cv2.warpAffine(layer.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR)
    mask = (cv2.warpAffine(mask.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
    return layer, mask


# ---------------------------------------------------------------- one sample

def make_sample(patch, rng, bank, p_empty=0.15, p_transplant=0.5, p_cut=0.35,
                p_distractor=0.45, degrade_kw=None, p_star=0.0, tries=4):
    """Returns (image, mask 0/1, clean, reference, kind).

    A sample whose trail cannot be seen against its sky (a faint or beaded trail
    lost in a dense star field) is made again: training on invisible trails
    teaches the model to guess."""
    for _ in range(tries):
        out = _make_sample(patch, rng, bank, p_empty, p_transplant, p_cut, p_distractor, degrade_kw, p_star)
        img, mask, _, ref, _ = out
        if not mask.any():
            return out
        _, sig = sky_level(ref)
        lit = np.percentile((img - ref)[mask > 0], 75)       # the lit part (beads, dashes)
        if lit >= VIS_MIN * max(sig, MIN_SIGMA) * 0.8:
            return out
    return out


def _make_sample(patch, rng, bank, p_empty, p_transplant, p_cut, p_distractor, degrade_kw, p_star):
    from . import synth
    _, sigma = sky_level(patch)
    sigma = max(float(sigma), MIN_SIGMA)             # smooth skies: keep trails visible
    faint = rng.random() < P_FAINT                   # a faint/thin sample, even in a bright set
    synth.BRIGHT_SCALE = 1.0 if faint else BOOST
    min_seen = VIS_MIN if faint else MIN_SEEN
    gain = (0.5, 1.2) if faint else GAIN
    stars = bright_stars(patch) if p_star > 0 else []
    prm = degrade_params(rng, **(degrade_kw or {}))
    noise_up = float(np.sqrt(1 + prm["grain"] ** 2))  # how much the extra grain raises the noise
    r = rng.random()
    if r < p_empty:
        base = patch.copy()
        if rng.random() < p_distractor:
            base, _ = add_distractors(base, rng)
        img, mask, kind = base.copy(), np.zeros(patch.shape, np.uint8), "empty"
    elif bank and r < p_empty + (1 - p_empty) * p_transplant:
        base = patch.copy()
        if rng.random() < p_distractor:
            base, _ = add_distractors(base, rng)
        layer_sum = np.zeros(patch.shape, np.float32)
        mask = np.zeros(patch.shape, np.uint8)
        crossed = False
        for k in range(1 if rng.random() < 0.8 else 2):
            lay, m = bank[int(rng.integers(len(bank)))]
            lay, m = _place(lay, m, rng)
            if k == 0 and stars and rng.random() < p_star:
                lay, m = through_star(lay, m, stars[int(rng.integers(len(stars)))])
                crossed = True                        # keep it whole: no cut over the star
            elif rng.random() < p_cut:
                lay, m = cut_trail(lay, m, rng)
            if not m.any():
                continue
            # brightness in units of the final grain: vary the original, but never
            # below MIN_SEEN (a trail nobody could see would teach the model to guess)
            med = float(np.median(lay[m > 0]))
            c = max(med * float(rng.uniform(*gain)) / noise_up, min_seen)
            layer_sum += lay * sigma * (c * noise_up / max(med, 1e-6))
            mask |= m
        img, kind = np.clip(base + layer_sum, 0, 1), "transplant" + (":star" if crossed else "")
    else:
        img, mask, used, base = add_trails(patch, rng, p_distractor=p_distractor, return_base=True,
                                           types=["faint", "thin"] if faint else None)
        kind = "painted:" + "+".join(used)
        if mask.any() and stars and rng.random() < p_star:
            lay, m = through_star(img - base, mask, stars[int(rng.integers(len(stars)))])
            img, mask, kind = np.clip(base + lay, 0, 1), m, kind + ":star"
        elif mask.any() and rng.random() < p_cut:
            lay, m = cut_trail(img - base, mask, rng)
            img, mask, kind = np.clip(base + lay, 0, 1), m, kind + ":cut"
    if mask.any() and prm["grain"]:
        # painted faint trails: don't bury them under the extra grain
        med = float(np.median((img - base)[mask > 0])) / sigma
        prm["grain"] = float(min(prm["grain"], np.sqrt(max((med / min_seen) ** 2 - 1, 0))))
    return (degrade(img, prm, sigma), mask.astype(np.uint8), degrade(patch, prm, sigma),
            degrade(base, prm, sigma), kind)


# ---------------------------------------------------------------- backgrounds

def background_patches(path, rng, max_patches, scales=(1.0, 0.5, 0.25)):
    """Clean 256x256 patches from one image, at a few sizes (phone photos are
    large; shrunk copies look like the shared/WhatsApp versions)."""
    img = load_image(path, color=False)
    if img is None:
        return []
    out = []
    for s in scales:
        im = img if s == 1.0 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if min(im.shape) < PATCH:
            continue
        out += extract_patches(im)
    if len(out) > max_patches:
        idx = rng.choice(len(out), max_patches, replace=False)
        out = [out[i] for i in idx]
    return out


def preview(bank, sources, rng, out_path, n=12, dkw=None, p_star=0.0):
    rows, tiles = [], []
    for i in range(n):
        pats = background_patches(sources[i % len(sources)], rng, 4)
        if not pats:
            continue
        img, mask, clean, _, kind = make_sample(pats[int(rng.integers(len(pats)))], rng, bank,
                                                p_empty=0.0, p_transplant=0.6, degrade_kw=dkw, p_star=p_star)
        def u8(a):
            return cv2.cvtColor((np.clip(a, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        t = np.hstack([u8(clean), u8(img), u8(mask.astype(np.float32))])
        cv2.putText(t, kind[:40], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
        tiles.append(t)
    for i in range(0, len(tiles) - 1, 2):
        rows.append(np.hstack([tiles[i], np.zeros((PATCH, 8, 3), np.uint8), tiles[i + 1]]))
    cv2.imwrite(str(out_path), np.vstack(rows))
    print(f"Preview (clean | with trail | mask): {out_path}")


# ---------------------------------------------------------------- main

def parse_args():
    ap = argparse.ArgumentParser(description="Build the v4 extra training set.")
    ap.add_argument("--backgrounds", nargs="+", required=True,
                    help="folders of clean images (no trails): phone photos, telescope skies, smooth skies")
    ap.add_argument("--real", default=str(ROOT / "data/real"), help="real trails (images/ and masks/)")
    ap.add_argument("--real-extra", nargs="*", default=[],
                    help="more real trails to transplant, all of them used, e.g. ../data/real_sy/train "
                         "(StreaksYolo TRAIN split only; never its val/test)")
    ap.add_argument("--split-json", help="real_split.json from the fine-tuning run (optional, safest)")
    ap.add_argument("--output", default=str(ROOT / "data_v4_extra"))
    ap.add_argument("--variants", type=int, default=3, help="samples per background patch")
    ap.add_argument("--max-patches", type=int, default=20, help="background patches per source image")
    ap.add_argument("--p-empty", type=float, default=0.15)
    ap.add_argument("--p-transplant", type=float, default=0.5, help="share of trails that are real transplants")
    ap.add_argument("--p-cut", type=float, default=0.35, help="share of trails cut into pieces or stopped partway")
    ap.add_argument("--bank-limit", type=int, default=3000, help="real trail pieces to use at most")
    ap.add_argument("--p-star", type=float, default=0.0,
                    help="share of transplants moved to run over a bright star in the patch (v5: 0.35)")
    ap.add_argument("--p-grain", type=float, default=0.5, help="share with extra grain (smooth skies: lower)")
    ap.add_argument("--p-stretch", type=float, default=0.3, help="share with a harsh contrast stretch")
    ap.add_argument("--p-jpeg", type=float, default=0.4, help="share with JPEG blocks")
    ap.add_argument("--min-sigma", type=float, default=0.004,
                    help="treat the grain as at least this, so trails on very smooth skies stay "
                         "clearly visible (v5 smooth set: 0.012)")
    ap.add_argument("--min-seen", type=float, default=1.5,
                    help="faintest trail, in units of the grain (brighter set: 2.5)")
    ap.add_argument("--gain", type=float, nargs=2, default=[0.5, 1.6], metavar=("LOW", "HIGH"),
                    help="transplanted trails: brightness range relative to the original (brighter set: 1.0 2.5)")
    ap.add_argument("--p-faint", type=float, default=0.0,
                    help="share of samples kept faint and thin (faint and thin types; real trails "
                         "not brightened) while the rest are bright (v5: 0.35)")
    ap.add_argument("--painted-boost", type=float, default=1.0,
                    help="painted trails: multiply their brightness (brighter set: 1.6)")
    ap.add_argument("--preset", choices=["v4", "v5"],
                    help="v5: smooth / star-field skies for the Pro model: trails over stars, bright "
                         "trails, little extra grain (any setting given on the command line still wins)")
    ap.add_argument("--prefix", default="v4", help="start of every file name (v5 for the smooth set)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--preview", help="only save a preview picture to this path")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.preset == "v5":
        given = {x.split("=")[0] for x in sys.argv[1:] if x.startswith("--")}
        v5 = {"p_star": 0.6, "p_faint": 0.35, "p_grain": 0.15, "p_stretch": 0.05, "p_jpeg": 0.2, "min_sigma": 0.02,
              "min_seen": 3.0, "gain": [1.5, 3.5], "painted_boost": 2.0, "prefix": "v5",
              "output": str(ROOT / "data_v5_extra")}
        for k, v in v5.items():
            if "--" + k.replace("_", "-") not in given:
                setattr(a, k, v)
    return a


def main():
    a = parse_args()
    rng = np.random.default_rng(a.seed)
    sources = sorted(p for d in a.backgrounds for p in Path(d).rglob("*") if p.suffix.lower() in EXTS)
    if not sources:
        sys.exit(f"No images found in {a.backgrounds}")
    print(f"Backgrounds: {len(sources):,} images")

    frames = train_frames(Path(a.real) / "images", a.split_json)
    print(f"Real trails: using the {len(frames)} fine-tune TRAINING frames only")
    bank = build_bank(a.real, frames, a.bank_limit, a.seed)
    print(f"Trail bank: {len(bank):,} real ASTA trail pieces")
    for extra in a.real_extra:
        more = build_bank(extra, None, a.bank_limit, a.seed)
        print(f"  + {len(more):,} from {extra}")
        bank += more

    dkw = {"p_grain": a.p_grain, "p_stretch": a.p_stretch, "p_jpeg": a.p_jpeg}
    global MIN_SIGMA, MIN_SEEN, GAIN, P_FAINT, BOOST
    MIN_SIGMA, MIN_SEEN, GAIN = a.min_sigma, a.min_seen, tuple(a.gain)
    P_FAINT, BOOST = a.p_faint, a.painted_boost
    from . import synth
    synth.MIN_NOISE = a.min_sigma
    synth.BRIGHT_SCALE = a.painted_boost
    if a.preview:
        preview(bank, sources, rng, a.preview, dkw=dkw, p_star=a.p_star)
        return

    out = Path(a.output)
    prepare_output(out, a.overwrite, ref_splits=("test",))
    groups = sorted({group_name(p, "__") for p in sources})
    labels = dict(zip(groups, split_sources(len(groups), {"val": 0.1, "test": 0.1}, rng)))
    counts = {s: 0 for s in SPLITS}
    writers = {}
    files = {s: open(out / s / "metadata.csv", "w", newline="") for s in SPLITS}
    for s in SPLITS:
        writers[s] = csv.writer(files[s])
        writers[s].writerow(["image", "mask", "clean", "source", "kind", "n_mask_px"])
    try:
        for k, src in enumerate(sources, 1):
            split = labels[group_name(src, "__")]
            for j, patch in enumerate(background_patches(src, rng, a.max_patches)):
                for v in range(a.variants):
                    img, mask, clean, ref, kind = make_sample(
                        patch, rng, bank, a.p_empty, a.p_transplant, a.p_cut, degrade_kw=dkw, p_star=a.p_star)
                    name = f"{a.prefix}_{src.stem}_p{j:03d}_v{v}.png"
                    d = out / split
                    save_image(d / "images" / name, img)
                    save_image(d / "clean" / name, clean)
                    cv2.imwrite(str(d / "masks" / name), mask * 255)
                    if split == "test":
                        save_image(d / "reference" / name, ref)
                    writers[split].writerow([name, name, name, src.name, kind, int(mask.sum())])
                    counts[split] += 1
            if k % 25 == 0 or k == len(sources):
                print(f"  {k}/{len(sources)} images | " + " ".join(f"{s} {counts[s]:,}" for s in SPLITS))
    finally:
        for f in files.values():
            f.close()
    print(f"Done: {out}  (" + ", ".join(f"{s} {counts[s]:,}" for s in SPLITS) + ")")


if __name__ == "__main__":
    main()
