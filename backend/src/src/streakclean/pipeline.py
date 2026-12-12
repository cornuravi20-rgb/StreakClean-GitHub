"""StreakClean full pipeline: find satellite trails, then remove them.

Steps for every image:
    1. detect   the U-Net gives a trail probability for every pixel
                (with the tuned settings: TTA, threshold, widen)
    2. mask     pixels above the threshold become the trail mask
    3. grow     the mask is grown a little more so the faint trail edges go too
    4. remove   the trail's light is estimated and subtracted, keeping the real
                stars and grain under it (or, with --method telea, the masked
                pixels are cut out and filled in from the surrounding sky)

Run from the src/ folder:

    # clean one photo (any size, grayscale or colour)
    python -m streakclean.pipeline path/to/photo.png

    # clean 20 synthetic test images and score them against the trail-free originals
    python -m streakclean.pipeline ../data_v2/synthetic/test/images --limit 20 \
        --clean ../data_v2/synthetic/test/clean

    # clean 12 real images (no trail-free originals exist, so pictures only)
    python -m streakclean.pipeline ../data/real/images --limit 12

The model is found automatically (the newest fine-tuned best.pt in the project),
or give it with --checkpoint. Saved in outputs/cleaned/ (or --out):

    <name>_cleaned.png   the image with the trail removed (same bit depth as the input)
    <name>_mask.png      the area that was filled in, white = removed
    <name>_compare.png   original | detected trail | cleaned (| trail-free original)
    overview.png         all comparisons in one picture
    scores.csv           with --clean: MSE, PSNR and SSIM before and after cleaning
"""

import argparse
import csv
import json
import re
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

from scipy.ndimage import median_filter

from .predict import EXTS, label, load_model, predict_prob
from .train import pick_device

ROOT = Path(__file__).resolve().parents[2]
SECOND_PASS_PX = 5  # how much wider the second cleaning pass looks around each trail
FAIR_MARGIN = 8  # pixels around a true trail scored against the trail-free original
DEFAULTS = {"tta": True, "threshold": 0.5, "widen": 1}  # the settings tuned on real val frames


# ---------------------------------------------------------------- finding the model

def find_checkpoint():
    """Newest best.pt in the project, preferring fine-tuned v2 models."""
    found = [p for p in ROOT.glob("outputs*/**/best.pt")]
    if not found:
        return None

    def rank(p):
        s = str(p).lower()
        return ("finetune" in s, "v2" in s, p.stat().st_mtime)

    return max(found, key=rank)


def load_settings(ck_path):
    """Tuned settings from logs/postprocess.json next to the model, if evaluate.py made one."""
    js = ck_path.parent.parent / "logs/postprocess.json" if ck_path else None
    if js is not None and js.exists():
        with open(js) as f:
            chosen = json.load(f).get("chosen", {})
        return {**DEFAULTS, **chosen}, js
    return dict(DEFAULTS), None


# ---------------------------------------------------------------- reading and writing

def read_image(path):
    """Returns (pixels as float32 0..1 with shape HxW or HxWx3, max value of the file type)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None, None
    if img.ndim == 3:
        img = img[..., :3]  # drop a transparency channel
    peak = 65535.0 if img.dtype == np.uint16 else 255.0
    return img.astype(np.float32) / peak, peak


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def find_clean(clean_dir, name):
    """Trail-free original for an image. The synthetic set shares one clean patch
    between its trail versions: x_p0000_v9.png comes from clean/x_p0000.png."""
    for cand in (name, re.sub(r"_v\d+(\.\w+)$", r"\1", name)):
        if (clean_dir / cand).exists():
            return clean_dir / cand
    return None


def save_image(path, img, peak):
    dtype = np.uint16 if peak > 255 else np.uint8
    cv2.imwrite(str(path), np.round(np.clip(img, 0, 1) * peak).astype(dtype))


# ---------------------------------------------------------------- detection

def detect(model, gray, device, tta):
    """Trail probability for every pixel, averaged over flipped copies when tta is on."""
    if not tta:
        return predict_prob(model, gray, device)
    p = predict_prob(model, gray, device)
    p += predict_prob(model, np.ascontiguousarray(gray[:, ::-1]), device)[:, ::-1]
    p += predict_prob(model, np.ascontiguousarray(gray[::-1, :]), device)[::-1, :]
    p += np.rot90(predict_prob(model, np.ascontiguousarray(np.rot90(gray, 1)), device), -1)
    return p / 4


def grow(mask, px):
    if px <= 0:
        return mask
    return cv2.dilate(mask, np.ones((2 * px + 1, 2 * px + 1), np.uint8))


# ---------------------------------------------------------------- removal

def sky_noise(gray):
    """Typical pixel-to-pixel noise of the sky (robust, stars barely affect it)."""
    return 1.4826 * float(np.median(np.abs(gray - np.median(gray)))) + 1e-6


def inpaint(img, mask, radius=5, method="telea", noise=False, seed=0):
    """Fill the white pixels of mask from their surroundings.

    method "telea" or "ns" are OpenCV's two inpainting methods. With noise=True,
    matching sky grain is added on top so the filled area is not unnaturally smooth
    (looks more natural, but scores a little lower against a trail-free original).
    """
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    channels = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    rng = np.random.default_rng(seed)
    out = []
    for ch in channels:
        ch = np.ascontiguousarray(ch, dtype=np.float32)
        # OpenCV's inpainting gives wrong, overly bright fills on float images,
        # so it runs on a 16-bit copy (65,536 levels, no visible precision loss)
        ch16 = np.round(np.clip(ch, 0, 1) * 65535).astype(np.uint16)
        filled = cv2.inpaint(ch16, mask, radius, flag).astype(np.float32) / 65535
        if noise:
            sigma = sky_noise(ch[mask == 0]) if (mask == 0).any() else 0.0
            filled[mask > 0] += rng.normal(0, sigma, int((mask > 0).sum())).astype(np.float32)
        out.append(filled)
    return out[0] if img.ndim == 2 else np.stack(out, axis=-1)


def _along_median(excess, piece, length, across=1):
    """Median of the excess light along one straight trail piece.

    The piece is turned so the trail runs left to right, and every pixel gets the
    median of a window `length` pixels along the trail and `across` pixels across it
    (only pixels inside the piece count). The result is turned back. Along the
    trail its brightness changes slowly, while grain and stars change fast, so the
    median keeps the trail and drops the rest.
    """
    h, w = excess.shape
    ys, xs = np.nonzero(piece)
    vx, vy, cx, cy = cv2.fitLine(np.stack([xs, ys], 1).astype(np.float32),
                                 cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    D = int(np.ceil(np.hypot(h, w))) + 2
    R = cv2.getRotationMatrix2D((float(cx), float(cy)), float(np.degrees(np.arctan2(vy, vx))), 1.0)
    R[0, 2] += D / 2 - cx
    R[1, 2] += D / 2 - cy
    ex_r = cv2.warpAffine(np.where(piece, excess, 0).astype(np.float32), R, (D, D))
    in_r = cv2.warpAffine(piece.astype(np.float32), R, (D, D)) > 0.5
    rows = np.nonzero(in_r.any(axis=1))[0]
    cols = np.nonzero(in_r.any(axis=0))[0]
    if len(rows) == 0:
        return np.zeros_like(excess)
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    a = np.where(in_r[r0:r1, c0:c1], ex_r[r0:r1, c0:c1], np.nan)
    a = np.pad(a, ((across // 2, across // 2), (length // 2, length // 2)), constant_values=np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        win = np.lib.stride_tricks.sliding_window_view(a, (across, length))
        win = win.reshape(*win.shape[:2], -1)
        med = np.nanmedian(win, axis=-1)
        # few samples = a bump on the side of the mask (often a star next to the
        # trail), not the trail itself: estimate no trail light there
        med[np.sum(~np.isnan(win), axis=-1) < max(3, (across * length) // 3)] = 0
    full = np.zeros((D, D), np.float32)
    full[r0:r1, c0:c1] = np.nan_to_num(np.where(in_r[r0:r1, c0:c1], med, 0))
    return cv2.warpAffine(full, R, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _rotate_piece(excess, piece):
    """Turn one trail piece so it runs left to right. Returns (excess, inside) turned."""
    h, w = excess.shape
    ys, xs = np.nonzero(piece)
    vx, vy, cx, cy = cv2.fitLine(np.stack([xs, ys], 1).astype(np.float32),
                                 cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    D = int(np.ceil(np.hypot(h, w))) + 2
    R = cv2.getRotationMatrix2D((float(cx), float(cy)), float(np.degrees(np.arctan2(vy, vx))), 1.0)
    R[0, 2] += D / 2 - cx
    R[1, 2] += D / 2 - cy
    ex_r = cv2.warpAffine(np.where(piece, excess, 0).astype(np.float32), R, (D, D))
    in_r = cv2.warpAffine(piece.astype(np.float32), R, (D, D)) > 0.5
    return ex_r, in_r


def _patchy(excess, piece, sigma):
    """True for trails whose brightness keeps jumping on and off along their length
    (dashed trails merged into one piece). A few stars under a smooth trail do not count."""
    ex_r, in_r = _rotate_piece(excess, piece)
    cols = np.nonzero(in_r.sum(axis=0) >= 2)[0]
    if len(cols) < 20:
        return False
    prof = np.array([np.median(ex_r[in_r[:, c], c]) for c in cols])
    width = float(np.median(in_r[:, cols].sum(axis=0)))
    trend = median_filter(prof, size=41, mode="nearest")
    return float(np.mean(np.abs(prof - trend) > 3 * 1.25 * sigma / np.sqrt(width))) > 0.4


def _piece_length(piece):
    ys, xs = np.nonzero(piece)
    _, (a, b), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    return max(a, b)


# window shapes (along, across) for the median. The long one suits smooth trails;
# the short one dashed trails and single dashes, whose brightness changes quickly
LONG, SHORT, SHORT_PIECE = (41, 1), (7, 5), 60


def drop_lone_dots(mask, max_area=400, min_elong=2.0, near=30):
    """Remove small round marks that stand alone: those are stars, not trails.

    A trail piece is long and thin. A single dash can be short and round too,
    but it always has other dashes lined up near it, so only round marks with no
    other mark within `near` pixels are dropped.
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    out = mask.copy()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > max_area:
            continue
        piece = lab == i
        ys, xs = np.nonzero(piece)
        if len(xs) >= 3:
            _, (a, b), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
            if max(a, b) / max(min(a, b), 1.0) >= min_elong:
                continue  # long and thin: a trail
        around = grow(piece.astype(np.uint8) * 255, near) > 0
        if not ((lab > 0) & (lab != i) & around).any():
            out[piece] = 0
    return out


def grow_to_sky(img, mask, sigma, max_px=12, min_contrast=4.0):
    """Grow the mask of very bright trails until its edge reaches plain sky, so the
    trail's glow goes too.

    Only trail pieces at least `min_contrast` times the sky noise brighter than the
    sky are grown (fainter trails have no glow worth removing, and growing them
    would swallow nearby stars). Pixels just outside such a piece are added while
    they are clearly brighter (1 sky-noise level, after light smoothing) than the
    sky further out.
    """
    gray = to_gray(img).astype(np.float32)
    far = inpaint(gray, grow(mask, max_px + 3))          # sky level without the glow
    excess = cv2.GaussianBlur(gray, (0, 0), 1.5) - far
    n, lab = cv2.connectedComponents((mask > 0).astype(np.uint8))
    seeds = np.zeros_like(mask)
    for i in range(1, n):
        piece = lab == i
        if np.median(excess[piece]) > min_contrast * sigma:
            seeds[piece] = 255
    if not seeds.any():
        return mask
    bright = excess > sigma
    m = seeds.copy()
    for _ in range(max_px):
        ring = (grow(m, 1) > 0) & (m == 0) & bright
        if not ring.any():
            break
        m[ring] = 255
    return np.maximum(mask, m)


def subtract_trail(img, mask, radius=5, saturated=0.98, seed=0):
    """Remove the trail by subtracting its light, keeping the real sky underneath.

    A satellite trail is extra light on top of the sky. Under all but the brightest
    trails the stars and grain are still there, so instead of filling a hole:
      1. inpainting gives a smooth estimate of the sky under the trail
      2. image minus that estimate = trail light + grain + stars
      3. a median along the trail direction keeps only the trail light
         (a short window for dashed trails, a long one for the rest)
      4. that trail light is subtracted from the original image
    Pixels the trail pushed to the maximum value (saturated) hold no sky
    information, so those are filled from the surroundings with sky grain added.
    """
    channels = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    n, lab = cv2.connectedComponents((mask > 0).astype(np.uint8))
    rng = np.random.default_rng(seed)
    out = []
    for ch in channels:
        ch = np.ascontiguousarray(ch, dtype=np.float32)
        sigma = sky_noise(ch[mask == 0]) if (mask == 0).any() else 0.0
        sky = inpaint(ch, mask, radius)
        excess = np.where(mask > 0, ch - sky, 0).astype(np.float32)
        trail = np.zeros_like(ch)
        for i in range(1, n):
            piece = lab == i
            if piece.sum() < 20:  # a tiny bit: a plain local median is enough
                trail[piece] = np.maximum(cv2.medianBlur(np.clip(excess, 0, 1), 5)[piece], 0)
                continue
            est = _along_median(excess, piece, *LONG)
            if _patchy(excess, piece, sigma):
                # dashed trail merged into one piece: follow its on/off pattern
                est = _along_median(excess, piece, *SHORT)
            elif _piece_length(piece) < SHORT_PIECE:
                # a single dash or short bit: follow its shape at the ends, but a sharp
                # peak above its steady brightness is a star under it, so keep that
                est = np.minimum(_along_median(excess, piece, *SHORT), est + 2 * sigma)
            trail[piece] = np.maximum(est[piece], 0)
        cleaned = ch - trail
        sat = (ch >= saturated) & (mask > 0)
        if sat.any():
            cleaned[sat] = sky[sat] + rng.normal(0, sigma, int(sat.sum())).astype(np.float32)
        out.append(np.clip(cleaned, 0, 1))
    return out[0] if img.ndim == 2 else np.stack(out, axis=-1)


# ---------------------------------------------------------------- scores

def mse(a, b):
    return float(np.mean((a - b) ** 2))


def psnr(a, b):
    m = mse(a, b)
    return float("inf") if m == 0 else float(10 * np.log10(1.0 / m))


def ssim(a, b):
    """Structural similarity (standard Gaussian-window version), 1 = identical."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = 0.01 ** 2, 0.03 ** 2

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a ** 2
    var_b = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(s.mean())


# ---------------------------------------------------------------- pictures

def viewer(gray):
    """One contrast stretch, used for every panel so they look the same."""
    lo, hi = np.percentile(gray, 1), np.percentile(gray, 99.5)
    return lambda x: (np.clip((to_gray(x) - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)


def comparison(img, mask, cleaned, clean=None, size=256):
    show = viewer(to_gray(img))

    def panel(x):
        return cv2.cvtColor(cv2.resize(show(x), (size, size), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_GRAY2BGR)

    orig = panel(img)
    over = orig.copy()
    over[cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 0] = (0, 0, 255)
    over = cv2.addWeighted(orig, 0.55, over, 0.45, 0)
    tiles = [label(orig, "original"), label(over, "detected trail"), label(panel(cleaned), "cleaned")]
    if clean is not None:
        tiles.append(label(panel(clean), "trail-free original"))
    return np.hstack(tiles)


# ---------------------------------------------------------------- main

def clean_one(model, img, device, s, grow_px=2, radius=5, method="subtract", noise=False,
              true_mask=None):
    """Everything for one image: returns (probability, removal mask, cleaned image).

    With true_mask (white = trail) the model is skipped and that mask is used:
    this measures how well removal works when detection is perfect.
    """
    if true_mask is None:
        prob = detect(model, to_gray(img), device, s["tta"])
        mask = ((prob > s["threshold"]) * 255).astype(np.uint8)
        mask = grow(drop_lone_dots(mask), s["widen"])
    else:
        prob = (true_mask > 127).astype(np.float32)
        mask = ((true_mask > 127) * 255).astype(np.uint8)
    fill = grow(mask, grow_px)
    if fill.any() and (fill > 0).mean() <= 0.5:
        out_px = fill == 0
        sigma = sky_noise(to_gray(img)[out_px]) if out_px.any() else 0.0
        fill = grow_to_sky(img, fill, sigma)
    if not fill.any() or (fill > 0).mean() > 0.5:
        # nothing found, or "trail" over half the image (something is wrong, e.g.
        # a very different kind of image): leave the image untouched
        return prob, fill, img.copy()
    if method == "subtract":
        cleaned = subtract_trail(img, fill, radius=radius)
        # second pass: widen the area a little and subtract again, with the sky now
        # estimated from beyond any leftover glow. Removes faint trail light left at the
        # edges (above all when the detected mask is a bit too narrow); where nothing
        # is left over it removes almost nothing.
        return prob, fill, subtract_trail(cleaned, grow(fill, SECOND_PASS_PX), radius=radius)
    return prob, fill, inpaint(img, fill, radius, method, noise)


def main():
    ap = argparse.ArgumentParser(description="Detect and remove satellite trails.")
    ap.add_argument("inputs", nargs="+", help="image files and/or folders")
    ap.add_argument("--checkpoint", help="model file (default: newest fine-tuned best.pt found)")
    ap.add_argument("--true-masks", help="folder of true trail masks with the same file names: "
                                         "skip the model and remove exactly these areas "
                                         "(shows removal quality with perfect detection)")
    ap.add_argument("--reference", help="folder of exact reference images (look-alikes, no trails; "
                                        "made by make_dataset in test/reference). With --clean, "
                                        "the FAIR scores compare with these directly")
    ap.add_argument("--masks", help="folder of true trail masks, used only for FAIR scoring with "
                                    "--clean (the model still does the detection)")
    ap.add_argument("--clean", help="folder of trail-free originals with the same file names, "
                                    "to score the cleaning (optional)")
    ap.add_argument("--out", default=str(ROOT / "outputs/cleaned"))
    ap.add_argument("--threshold", type=float, help="override the tuned threshold")
    ap.add_argument("--no-tta", action="store_true", help="faster, slightly less accurate")
    ap.add_argument("--grow", type=int, default=2, help="extra pixels removed around the trail (default 2)")
    ap.add_argument("--radius", type=int, default=5, help="how far inpainting looks for sky (default 5)")
    ap.add_argument("--method", choices=["subtract", "telea", "ns"], default="subtract",
                    help="subtract (default): remove the trail's light and keep the sky under it; "
                         "telea / ns: cut the trail out and fill the hole")
    ap.add_argument("--noise", action="store_true", help="add sky grain to the filled area")
    ap.add_argument("--limit", type=int, help="with a folder, use only this many images")
    ap.add_argument("--seed", type=int, default=0, help="which images --limit picks")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    true_dir = Path(a.true_masks) if a.true_masks else None
    score_dir = Path(a.masks) if a.masks else true_dir
    ref_dir = Path(a.reference) if a.reference else None
    ck_path = Path(a.checkpoint) if a.checkpoint else find_checkpoint()
    if true_dir is None and (ck_path is None or not ck_path.exists()):
        sys.exit("No model found. Unzip models_v2.zip into the project folder, "
                 "or give the model with --checkpoint path/to/best.pt")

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
    if a.clean and not any(find_clean(Path(a.clean), f.name) for f in files):
        print(f"Note: no matching trail-free originals found in {a.clean}, so no scores.")

    s, src = load_settings(ck_path)
    if a.threshold is not None:
        s["threshold"] = a.threshold
    if a.no_tta:
        s["tta"] = False

    device = pick_device(a.device)
    model = None
    if true_dir is None:
        model, ck = load_model(ck_path, device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clean_dir = Path(a.clean) if a.clean else None
    if true_dir is None:
        print(f"Model: {ck_path} | device {device}")
    else:
        print(f"No model: using the true masks in {true_dir} (perfect detection)")
    print(f"Settings: TTA {'on' if s['tta'] else 'off'}, threshold {s['threshold']}, "
          f"widen {s['widen']} px, grow {a.grow} px, method {a.method}"
          f"{' + sky grain' if a.noise else ''}"
          f"{f'  (from {src.name})' if src else '  (defaults)'}")

    rows, panels = [], []
    for f in files:
        img, peak = read_image(f)
        if img is None:
            print(f"Skipped (cannot read): {f.name}")
            continue
        tm = None
        if true_dir is not None:
            tm = cv2.imread(str(true_dir / f.name), cv2.IMREAD_GRAYSCALE)
            if tm is None or tm.shape != img.shape[:2]:
                print(f"Skipped (no matching true mask): {f.name}")
                continue
        _, fill, cleaned = clean_one(model, img, device, s, a.grow, a.radius, a.method, a.noise, tm)
        save_image(out / f"{f.stem}_cleaned.png", cleaned, peak)
        cv2.imwrite(str(out / f"{f.stem}_mask.png"), fill)

        clean = None
        share = (fill > 0).mean()
        note = (f"removed {int((fill > 0).sum()):,} pixels" if share <= 0.5 else
                f"WARNING: model marked {share:.0%} of the image as trail, left unchanged")
        ref = find_clean(clean_dir, f.name) if clean_dir is not None else None
        if ref is not None:
            clean, _ = read_image(ref)
            if clean is not None and clean.shape == img.shape:
                g_in, g_out, g_ref = to_gray(img), to_gray(cleaned), to_gray(clean)
                r = {"image": f.name,
                     "mse_before": mse(g_in, g_ref), "mse_after": mse(g_out, g_ref),
                     "psnr_before": psnr(g_in, g_ref), "psnr_after": psnr(g_out, g_ref),
                     "ssim_before": ssim(g_in, g_ref), "ssim_after": ssim(g_out, g_ref)}
                tm_score = None
                ref_img = None
                if ref_dir is not None and (ref_dir / f.name).exists():
                    ref_img, _ = read_image(ref_dir / f.name)
                if ref_img is not None and ref_img.shape == img.shape:
                    # EXACT fair reference: the same image with its look-alikes but no trails
                    g_fair = to_gray(ref_img)
                    r.update({"fair_mse_before": mse(g_in, g_fair), "fair_mse_after": mse(g_out, g_fair),
                              "fair_ssim_before": ssim(g_in, g_fair), "fair_ssim_after": ssim(g_out, g_fair)})
                    note += (f" | fair MSE {r['fair_mse_before']:.6f} -> {r['fair_mse_after']:.6f}")
                elif score_dir is not None:
                    tm_score = cv2.imread(str(score_dir / f.name), cv2.IMREAD_GRAYSCALE)
                if ref_img is None and tm_score is not None and tm_score.shape == img.shape[:2]:
                    # FAIR reference: the trail-free original near the true trails, and
                    # the input itself everywhere else. Stars and look-alikes away from
                    # the trails must stay exactly as they were; removing them is an error.
                    near = grow(((tm_score > 127) * 255).astype(np.uint8), FAIR_MARGIN) > 0
                    g_fair = np.where(near, g_ref, g_in)
                    r.update({"fair_mse_before": mse(g_in, g_fair), "fair_mse_after": mse(g_out, g_fair),
                              "fair_ssim_before": ssim(g_in, g_fair), "fair_ssim_after": ssim(g_out, g_fair)})
                    note += (f" | fair MSE {r['fair_mse_before']:.6f} -> {r['fair_mse_after']:.6f}")
                elif ref_img is None:
                    note += (f" | PSNR {r['psnr_before']:.1f} -> {r['psnr_after']:.1f} dB"
                             f" | SSIM {r['ssim_before']:.4f} -> {r['ssim_after']:.4f}")
                rows.append(r)
            else:
                clean = None
        panels.append(comparison(img, fill, cleaned, clean))
        print(f"{f.name}: {note}")

    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / "scores.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

        def avg(k, rs=rows):
            v = [r[k] for r in rs if k in r and np.isfinite(r[k])]
            return float(np.mean(v)) if v else float("nan")

        def pooled_psnr(m):
            return float("inf") if m == 0 else 10 * np.log10(1.0 / m)

        print(f"\nAverage over {len(rows)} images (higher PSNR/SSIM and lower MSE = closer to trail-free):")
        print(f"  MSE   {avg('mse_before'):.6f} -> {avg('mse_after'):.6f}")
        print(f"  PSNR  {avg('psnr_before'):.2f} -> {avg('psnr_after'):.2f} dB")
        print(f"  SSIM  {avg('ssim_before'):.4f} -> {avg('ssim_after'):.4f}")
        fair = [r for r in rows if "fair_mse_after" in r]
        if fair:
            mb, ma = avg("fair_mse_before", fair), avg("fair_mse_after", fair)
            print(f"\nFAIR scores over {len(fair)} images (only the trails should change; "
                  f"look-alikes and stars away from trails must stay):")
            print(f"  MSE   {mb:.6f} -> {ma:.6f}")
            print(f"  PSNR  {pooled_psnr(mb):.2f} -> {pooled_psnr(ma):.2f} dB   (from the average MSE)")
            print(f"  SSIM  {avg('fair_ssim_before', fair):.4f} -> {avg('fair_ssim_after', fair):.4f}")
        print(f"Scores per image: {out / 'scores.csv'}")
    if len(panels) > 1:
        width = max(p.shape[1] for p in panels)
        panels = [np.pad(p, ((0, 0), (0, width - p.shape[1]), (0, 0))) for p in panels]
        cv2.imwrite(str(out / "overview.png"), np.vstack(panels[:20]))
        print(f"Overview: {out / 'overview.png'}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
