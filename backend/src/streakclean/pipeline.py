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
import os
import numpy as np

from scipy.ndimage import median_filter, uniform_filter1d

from .predict import EXTS, label, load_model, predict_prob
from .train import pick_device

ROOT = Path(__file__).resolve().parents[2]
SECOND_PASS_PX = 5  # how much wider the second cleaning pass looks around each trail
FAIR_MARGIN = 8  # pixels around a true trail scored against the trail-free original
# How the training images look (median sky and grain of 300 clean training pieces,
# 0 = black, 1 = white). Images far from this are adjusted before detection.
TRAIN_SKY, TRAIN_GRAIN = 0.3608, 0.0988
DEFAULTS = {"match_look": True, "lines": True, "tta": True, "threshold": 0.5, "widen": 1,
            "star_repair": False}  # star_repair: the Pro restoration (repair_stars); the app turns it on  # the settings tuned on real val frames


# ---------------------------------------------------------------- finding the model

def find_checkpoint():
    """The best model in the project: fine-tuned models first, then the highest
    version number in the folder name (v3 beats v2), then the newest file.
    Set STREAKCLEAN_MODEL=path/to/best.pt to choose one yourself."""
    import os
    if os.environ.get("STREAKCLEAN_MODEL"):
        return Path(os.environ["STREAKCLEAN_MODEL"])
    found = [p for p in ROOT.glob("outputs*/**/best.pt")]
    if not found:
        return None

    def rank(p):
        s = str(p.relative_to(ROOT)).lower()
        versions = [int(v) for v in re.findall(r"v(\d+)", s)]
        return ("finetune" in s, max(versions, default=0), p.stat().st_mtime)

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

def match_training_look(gray, max_gain=8.0, seed=0):
    """A copy of the image that looks like the training images, for detection only.

    Images already like the training images (sky and grain within normal range)
    are returned unchanged. Others are scaled so their grain matches the training
    grain (at most max_gain times), shifted so the sky matches the training sky,
    and, if still smoother than the training images, given a little extra grain.
    Returns (copy, what was done).
    """
    g = gray.astype(np.float32)
    sky = float(np.median(g))
    grain = sky_noise(g)
    if 0.6 * TRAIN_GRAIN <= grain <= 1.6 * TRAIN_GRAIN and abs(sky - TRAIN_SKY) <= 0.15:
        return g, "unchanged"
    gain = min(TRAIN_GRAIN / max(grain, 1e-6), max_gain)
    out = (g - sky) * gain + TRAIN_SKY
    left = TRAIN_GRAIN ** 2 - (grain * gain) ** 2
    note = f"brightness x{gain:.2f}"
    if left > 0:                                         # still smoother than training: add grain
        extra = float(np.sqrt(left))
        out = out + np.random.default_rng(seed).normal(0, extra, g.shape).astype(np.float32)
        note += f", grain +{extra:.3f}"
    return np.clip(out, 0, 1), note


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


def _line_pieces(mask, min_len=15, min_elong=3.0):
    """Long, thin mask pieces with their direction: (label image, list of pieces)."""
    n, lab = cv2.connectedComponents((mask > 0).astype(np.uint8))
    pieces = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 10:
            continue
        pts = np.stack([xs, ys], 1).astype(np.float32)
        _, (a, b), _ = cv2.minAreaRect(pts)
        length = max(a, b)
        width = max(len(xs) / max(length, 1.0), 1.0)          # average width: area / length
        if length < min_len or length / width < min_elong:
            continue
        vx, vy, cx, cy = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        t = (xs - cx) * vx + (ys - cy) * vy                    # position along the line
        pieces.append({"id": i, "c": (float(cx), float(cy)), "u": (float(vx), float(vy)),
                       "t0": float(t.min()), "t1": float(t.max()), "w": float(width)})
    return lab, pieces


def join_trail_gaps(mask, gray, max_gap=None, max_angle=3.0, min_level=0.4):
    """Fill gaps where one straight trail was detected in several pieces.

    Two long, thin pieces are joined when they lie on the same straight line
    (directions within max_angle degrees, sideways offset under their width)
    and the gap between them is bright too: its extra light is at least
    min_level of the pieces' own. A dark gap (a dashed trail's real gap) stays open.
    max_gap limits the gap length in pixels (None = no limit; the brightness check
    already keeps unrelated pieces apart).
    """
    lab, pieces = _line_pieces(mask)
    if len(pieces) < 2:
        return mask
    g = gray.astype(np.float32)
    sky = cv2.medianBlur(np.clip(g * 255, 0, 255).astype(np.uint8), 31).astype(np.float32) / 255.0
    excess = cv2.GaussianBlur(g - sky, (0, 0), 1.0)
    out = mask.copy()
    for i, a in enumerate(pieces):
        for b in pieces[i + 1:]:
            cos = abs(a["u"][0] * b["u"][0] + a["u"][1] * b["u"][1])
            if cos < np.cos(np.radians(max_angle)):
                continue
            ux, uy = a["u"]
            # where b sits along a's line, and how far to the side
            bx, by = b["c"][0] - a["c"][0], b["c"][1] - a["c"][1]
            side = abs(-uy * bx + ux * by)
            if side > max(a["w"], b["w"], 3.0):
                continue
            tb = bx * ux + by * uy
            b0, b1 = tb - (b["t1"] - b["t0"]) / 2, tb + (b["t1"] - b["t0"]) / 2
            if b0 > a["t1"]:
                g0, g1 = a["t1"], b0
            elif a["t0"] > b1:
                g0, g1 = b1, a["t0"]
            else:
                continue                                    # they overlap: nothing to fill
            if g1 - g0 < 1 or (max_gap is not None and g1 - g0 > max_gap):
                continue
            width = max(3, int(round(max(a["w"], b["w"]))))
            p0 = (int(round(a["c"][0] + ux * g0)), int(round(a["c"][1] + uy * g0)))
            p1 = (int(round(a["c"][0] + ux * g1)), int(round(a["c"][1] + uy * g1)))
            # compare the light on the trail's bright core line (the mask can be
            # wider than the trail) inside the gap with the pieces' own core light
            core, piece_light = _trail_core(excess, a)
            nx, ny = -uy, ux
            t = np.arange(g0, g1 + 1, 1.0, dtype=np.float32)
            vals = _sample(excess, a["c"][0] + ux * t[:, None] + nx * core[None, :],
                           a["c"][1] + uy * t[:, None] + ny * core[None, :])
            gap_light = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
            if piece_light > 0 and gap_light >= min_level * piece_light:
                cv2.line(out, p0, p1, 255, width)
                continue
            # A gap over a big bright object (a star cluster, a galaxy core) fails the
            # test above: the local sky estimate rises with the object, so the trail's
            # extra light there looks small. Judge it on plain brightness instead: a
            # real gap (dashed trail) is as dark as the sky; a gap over a cluster is
            # at least as bright as the trail pieces themselves.
            raw_gap = _sample(g, a["c"][0] + ux * t[:, None] + nx * core[None, :],
                              a["c"][1] + uy * t[:, None] + ny * core[None, :])
            ta = np.arange(a["t0"], a["t1"] + 1, 1.0, dtype=np.float32)
            raw_a = _sample(g, a["c"][0] + ux * ta[:, None] + nx * core[None, :],
                            a["c"][1] + uy * ta[:, None] + ny * core[None, :])
            if np.isfinite(raw_gap).any() and np.isfinite(raw_a).any():
                sky_far = float(np.median(g))
                gap_raw, piece_raw = float(np.nanmedian(raw_gap)), float(np.nanmedian(raw_a))
                if piece_raw > sky_far and gap_raw - sky_far >= (piece_raw - sky_far) \
                        and (g1 - g0) <= 2 * max(a["t1"] - a["t0"], b1 - b0):
                    cv2.line(out, p0, p1, 255, width)
    return out


def _sample(excess, xs, ys):
    h, w = excess.shape
    ok = (xs >= 0) & (xs <= w - 1) & (ys >= 0) & (ys <= h - 1)
    vals = np.full(xs.shape, np.nan, np.float32)
    vals[ok] = excess[np.round(ys[ok]).astype(int), np.round(xs[ok]).astype(int)]
    return vals


def _trail_core(excess, p):
    """Where the trail's bright core sits across a mask piece, and how bright it is.

    A detected mask is often wider than the trail itself. The brightness across the
    piece (median along its length) peaks on the trail; the offsets within half of
    that peak are its core. Returns (core offsets across the line, core light).
    """
    ux, uy = p["u"]
    nx, ny = -uy, ux
    cx, cy = p["c"]
    half = max(2, int(np.ceil(p["w"])))
    offs = np.arange(-half, half + 1, dtype=np.float32)
    t = np.arange(p["t0"], p["t1"] + 1, 1.0, dtype=np.float32)
    vals = _sample(excess, cx + ux * t[:, None] + nx * offs[None, :], cy + uy * t[:, None] + ny * offs[None, :])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prof = np.nanmedian(vals, axis=0)
    if not np.isfinite(prof).any():
        return offs[half:half + 1], 0.0
    prof = np.nan_to_num(prof, nan=-1.0)
    k = int(np.argmax(prof))
    lo = hi = k
    while lo > 0 and prof[lo - 1] >= 0.5 * prof[k]:
        lo -= 1
    while hi < len(prof) - 1 and prof[hi + 1] >= 0.5 * prof[k]:
        hi += 1
    return offs[lo:hi + 1], float(np.median(prof[lo:hi + 1]))


def _refine_on_trail(excess, piece, p, top=0.15):
    """Re-measure a piece's direction from the trail inside it, not from the mask.

    A detected mask can be wider than the trail and a little off its angle. The
    brightest pixels inside the piece (the top share, after light smoothing) lie
    on the trail itself, so a line fitted through them follows the real trail.
    Returns an updated copy of p (centre, direction, extent).
    """
    ys, xs = np.nonzero(piece)
    vals = excess[ys, xs]
    if len(vals) < 20:
        return p
    keep = vals >= np.quantile(vals, 1 - top)
    if keep.sum() < 10:
        return p
    pts = np.stack([xs[keep], ys[keep]], 1).astype(np.float32)
    vx, vy, cx, cy = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    if vx * p["u"][0] + vy * p["u"][1] < 0:              # keep the same orientation
        vx, vy = -vx, -vy
    t = (xs - cx) * vx + (ys - cy) * vy
    q = dict(p)
    q.update(c=(float(cx), float(cy)), u=(float(vx), float(vy)), t0=float(t.min()), t1=float(t.max()))
    return q


def extend_trail_ends(mask, gray, max_px=None, min_level=0.4, step=4, search=3):
    """Extend each straight trail piece at both ends while the trail stays bright.

    The model often finds only part of a trail. The trail's bright core inside the
    piece is found first (the mask can be wider than the trail). Then, step by
    step outward, the extension TRACKS the trail: at each step it looks up to
    `search` pixels to either side for the brightest line and follows it, so a
    slightly wrong starting direction (or a slightly curved trail) does not make
    it drift off a thin trail. It continues while the light on that line is at
    least min_level of the piece's own, and stops at the first stretch of plain
    sky, or at the image edge. max_px limits the reach (None = no limit).
    """
    lab, pieces = _line_pieces(mask)
    if not pieces:
        return mask
    g = gray.astype(np.float32)
    sky = cv2.medianBlur(np.clip(g * 255, 0, 255).astype(np.uint8), 31).astype(np.float32) / 255.0
    excess = cv2.GaussianBlur(g - sky, (0, 0), 1.0)
    h, w = mask.shape
    limit = max_px if max_px is not None else int(np.hypot(h, w))
    out = mask.copy()
    for p in pieces:
        p = _refine_on_trail(excess, lab == p["id"], p)
        core, light = _trail_core(excess, p)
        if light <= 0:
            continue
        ux, uy = p["u"]
        nx, ny = -uy, ux
        cx, cy = p["c"]
        width = max(3, int(round(p["w"])))
        core = core - core.mean()                            # core shape, centred on 0
        centre = float(np.mean(_trail_core(excess, p)[0]))   # where the core sits across the piece
        along = np.arange(-step + 1, 1, 1.0, dtype=np.float32)
        shifts = np.arange(-search, search + 1, dtype=np.float32)
        for t_end, sign in ((p["t1"], 1.0), (p["t0"], -1.0)):
            off, path = centre, []
            for k in range(step, limit + 1, step):
                t = t_end + sign * (k + along)
                best, best_off = None, off
                for d in shifts:                             # look a little to either side
                    o = off + d * 0.5
                    v = _sample(excess, cx + ux * t[:, None] + nx * (o + core)[None, :],
                                cy + uy * t[:, None] + ny * (o + core)[None, :])
                    if np.isnan(v).mean() > 0.5:
                        continue
                    m = float(np.nanmedian(v))
                    if best is None or m > best:
                        best, best_off = m, o
                if best is None:
                    break                                    # reached the image edge
                if best < min_level * light:
                    break                                    # plain sky: the trail ends here
                off = 0.7 * off + 0.3 * best_off             # follow the line smoothly
                tc = t_end + sign * k
                path.append((cx + ux * tc + nx * off, cy + uy * tc + ny * off))
            if path:
                start = (cx + ux * t_end + nx * centre, cy + uy * t_end + ny * centre)
                pts = [start] + path
                for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                    cv2.line(out, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), 255, width)
    return out


def find_faint_lines(gray, known=None, min_len_frac=0.2, z_min=10.0, max_side=1024, max_lines=8):
    """Find long, straight, faint trails that a small local model can miss.

    A trail that is barely brighter than the grain at any one pixel still stands
    out when its light is added up along the whole line (as the eye does). Steps:
      1. remove the smooth sky, measure the grain, mark pixels clearly brighter
         than the grain after light smoothing
      2. a Hough transform proposes straight lines through many such pixels
      3. each candidate is checked along its length: its light must be far above
         chance (z_min) compared with the grain, brighter than the sky just beside
         it, present along most of its length, and not centred on a bright star
         (star spikes)
    known: a mask of trails already found; candidates lying on it are skipped.
    Returns a mask (255 = trail) of the new lines found.
    """
    g = gray.astype(np.float32)
    h0, w0 = g.shape
    scale = min(1.0, max_side / max(h0, w0))
    gs = cv2.resize(g, (int(round(w0 * scale)), int(round(h0 * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else g
    h, w = gs.shape
    sky = cv2.medianBlur(np.clip(gs * 255, 0, 255).astype(np.uint8), 31).astype(np.float32) / 255.0
    ex = cv2.GaussianBlur(gs - sky, (0, 0), 1.0)
    sigma = 1.4826 * float(np.median(np.abs(ex - np.median(ex)))) + 1e-6
    stars = gs >= min(0.98, float(np.quantile(gs, 0.9995)))           # maxed-out / brightest star cores
    on = (ex > 1.0 * sigma).astype(np.uint8)
    diag = float(np.hypot(h, w))
    min_len = max(60.0, min_len_frac * diag)
    lines = cv2.HoughLines(on, 1, np.pi / 360, int(0.5 * min_len))
    out = np.zeros((h, w), np.uint8)
    if lines is None:
        return np.zeros((h0, w0), np.uint8)
    kn = None
    if known is not None and known.any():
        kn = cv2.resize(known, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        kn = cv2.dilate(kn.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    star_lab = cv2.connectedComponentsWithStats(stars.astype(np.uint8))
    star_pts = []
    for i in range(1, star_lab[0]):
        area = star_lab[2][i, cv2.CC_STAT_AREA]
        if area < 8:
            continue
        bw, bh = star_lab[2][i, cv2.CC_STAT_WIDTH], star_lab[2][i, cv2.CC_STAT_HEIGHT]
        if max(bw, bh) > 2.5 * max(min(bw, bh), 1) or area < 0.4 * bw * bh:
            continue                                                   # not round: part of a trail, not a star core
        star_pts.append((star_lab[3][i], np.sqrt(area / np.pi)))
    found = []
    acc = np.zeros((h, w), np.uint8)                                   # accepted lines, widened
    for rho, theta in lines[:200, 0]:
        if len(found) >= max_lines:
            break
        if any(abs(rho - r) < 6 and abs(theta - t) < np.radians(2) for r, t, *_ in found):
            continue                                                   # same line as one already found
        c, s_ = np.cos(theta), np.sin(theta)
        x0, y0 = c * rho, s_ * rho
        ux, uy = -s_, c                                                # along the line
        t = np.arange(-diag, diag, 1.0, dtype=np.float32)
        xs, ys = x0 + ux * t, y0 + uy * t
        inside = (xs >= 8) & (xs < w - 8) & (ys >= 8) & (ys < h - 8)
        if inside.sum() < min_len:
            continue
        t, xs, ys = t[inside], xs[inside], ys[inside]

        def samp(off):                                                 # sideways = along the normal (c, s_)
            xi = np.clip(np.round(xs + c * off).astype(int), 0, w - 1)
            yi = np.clip(np.round(ys + s_ * off).astype(int), 0, h - 1)
            return ex[yi, xi]

        line = np.max([samp(o) for o in (-1, 0, 1)], axis=0)           # the line's light (tolerates 1 px aim error)
        side = 0.5 * (samp(-6) + samp(6))                              # the sky just beside it
        # where along the line is the trail? running mean over 31 px, clearly above the sides
        k = 31
        run = median_filter(line - side, size=k, mode="nearest")    # robust: a few stars on the line don't count
        present = run > 1.0 * sigma / np.sqrt(k) * 1.25 * 2
        # longest stretch where it is present (small breaks allowed)
        present = cv2.morphologyEx(present.astype(np.uint8)[None, :], cv2.MORPH_CLOSE, np.ones((1, 25), np.uint8))[0] > 0
        best, cur, start, bstart = 0, 0, 0, 0
        for i, v in enumerate(present):
            if v:
                if cur == 0:
                    start = i
                cur += 1
                if cur > best:
                    best, bstart = cur, start
            else:
                cur = 0
        if best < min_len:
            continue
        seg = slice(bstart, bstart + best)
        n = best
        diff = (line - side)[seg]
        sx, sy = xs[seg], ys[seg]
        # already accepted (a slightly shifted copy of a line found before)?
        if acc[np.round(sy).astype(int), np.round(sx).astype(int)].mean() > 0.3:
            continue
        # compare with many parallel lines at the same angle elsewhere in the image:
        # grain patterns (JPEG blocks, sensor diagonals) look the same on all of them,
        # a real trail stands out from all of them
        tseg = t[seg]
        null = []
        for d in np.linspace(-0.45, 0.45, 41) * diag:
            if abs(d) < 15:
                continue
            px, py = x0 + c * d + ux * tseg, y0 + s_ * d + uy * tseg
            ok = (px >= 8) & (px < w - 8) & (py >= 8) & (py < h - 8)
            if ok.mean() < 0.6:
                continue
            px, py = px[ok], py[ok]

            def sp(off):
                return ex[np.clip(np.round(py + s_ * off).astype(int), 0, h - 1),
                          np.clip(np.round(px + c * off).astype(int), 0, w - 1)]
            null.append(float(np.median(np.max([sp(o) for o in (-1, 0, 1)], axis=0) - 0.5 * (sp(-6) + sp(6)))))
        if len(null) < 10:
            continue
        null = np.array(null)
        spread = 1.4826 * float(np.median(np.abs(null - np.median(null)))) + 1e-6
        z = (float(np.median(diff)) - float(np.median(null))) / spread
        if z < z_min:
            continue
        # present along most of the stretch, not carried by a few bright stars on the line
        pieces = np.array_split(diff, max(4, n // 40))
        if np.mean([np.median(pc) > 0 for pc in pieces]) < 0.8 or np.median(diff) <= 0.3 * sigma:
            continue
        if kn is not None and kn[np.round(sy).astype(int), np.round(sx).astype(int)].mean() > 0.5:
            continue                                                   # the model already has it
        # star spikes: a straight line running through the centre of a bright, maxed-out star
        spike = False
        for (px, py), radius in star_pts:
            dist = abs((px - x0) * c + (py - y0) * s_)                 # distance of the star from the line
            if dist < max(6.0, radius + 3.0):                          # the line runs through the star's core
                spike = True
                break
        if spike:
            continue
        # the 31 px smoothing and the gap closing above stretch the stretch past the
        # real trail ends: walk each end back to where the line is still clearly lit
        lvl = float(np.median(diff))
        loc = uniform_filter1d(diff, 9, mode="nearest") > 0.5 * lvl
        if loc.any():
            a = int(np.argmax(loc))
            b = len(loc) - 1 - int(np.argmax(loc[::-1]))
            sx, sy = sx[a:b + 1], sy[a:b + 1]
        found.append((rho, theta, sx[0], sy[0], sx[-1], sy[-1]))
        cv2.line(out, (int(round(sx[0])), int(round(sy[0]))), (int(round(sx[-1])), int(round(sy[-1]))), 255, 3)
        acc = cv2.dilate(out, np.ones((13, 13), np.uint8))             # nearby copies count as the same line
    if scale < 1:
        out = (cv2.resize(out, (w0, h0), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
    return out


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


def drop_short_strokes(mask, min_len=None, max_angle=4.0, min_chain=3):
    """Remove short, stand-alone streaks: stars smeared by the sky's motion.

    In an untracked long exposure every star becomes a short line, all pointing
    the same way. They are long and thin, so drop_lone_dots keeps them, and the
    model can mark them as trails. A real trail is either long, or (dashed) a
    chain of short pieces lined up end to end on one straight line. So a short
    piece is kept only if it belongs to such a chain of at least `min_chain`
    pieces; smeared stars sit side by side, and a chance line-up of three is rare.
    """
    h, w = mask.shape
    if min_len is None:
        min_len = max(40.0, 0.03 * float(np.hypot(h, w)))
    lab, pieces = _line_pieces(mask, min_len=4, min_elong=2.0)
    if not pieces:
        return mask
    cosmax = np.cos(np.radians(max_angle))
    parent = list(range(len(pieces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(pieces):
        ux, uy = a["u"]
        la = a["t1"] - a["t0"]
        for j in range(i + 1, len(pieces)):
            b = pieces[j]
            if abs(ux * b["u"][0] + uy * b["u"][1]) < cosmax:
                continue
            bx, by = b["c"][0] - a["c"][0], b["c"][1] - a["c"][1]
            side = abs(-uy * bx + ux * by)
            along = abs(ux * bx + uy * by)
            lb = b["t1"] - b["t0"]
            if side <= max(a["w"], b["w"], 3.0) and 0.5 * max(la, lb) < along < 4 * max(la, lb) + 40:
                parent[find(i)] = find(j)
    size = {}
    for i in range(len(pieces)):
        size[find(i)] = size.get(find(i), 0) + 1
    out = mask.copy()
    keep_ids = set()
    for i, a in enumerate(pieces):
        if a["t1"] - a["t0"] >= min_len or size[find(i)] >= min_chain:
            keep_ids.add(a["id"])                            # long, or part of a dashed chain
            continue
        out[lab == a["id"]] = 0
    # tiny specks (a few pixels: too small to have a direction) are bright stars the
    # model marked. Drop them too, unless they sit right on the line of a kept trail
    # (then they are just a broken-off bit of that trail).
    kept = [a for a in pieces if a["id"] in keep_ids]
    seen = {a["id"] for a in pieces}
    n, _, stats, cents = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    for i in range(1, n):
        if i in seen:
            continue
        ext = max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        if ext >= min_len:
            continue
        cx, cy = cents[i]
        on_trail = False
        for a in kept:
            ux, uy = a["u"]
            bx, by = cx - a["c"][0], cy - a["c"][1]
            t = ux * bx + uy * by
            if abs(-uy * bx + ux * by) <= a["w"] + 4 and a["t0"] - 60 <= t <= a["t1"] + 60:
                on_trail = True
                break
        if not on_trail:
            out[lab == i] = 0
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


def _fill_saturated(ch, sky, trail, mask, sat, saturated, sigma, rng):
    """New values for pixels the trail pushed to the maximum.

    Such a pixel's sky value is unknown, but we know it was at least
    (maximum - trail light): only the brighter part of the grain can saturate.
    So the value is drawn from the real grain beside the trail (not a smooth
    bell curve), keeping only grain values that bright. Under a bright trail
    (which saturates every pixel) that is all of the grain; under a faint trail
    on very grainy images it is only the bright grain, so the cleaned area keeps
    the same brightness and texture as the sky around it.
    """
    near = (grow(mask, 15) > 0) & ~(grow(mask, 3) > 0)
    vals = ch[near]
    if vals.size < 50:
        return sky[sat] + rng.normal(0, sigma, int(sat.sum())).astype(np.float32)
    pool = vals - float(np.median(vals))
    pool = np.sort(pool[pool <= np.quantile(pool, 0.995)])            # drop star cores
    low = saturated - trail[sat] - sky[sat]                            # the grain must have been at least this
    # a trail that itself reaches the maximum was measured too faint (its true light
    # is unknown), so the bound says nothing: draw from all of the grain instead,
    # or the refill comes out too bright (a speckled line on grainy, starry skies)
    low = np.where(trail[sat] + sky[sat] >= saturated - 0.02, -np.inf, low)
    start = np.minimum(np.searchsorted(pool, low), pool.size - 1)
    pick = start + (rng.random(start.size) * (pool.size - start)).astype(int)
    return (sky[sat] + pool[np.minimum(pick, pool.size - 1)]).astype(np.float32)


def _mad(v):
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else 0.0


def _restore_grain(cleaned, sky, lab, n, mask, rng):
    """Put grain back where a trail had wiped it out.

    On some images (phone photos, heavy JPEG) the trail is drawn as a smooth line
    with no grain on it: the camera or the compression replaced the sky there.
    Subtracting the trail then leaves a smooth grey line, which the eye picks out
    at once. Where a trail piece is much smoother than the sky beside it, grain
    taken from the sky beside it is added until the texture matches. Where the
    grain survived (telescope images), nothing changes.
    """
    for i in range(1, n):
        piece = lab == i
        if piece.sum() < 20:
            continue
        ys, xs = np.nonzero(piece)
        pad = 20
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, piece.shape[0])
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, piece.shape[1])
        pc = piece[y0:y1, x0:x1].astype(np.uint8) * 255
        allm = mask[y0:y1, x0:x1]
        near = (grow(pc, 12) > 0) & ~(grow(allm, 3) > 0)
        c = cleaned[y0:y1, x0:x1]
        # grain = light minus its smooth local level, so a galaxy or a slope
        # beside the trail is not mistaken for grain
        hp = c - cv2.GaussianBlur(c, (0, 0), 2.0)
        vin = hp[pc > 0]
        vnear = hp[near]
        if vnear.size < 50:
            continue
        s_in, s_near = _mad(vin), _mad(vnear)
        if s_near <= 0 or s_in > 0.6 * s_near:
            continue                                                   # grain survived: leave it
        pool = vnear - float(np.mean(vnear))
        pool = pool[np.abs(pool) <= np.quantile(np.abs(pool), 0.995)]  # no star cores
        k = np.sqrt(max(0.0, 1.0 - (s_in / s_near) ** 2))
        add = pool[rng.integers(0, pool.size, int(piece.sum()))] * k
        cleaned[piece] = cleaned[piece] + add.astype(np.float32)
    return cleaned


def _fix_dark_line(cleaned, ch, sky, mask, sigma, rng):
    """Undo over-subtraction along hair-thin trails.

    A trail only one or two pixels wide, drawn at an angle, is smeared a little
    when it is measured along its length, so a few pixels get more light taken
    away than the trail put there. They come out clearly darker than the sky (a
    thin dark line where the trail was). Only pixels that are well below the sky
    AND lost a lot of light are touched; they get the sky plus real grain.
    """
    if sigma <= 0:
        return cleaned
    over = (mask > 0) & (cleaned < sky - 4.0 * sigma) & (ch - cleaned > 5.0 * sigma)
    if not over.any():
        return cleaned
    near = (grow(mask, 12) > 0) & ~(grow(mask, 3) > 0)
    vals = (ch - cv2.GaussianBlur(ch, (0, 0), 2.0))[near]      # grain only, no slopes
    if vals.size < 50:
        cleaned[over] = sky[over]
        return cleaned
    pool = vals - float(np.median(vals))
    pool = pool[np.abs(pool) <= np.quantile(np.abs(pool), 0.99)]
    cleaned[over] = sky[over] + pool[rng.integers(0, pool.size, int(over.sum()))]
    return cleaned


def remove_residual(cleaned, img, fill, radius=5, chunk=128, bin_px=0.25):
    """Last clean-up for thin trails: take off light still left along the trail.

    The along-trail measurement turns each trail piece upright, which smooths a
    trail only one or two pixels wide a little, so a sliver of its peak can stay
    behind: a faint line on smooth, dark skies. Here nothing is turned. Each pixel
    keeps its place; we only note how far it sits across the trail (in quarter
    pixels) and how far along it (in stretches of `chunk` px), and take the median
    leftover light of each such group. Only the trail's own narrow strip is
    corrected, and only where the leftover is clearly above the noise.
    """
    if not fill.any():
        return cleaned
    sky = inpaint(cleaned, fill, radius)
    res = cleaned - sky
    exc = img.astype(np.float32) - sky
    g_out = to_gray(cleaned)
    out_px = fill == 0
    sigma = sky_noise(g_out[out_px]) if out_px.any() else 0.0
    if sigma <= 0:
        return cleaned
    color = cleaned.ndim == 3
    out = cleaned.copy()
    n, lab = cv2.connectedComponents((fill > 0).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(ys) < 200:
            continue
        pts = np.stack([xs, ys], 1).astype(np.float32)
        m = pts.mean(0)
        _, sv, vt = np.linalg.svd(pts - m, full_matrices=False)
        if sv[0] < 4 * sv[1]:
            continue                                        # not a long straight piece
        d, nn = vt[0], np.array([-vt[0][1], vt[0][0]], np.float32)
        s_ = (pts - m) @ nn
        t_ = (pts - m) @ d
        sb = np.round(s_ / bin_px).astype(int)
        tb = ((t_ - t_.min()) // chunk).astype(int)
        # the trail's own strip: offsets where the ORIGINAL had trail light
        eg = to_gray(exc[ys, xs]) if color else exc[ys, xs]
        prof = {}
        for b in np.unique(sb):
            prof[b] = float(np.median(eg[sb == b]))
        peak = max(prof.values())
        if peak < 3 * sigma:
            continue
        strip = {b for b, v in prof.items() if v > 0.1 * peak}
        lo, hi = min(strip) - int(1 / bin_px), max(strip) + int(1 / bin_px)
        use = (sb >= lo) & (sb <= hi)
        if not use.any():
            continue
        key = tb[use] * 100000 + (sb[use] - lo)
        order = np.argsort(key, kind="stable")
        k_sorted = key[order]
        uniq, start = np.unique(k_sorted, return_index=True)
        idx_use = np.nonzero(use)[0][order]
        rv = res[ys[idx_use], xs[idx_use]]
        groups = np.split(np.arange(len(idx_use)), start[1:])
        for gidx in groups:
            if len(gidx) < 8:
                continue
            vals = rv[gidx]
            med = np.median(vals, axis=0)
            medg = float(np.mean(med)) if color else float(med)
            if abs(medg) < 2.5 * sigma / np.sqrt(len(gidx)) or abs(medg) < 0.3 * sigma:
                continue                                    # nothing clearly left here
            py, px = ys[idx_use[gidx]], xs[idx_use[gidx]]
            out[py, px] = out[py, px] - med
    return np.clip(out, 0, 1)


def clip_trail_speckle(cleaned, img, fill, radius=5, strong=10.0, k=4.0, seed=0):
    """Re-grain the path of a very bright trail when it still looks like a line.

    Under a very bright trail (JPEG blocks, clipping, cosmic rays) subtracting the
    trail's typical brightness can leave scattered bright pixels: a faint dotted
    line. Only when the cleaned path is clearly rougher and more speckled than
    the sky beside it, the pixels where the ORIGINAL trail was over `strong` sigma
    get the smooth sky plus grain copied from a strip right beside the trail.
    Clean-looking paths are left alone. Stars there are rebuilt by star repair.
    """
    if not fill.any():
        return cleaned
    rng = np.random.default_rng(seed)
    g_c, g_o = to_gray(cleaned), to_gray(img.astype(np.float32))
    out_px = fill == 0
    sigma = sky_noise(g_c[out_px]) if out_px.any() else 0.0
    if sigma <= 0:
        return cleaned
    smooth = cv2.GaussianBlur(cleaned.astype(np.float32), (0, 0), 2.0)
    ref = inpaint(smooth, fill, radius)                   # smooth sky across the trail
    g_r = to_gray(ref)
    inside = fill > 0
    core = inside & (g_o - g_r > strong * sigma)          # where the trail was bright
    # only on plain sky or faint haze: over a bright galaxy the path keeps its
    # own detail (copied sky grain would wipe the galaxy's structure)
    plain = g_r < float(np.median(g_c[out_px])) + 10 * sigma
    core = core & plain
    if not core.any():
        return cleaned
    ring = (grow(fill, 12) > 0) & ~inside
    grain = cleaned.astype(np.float32) - smooth           # real sky grain near the trail
    ry, rx = np.nonzero(ring)
    if len(ry) < 50:
        return cleaned
    gg = to_gray(grain)[ry, rx]
    gc = (g_c - g_r)[core]
    # does the cleaned path look like the sky around it? (grain size, bright specks)
    ratio = _mad(gc) / max(_mad(gg), 1e-6)
    spk_in, spk_out = (gc > k * sigma).mean(), (gg > k * sigma).mean()
    if core.sum() < 500 or ratio < 4.0 or spk_in < 0.15:
        return cleaned                                    # path already looks like the sky
    bad = core
    out = cleaned.copy()
    # re-grain the whole bright path with sky texture copied from right beside the
    # trail (a parallel strip, so grain clumps and cosmic-ray streaks keep their
    # look; single random pixels would look smoother than the real sky)
    H, W = fill.shape
    gmag = to_gray(np.abs(grain))
    n_c, lab = cv2.connectedComponents(inside.astype(np.uint8), connectivity=8)
    for i in range(1, n_c):
        ys, xs = np.nonzero(lab == i)
        sel = core[ys, xs]
        if sel.sum() == 0 or len(ys) < 50:
            continue
        pts = np.stack([xs, ys], 1).astype(np.float32)
        m = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - m, full_matrices=False)
        d, nn = vt[0], np.array([-vt[0][1], vt[0][0]], np.float32)
        hw = float(np.abs((pts - m) @ nn).max())
        tb = (((pts - m) @ d - ((pts - m) @ d).min()) // 48).astype(int)
        side = rng.choice([-1.0, 1.0], tb.max() + 1)
        ys, xs, tb = ys[sel], xs[sel], tb[sel]
        for sgn_try in (1.0, -1.0):
            off = (hw + 6.0) * side[tb] * sgn_try
            sx = np.clip(np.round(xs + nn[0] * off).astype(int), 0, W - 1)
            sy = np.clip(np.round(ys + nn[1] * off).astype(int), 0, H - 1)
            okk = ~inside[sy, sx] & (gmag[sy, sx] < 12 * sigma)
            if sgn_try == 1.0:
                fy, fx, good = sy, sx, okk
            else:
                swap = ~good & okk
                fy, fx = np.where(swap, sy, fy), np.where(swap, sx, fx)
                good = good | okk
        out[ys[good], xs[good]] = ref[ys[good], xs[good]] + grain[fy[good], fx[good]]
        rest = ~good
        if rest.any() and len(ry) >= 50:
            pick = rng.integers(0, len(ry), int(rest.sum()))
            out[ys[rest], xs[rest]] = ref[ys[rest], xs[rest]] + grain[ry[pick], rx[pick]]
    return np.clip(out, 0, 1)


def remove_wide_glow(cleaned, fill, max_px=40, chunk=256, bin_px=2):
    """Take off a very faint, wide glow left on both sides of a bright trail.

    A bright trail is blurred a little by the optics, so a glow far too faint to
    see pixel by pixel (under 1 sigma) spreads 10-30 px to each side. Over the
    whole trail it shows as a faint band when the image is viewed small. Averaged
    over a long stretch of trail it can be measured: for each stretch of `chunk`
    px we take the clipped average light at each distance from the trail, compare
    it with the sky further out, and take off what is left. Only the part found
    on BOTH sides is taken off, and stretches with a slope (a galaxy edge) are skipped.
    """
    if not fill.any():
        return cleaned
    g = to_gray(cleaned)
    out_px = fill == 0
    sigma = sky_noise(g[out_px]) if out_px.any() else 0.0
    if sigma <= 0:
        return cleaned
    H, W = g.shape
    out = cleaned.astype(np.float32).copy()
    color = out.ndim == 3
    n, lab = cv2.connectedComponents((fill > 0).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        comp = (lab == i).astype(np.uint8) * 255
        ys, xs = np.nonzero(comp)
        if len(ys) < 500:
            continue
        pts = np.stack([xs, ys], 1).astype(np.float32)
        m = pts.mean(0)
        _, sv, vt = np.linalg.svd(pts - m, full_matrices=False)
        if sv[0] < 8 * sv[1]:
            continue
        d, nn = vt[0], np.array([-vt[0][1], vt[0][0]], np.float32)
        hw = float(np.abs((pts - m) @ nn).max())
        t_lo, t_hi = float(((pts - m) @ d).min()), float(((pts - m) @ d).max())
        zone = grow(comp, int(max_px + 20)) > 0
        zy, zx = np.nonzero(zone)
        rel = np.stack([zx, zy], 1).astype(np.float32) - m
        sd, td = rel @ nn, rel @ d
        ok = (td >= t_lo) & (td <= t_hi) & (fill[zy, zx] == 0) | (lab[zy, zx] == i)
        zy, zx, sd, td = zy[ok], zx[ok], sd[ok], td[ok]
        gv = g[zy, zx]
        tb = ((td - t_lo) // chunk).astype(int)
        sb = np.round(sd / bin_px).astype(int)
        reach = int((hw + max_px) / bin_px)
        far0 = reach + 1
        for c in np.unique(tb):
            inc = tb == c
            vals, sbc = gv[inc], sb[inc]
            med = float(np.median(vals))
            clip = np.clip(vals, med - 3 * sigma, med + 3 * sigma)
            sides = []
            for sg in (-1, 1):
                far = (sbc * sg >= far0) & (sbc * sg <= far0 + int(20 / bin_px))
                if far.sum() < 100:
                    sides = None
                    break
                sides.append(float(clip[far].mean()))
            if sides is None or abs(sides[0] - sides[1]) > 0.5 * sigma:
                continue                                  # sky slopes here: leave it
            base = 0.5 * (sides[0] + sides[1])
            prof = {}
            for b in range(0, reach + 1):
                both = []
                for sg in (-1, 1):
                    sel = sbc == sg * b
                    if sel.sum() < 30:
                        break
                    both.append((float(clip[sel].mean()) - base, sel.sum()))
                if len(both) < 2:
                    continue
                v = min(both[0][0], both[1][0])          # glow found on both sides
                se = sigma / np.sqrt(min(both[0][1], both[1][1]))
                if v > 3 * se:
                    prof[b] = v
            if not prof:
                continue
            idx = np.nonzero(inc)[0]
            for b, v in prof.items():
                sel = idx[np.abs(sbc) == b]
                yy, xx = zy[sel], zx[sel]
                if color:
                    out[yy, xx, :] -= v
                else:
                    out[yy, xx] -= v
    return np.clip(out, 0, 1)


def _cap_on_bright(est, piece, sky, sigma, bin_px=32, margin=1.4):
    """Stop the trail estimate growing where the trail crosses a bright object.

    Over a galaxy the sky estimate (filled in from the trail's edges) misses the
    galaxy's peak under the trail, so the galaxy's own light is counted as trail
    light and too much is taken away (a dark smear). A satellite's brightness
    changes only slowly, so the trail's brightness measured on plain sky nearby
    is used as an upper limit where the sky under it is bright.
    """
    ys, xs = np.nonzero(piece)
    if len(ys) < 200 or sigma <= 0:
        return est
    pts = np.stack([xs, ys], 1).astype(np.float32)
    m = pts.mean(0)
    _, sv, vt = np.linalg.svd(pts - m, full_matrices=False)
    if sv[0] < 4 * sv[1]:
        return est
    t = (pts - m) @ vt[0]
    tb = ((t - t.min()) // bin_px).astype(int)
    sv_ = sky[ys, xs]
    level = float(np.median(sv_))
    calm_px = sv_ < np.percentile(sv_, 20) + 3 * sigma
    ev = est[ys, xs]
    nb = tb.max() + 1
    peak = np.full(nb, np.nan)
    calm = np.zeros(nb, bool)
    for b in range(nb):
        sel = tb == b
        if sel.sum() < 10:
            continue
        peak[b] = np.percentile(ev[sel], 90)
        calm[b] = calm_px[sel].mean() > 0.8
    good = calm & ~np.isnan(peak)
    if good.sum() < 3 or good.all():
        return est
    idx = np.arange(nb)
    ref = np.interp(idx, idx[good], peak[good])
    out = est.copy()
    for b in np.nonzero(~calm & ~np.isnan(peak))[0]:
        lim = margin * ref[b] + 2 * sigma
        if peak[b] > lim and peak[b] > 0:
            sel = tb == b
            out[ys[sel], xs[sel]] = ev[sel] * (lim / peak[b])
    return out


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
            # work only on the area around this piece (much faster on big images;
            # the result is the same, as only the piece's own pixels are used)
            ys, xs = np.nonzero(piece)
            pad = LONG[0] + 8
            y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, piece.shape[0])
            x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, piece.shape[1])
            ex_c, pc_c = excess[y0:y1, x0:x1], piece[y0:y1, x0:x1]
            est = _along_median(ex_c, pc_c, *LONG)
            if _patchy(ex_c, pc_c, sigma):
                # dashed trail merged into one piece: follow its on/off pattern
                est = _along_median(ex_c, pc_c, *SHORT)
            elif _piece_length(pc_c) < SHORT_PIECE:
                # a single dash or short bit: follow its shape at the ends, but a sharp
                # peak above its steady brightness is a star under it, so keep that
                est = np.minimum(_along_median(ex_c, pc_c, *SHORT), est + 2 * sigma)
            est = _cap_on_bright(est, pc_c, sky[y0:y1, x0:x1], sigma)
            trail[y0:y1, x0:x1][pc_c] = np.maximum(est[pc_c], 0)
        cleaned = ch - trail
        sat = (ch >= saturated) & (mask > 0)
        if sat.any():
            cleaned[sat] = _fill_saturated(ch, sky, trail, mask, sat, saturated, sigma, rng)
        cleaned = _restore_grain(cleaned, sky, lab, n, mask, rng)
        cleaned = _fix_dark_line(cleaned, ch, sky, mask, sigma, rng)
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

# ---------------------------------------------------------------- star repair (Pro)

def repair_stars(cleaned, img, fill, mask=None, max_r=40):
    """Bring back bright stars that a trail crossed.

    Where a trail runs over a bright star, two things can go wrong: trail and
    star together can hit pure white (the star's light there was never
    recorded), and the area removed around a bright trail can swallow the star's
    halo, so the star comes out dimmed or with a notch. For each bright, round
    star touching the removed area:
      1. find its centre and size from the pixels the trail itself did not cover
      2. pixels off the trail's own path take their original value back (the
         trail added little or no light there)
      3. pixels on the trail's path are copied from the opposite side of the star
         (stars and their diffraction spikes are symmetric), else from a
         90-degree turn, else from the star's average brightness at that distance
         (its radial profile). A star whose core was saturated keeps it saturated.
    Returns (image, number of pixels repaired).
    """
    color = cleaned.ndim == 3
    g_in = to_gray(img)
    core = grow(mask if mask is not None else fill, 1) > 0     # the trail's own path
    outside = fill == 0
    if not outside.any() or not (fill > 0).any():
        return cleaned, 0
    sky = float(np.median(g_in[outside]))
    sigma = sky_noise(g_in[outside])
    H, W = g_in.shape
    seeds = ((g_in > sky + 10 * sigma) & ~core & (grow(fill, 3) > 0)).astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(seeds, 8)
    centres = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 4:
            continue
        pad = max_r + 6
        y0, y1, x0, x1 = max(y - pad, 0), min(y + h + pad, H), max(x - pad, 0), min(x + w + pad, W)
        valid = (~core[y0:y1, x0:x1]).astype(np.float32)
        gw = g_in[y0:y1, x0:x1]
        num = cv2.GaussianBlur(gw * valid, (0, 0), 1.5)
        den = cv2.GaussianBlur(valid, (0, 0), 1.5)
        smooth = num / np.maximum(den, 1e-3)
        comp = lab[y0:y1, x0:x1] == i
        near = cv2.distanceTransform((~comp).astype(np.uint8), cv2.DIST_L2, 3) <= 12
        flat = np.where(near & (den > 0.3), smooth, -1.0)
        cy, cx = np.unravel_index(int(np.argmax(flat)), flat.shape)
        if flat[cy, cx] < sky + 10 * sigma:
            continue
        centres.append((y0 + cy, x0 + cx))
    # a trail across a star splits it in two halves, each giving a centre on its own
    # side: merge nearby centres, then refine each by symmetry (a star looks the
    # same mirrored through its true centre)
    merged = []
    for c in centres:
        for k, d in enumerate(merged):
            if np.hypot(c[0] - d[0][0], c[1] - d[0][1]) <= 18:
                merged[k] = (((d[0][0] * d[1] + c[0]) / (d[1] + 1), (d[0][1] * d[1] + c[1]) / (d[1] + 1)), d[1] + 1)
                break
        else:
            merged.append((c, 1))
    centres = []
    for (my, mx), _ in merged:
        my, mx = int(round(my)), int(round(mx))
        best, best_c = None, (my, mx)
        oy, ox = np.mgrid[-12:13, -12:13]
        inside = np.hypot(oy, ox) <= 12
        oy, ox = oy[inside], ox[inside]
        for ty in range(my - 6, my + 7):
            for tx in range(mx - 6, mx + 7):
                py, px, qy, qx = ty + oy, tx + ox, ty - oy, tx - ox
                ok = (py >= 0) & (py < H) & (px >= 0) & (px < W) & (qy >= 0) & (qy < H) & (qx >= 0) & (qx < W)
                if ok.sum() < 40:
                    continue
                py, px, qy, qx = py[ok], px[ok], qy[ok], qx[ok]
                both = ~core[py, px] & ~core[qy, qx]
                lit = (g_in[py, px] > sky + 5 * sigma) | (g_in[qy, qx] > sky + 5 * sigma)
                use = both & lit
                if use.sum() < 12:
                    continue
                cost = float(np.mean(np.abs(g_in[py[use], px[use]] - g_in[qy[use], qx[use]])))
                if best is None or cost < best:
                    best, best_c = cost, (ty, tx)
        centres.append(best_c)

    out = cleaned.copy()
    done = 0
    yy_all, xx_all = None, None
    for cy, cx in centres:
        y0, y1, x0, x1 = max(cy - max_r - 2, 0), min(cy + max_r + 3, H), max(cx - max_r - 2, 0), min(cx + max_r + 3, W)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(yy - cy, xx - cx)
        rb = np.round(rr).astype(int)
        cw, gw, kw = img[y0:y1, x0:x1], g_in[y0:y1, x0:x1], ~core[y0:y1, x0:x1]
        prof_g = np.full(max_r + 2, np.nan)
        prof = np.full((max_r + 2,) + ((img.shape[2],) if color else ()), np.nan, np.float32)
        for r in range(max_r + 1):
            sel = kw & (rb == r)
            if sel.sum() >= 2:
                prof_g[r] = np.median(gw[sel])
                prof[r] = np.median(cw[sel], axis=0)
        # fill radii the trail covers all the way round (the star's middle, when the
        # trail is wider than the star) from a fitted star profile: a Gaussian bell
        # fitted to the radii that are seen and not saturated (PSF fitting)
        seen = ~np.isnan(prof_g) & (prof_g > sky + 3 * sigma) & (prof_g < 0.97)
        if np.isnan(prof_g).any() and seen.sum() >= 2:
            r_seen = np.where(seen)[0].astype(float)
            yv = np.log(prof_g[seen] - sky)
            A = np.stack([np.ones_like(r_seen), -r_seen ** 2], 1)
            (la, inv2s2), *_ = np.linalg.lstsq(A, yv, rcond=None)
            if inv2s2 > 0:
                miss = np.where(np.isnan(prof_g))[0]
                miss = miss[miss <= (r_seen.max() if len(r_seen) else 0)]   # inside the seen part only
                model = sky + np.exp(la - inv2s2 * miss.astype(float) ** 2)
                prof_g[miss] = np.minimum(model, 1.0)
                if color:
                    ok_r = ~np.isnan(prof[:, 0]) & seen
                    ratio = np.median(prof[ok_r] / np.maximum(prof_g[ok_r, None], 1e-4), axis=0) if ok_r.any() else 1.0
                    prof[miss] = np.minimum(prof_g[miss, None] * ratio, 1.0)
                else:
                    prof[miss] = prof_g[miss]
        low = np.where(np.nan_to_num(prof_g, nan=sky) < sky + 2 * sigma)[0]
        low = low[low >= 2]
        radius = int(low[0]) if len(low) else max_r
        # a star is round: half-way out, most pixels off the trail are still bright
        ring = kw & (np.abs(rr - max(2.0, radius / 2)) < 0.8)
        if ring.sum() < 6 or (gw[ring] > sky + 4 * sigma).mean() < 0.6:
            continue
        # ... and it ends: just outside it the sky is back (rules out bright edges,
        # glows and flat bright areas, which never fade to sky)
        outer = kw & (np.abs(rr - (radius + 3)) < 1.0)
        if radius >= max_r or outer.sum() < 6 or (gw[outer] > sky + 4 * sigma).mean() > 0.3:
            continue
        region = (rr <= radius + 1) & (fill[y0:y1, x0:x1] > 0)
        if not region.any():
            continue
        vals = np.zeros(cw.shape, np.float32) if color else np.zeros(gw.shape, np.float32)
        got = np.zeros(gw.shape, bool)
        off = region & kw                                     # off the trail's path: original value
        vals[off] = cw[off]
        got |= off
        on_y, on_x = np.nonzero(region & ~kw)                 # on the path: mirror, then profile
        dy, dx = on_y + y0 - cy, on_x + x0 - cx
        filled = np.zeros(len(on_y), bool)
        for ry, rx in ((-dy, -dx), (dx, -dy), (-dx, dy)):
            qy = np.round(cy + ry).astype(int) - y0
            qx = np.round(cx + rx).astype(int) - x0
            ok = (~filled) & (qy >= 0) & (qy < gw.shape[0]) & (qx >= 0) & (qx < gw.shape[1])
            ok[ok] = kw[qy[ok], qx[ok]]
            vals[on_y[ok], on_x[ok]] = cw[qy[ok], qx[ok]]
            filled |= ok
        rest = np.where(~filled)[0]
        if len(rest):
            pb = np.clip(rb[on_y[rest], on_x[rest]], 0, max_r)
            pv = prof[pb]
            good = ~np.isnan(pv[:, 0] if color else pv)
            vals[on_y[rest[good]], on_x[rest[good]]] = pv[good]
            filled[rest[good]] = True
        got[on_y[filled], on_x[filled]] = True
        sub = out[y0:y1, x0:x1]
        sub[got] = vals[got]
        done += int(got.sum())
    return np.clip(out, 0, 1), done


def clean_one(model, img, device, s, grow_px=2, radius=5, method="subtract", noise=False,
              true_mask=None):
    """Everything for one image: returns (probability, removal mask, cleaned image).

    With true_mask (white = trail) the model is skipped and that mask is used:
    this measures how well removal works when detection is perfect.
    """
    if img.ndim == 3 and img.shape[2] >= 3 and \
            float(np.abs(img[..., 0] - img[..., 1]).max()) < 1.5 / 255 and \
            float(np.abs(img[..., 0] - img[..., 2]).max()) < 1.5 / 255:
        # a black-and-white picture stored as colour: clean it as one grey channel,
        # or each colour gets its own random fill and the trail path shows
        # coloured specks
        prob, fill, out = clean_one(model, img[..., 0].copy(), device, s, grow_px, radius,
                                    method, noise, true_mask)
        return prob, fill, np.repeat(out[..., None], img.shape[2], axis=2)
    if true_mask is None:
        gray = to_gray(img)
        if s.get("match_look", True):
            gray, _ = match_training_look(gray)
        prob = detect(model, gray, device, s["tta"])
        mask = ((prob > s["threshold"]) * 255).astype(np.uint8)
        mask = drop_lone_dots(mask)
        mask = drop_short_strokes(mask)
        if s.get("lines", True):
            # long, straight, faint trails the model missed (added up along the whole line)
            mask = np.maximum(mask, find_faint_lines(to_gray(img), known=mask))
        mask = join_trail_gaps(mask, to_gray(img))
        mask = extend_trail_ends(mask, to_gray(img))
        mask = grow(mask, s["widen"])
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
        cleaned = subtract_trail(cleaned, grow(fill, SECOND_PASS_PX), radius=radius)
        cleaned = remove_residual(cleaned, img, grow(fill, SECOND_PASS_PX), radius=radius)
        cleaned = clip_trail_speckle(cleaned, img, grow(fill, SECOND_PASS_PX), radius=radius)
        cleaned = remove_wide_glow(cleaned, grow(fill, SECOND_PASS_PX))
        if s.get("star_repair", False):
            cleaned, _ = repair_stars(cleaned, img, fill, mask)
        return prob, fill, cleaned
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
    ap.add_argument("--no-lines", action="store_true",
                    help="switch off the extra line detector for long, faint, straight trails")
    ap.add_argument("--grow", type=int, default=2, help="extra pixels removed around the trail (default 2)")
    ap.add_argument("--radius", type=int, default=5, help="how far inpainting looks for sky (default 5)")
    ap.add_argument("--method", choices=["subtract", "telea", "ns"], default="subtract",
                    help="subtract (default): remove the trail's light and keep the sky under it; "
                         "telea / ns: cut the trail out and fill the hole")
    ap.add_argument("--noise", action="store_true", help="add sky grain to the filled area")
    ap.add_argument("--star-repair", action="store_true",
                    help="Pro restoration: rebuild bright stars where a trail wiped them out")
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
    if a.no_lines:
        s["lines"] = False
    if a.star_repair:
        s["star_repair"] = True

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
          f"widen {s['widen']} px, grow {a.grow} px, method {a.method}, "
          f"line detector {'on' if s.get('lines', True) else 'off'}"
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
