"""
StreakClean processing engine.

This file holds everything that touches pixels:
  1. load_image      - open an uploaded photo
  2. detect_trails   - find satellite trails and build a mask
  3. restore         - repair the masked pixels
  4. make_sample     - create synthetic test images (with a known answer)
  5. metrics         - Precision / Recall / F1 / IoU and PSNR / SSIM / MSE

DETECTION AND REMOVAL now use the trained U-Net and the trail subtraction from
the main StreakClean project (the streakclean package in its src folder): see
"Connection to the trained U-Net" below. If that project or a trained model
cannot be found, the app falls back to the classical BASELINE from the report
(line detection + OpenCV inpainting), so it always works.

Where the main project is looked for, in order (the first one that has a trained
model, best.pt, in its outputs folders is used):
  1. the folder in the environment variable STREAKCLEAN_PROJECT
  2. ~/Downloads/streakclean
  3. the folder above this one, then this folder itself
Which model: chosen in the app's sidebar (see list_models and MODEL_NAMES below).
Each one is loaded with load_unet and uses its own tuned threshold.
"""

from __future__ import annotations

import io
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# Colour used to highlight detected trails (amber, so it stands out from the blue theme)
HIGHLIGHT = (255, 184, 107)

# The seven synthetic trail types from the project plan
TRAIL_KINDS = ["solid", "faint", "thick", "fading", "flare", "dashed", "parallel"]
KIND_LABELS = {
    "solid": "Solid",
    "faint": "Faint",
    "thick": "Thick / blurred",
    "fading": "Fading",
    "flare": "Flare",
    "dashed": "Dashed",
    "parallel": "Parallel group",
}


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_image(data: bytes) -> np.ndarray:
    """Open image bytes and return an RGB array (height, width, 3) of 0-255 values."""
    img = Image.open(io.BytesIO(data))
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        # 16-bit / float astronomy images: stretch them into the 0-255 range
        arr = np.asarray(img).astype(np.float32)
        lo, hi = np.percentile(arr, (0.5, 99.9))
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
        gray = (arr * 255).astype(np.uint8)
        return np.stack([gray] * 3, axis=-1)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.asarray(img).copy()


# ---------------------------------------------------------------------------
# 2. Detection (classical baseline)
# ---------------------------------------------------------------------------
def _angle_diff(a: float, b: float) -> float:
    """Smallest difference between two line angles (lines have no direction)."""
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def _straighten(res, cx, cy, ux, uy, half, t0, t1, fill):
    """Cut a straight strip out of the image along a line, so the trail runs left to right."""
    nx, ny = -uy, ux
    ts = np.arange(t0, t1 + 1.0, 1.0, dtype=np.float32)
    ds = np.arange(-half, half + 1, 1.0, dtype=np.float32)
    map_x = cx + ts[None, :] * ux + ds[:, None] * nx
    map_y = cy + ts[None, :] * uy + ds[:, None] * ny
    strip = cv2.remap(
        res, map_x.astype(np.float32), map_y.astype(np.float32),
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float(fill),
    )
    return strip, ts, ds


def detect_trails(rgb: np.ndarray, sensitivity: int = 50):
    """
    Find satellite trails.

    Returns (mask, trails):
      mask   - array the same size as the image, 255 where a trail is, 0 elsewhere
      trails - one dictionary per trail found (position, angle, width)
    """
    h, w = rgb.shape[:2]
    scale = min(1.0, 1024.0 / max(h, w))           # work on a smaller copy for speed
    if scale < 1.0:
        small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = rgb
    gray8 = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    sh, sw = gray8.shape
    diag = math.hypot(sh, sw)

    # Remove the smooth sky background (glow, nebulae) so only sharp features remain
    k = max(31, int(diag * 0.07) | 1)
    background = cv2.medianBlur(gray8, k)
    res = cv2.GaussianBlur(gray8.astype(np.float32) - background.astype(np.float32), (0, 0), 1.2)

    # Measure the noise level, then keep pixels that are clearly brighter than noise.
    # Higher sensitivity = lower threshold = fainter trails are caught.
    med = float(np.median(res))
    noise = 1.4826 * float(np.median(np.abs(res - med))) + 1e-3
    s = float(np.clip(sensitivity, 0, 100)) / 100.0
    k_sigma = 7.0 - 5.0 * s
    strong = (res > med + k_sigma * noise).astype(np.uint8) * 255

    # Look for long straight lines among those bright pixels
    segments = cv2.HoughLinesP(
        strong, 1, np.pi / 360,
        threshold=int(0.08 * diag),
        minLineLength=int(0.15 * diag),
        maxLineGap=int(0.05 * diag),
    )
    mask_small = np.zeros((sh, sw), np.uint8)
    if segments is None:
        return np.zeros((h, w), np.uint8), []

    # Group line pieces that belong to the same trail
    segs = []
    for x1, y1, x2, y2 in np.asarray(segments, np.float32).reshape(-1, 4):
        length = math.hypot(x2 - x1, y2 - y1)
        segs.append((length, x1, y1, x2, y2, math.atan2(y2 - y1, x2 - x1) % math.pi))
    segs.sort(reverse=True)
    clusters = []
    tol = max(8.0, 0.012 * diag)
    for length, x1, y1, x2, y2, ang in segs[:400]:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        for c in clusters:
            if _angle_diff(ang, c["ang"]) < math.radians(4):
                dist = abs((mx - c["cx"]) * (-c["uy"]) + (my - c["cy"]) * c["ux"])
                if dist < tol:
                    break
        else:
            clusters.append({"ang": ang, "cx": mx, "cy": my, "ux": math.cos(ang), "uy": math.sin(ang)})

    # Measure each candidate trail precisely: exact centre, width, and where it starts/ends
    half = max(16, int(0.03 * diag))
    found = []
    for c in clusters[:12]:
        strip, ts, ds = _straighten(res, c["cx"], c["cy"], c["ux"], c["uy"], half, -diag, diag, med)
        # only use the part of the strip that is inside the image
        xs = c["cx"] + ts * c["ux"]
        ys = c["cy"] + ts * c["uy"]
        inside = (xs >= 0) & (xs < sw) & (ys >= 0) & (ys < sh)
        if inside.sum() < 0.15 * diag:
            continue
        across = np.percentile(strip[:, inside], 60, axis=1) - med   # brightness profile across the trail
        base = float(np.median(np.concatenate([across[:3], across[-3:]])))
        across = across - base
        peak_i = int(np.argmax(across))
        peak = float(across[peak_i])
        if peak < 0.6 * noise:
            continue
        edge = max(0.07 * peak, 0.5 * noise)             # where the trail fades into the sky
        lo = hi = peak_i
        while lo > 0 and across[lo - 1] > edge:
            lo -= 1
        while hi < len(across) - 1 and across[hi + 1] > edge:
            hi += 1
        half_w = (hi - lo) / 2.0 + 0.5
        centre = (hi + lo) / 2.0

        # Brightness along the trail: tells us where it actually is (handles dashed / fading trails)
        r0, r1 = max(0, int(lo)), min(len(ds), int(hi) + 1)
        along = strip[r0:r1].mean(axis=0) - med - base
        along = np.convolve(along, np.ones(9) / 9.0, mode="same")
        ref = float(np.percentile(along[inside], 90))
        if ref <= 0:
            continue
        active = (along > 0.2 * ref) & inside
        active = cv2.dilate(active.astype(np.uint8)[None, :], np.ones((1, 7), np.uint8))[0].astype(bool)
        # drop very short bits (a star sitting on the line is not a trail)
        min_run = int(0.03 * diag)
        runs, start_i = [], None
        for i, a in enumerate(np.append(active, False)):
            if a and start_i is None:
                start_i = i
            elif not a and start_i is not None:
                if i - start_i >= min_run:
                    runs.append((start_i, i))
                start_i = None
        covered = sum(b - a for a, b in runs)
        if covered < 0.12 * diag:
            continue

        off = float(ds[0]) + centre                       # shift from the rough line to the true centre
        found.append({
            "cx": c["cx"] - c["uy"] * off, "cy": c["cy"] + c["ux"] * off,
            "ux": c["ux"], "uy": c["uy"], "ang": c["ang"],
            "half_w": half_w, "peak": peak, "runs": [(float(ts[a]), float(ts[b - 1])) for a, b in runs],
            "length": covered,
        })

    # Remove duplicates (a thick trail can be found twice)
    found.sort(key=lambda t: -t["peak"])
    trails = []
    for t in found:
        dup = False
        for o in trails:
            if _angle_diff(t["ang"], o["ang"]) < math.radians(4):
                dist = abs((t["cx"] - o["cx"]) * (-o["uy"]) + (t["cy"] - o["cy"]) * o["ux"])
                if dist < t["half_w"] + o["half_w"] + 3:
                    dup = True
                    break
        if not dup:
            trails.append(t)

    # Flares: extra-bright glow that touches a trail is added to the mask as well
    for t in trails:
        band = np.zeros_like(mask_small)
        for a, b in t["runs"]:
            p1 = (int(round(t["cx"] + a * t["ux"])), int(round(t["cy"] + a * t["uy"])))
            p2 = (int(round(t["cx"] + b * t["ux"])), int(round(t["cy"] + b * t["uy"])))
            cv2.line(band, p1, p2, 255, max(3, int(round(2 * t["half_w"] + 1))))
        near = cv2.dilate(band, np.ones((3, 3), np.uint8), iterations=max(1, int(1.5 * t["half_w"])))
        glow = cv2.bitwise_and(strong, near)
        # keep only the glow that touches the trail (a separate star next to it is left alone)
        _, labels = cv2.connectedComponents(glow)
        touching = np.unique(labels[band > 0])
        touching = touching[touching > 0]
        # only the part that bulges out past the trail's own band counts as a flare
        wide = cv2.dilate(band, np.ones((3, 3), np.uint8), iterations=max(1, int(0.5 * t["half_w"]) + 1))
        mask_small[np.isin(labels, touching) & (wide == 0)] = 255

    # Switch to full-size pixel positions
    for t in trails:
        for key in ("cx", "cy", "half_w", "length"):
            t[key] = t[key] / scale
        t["runs"] = [(a / scale, b / scale) for a, b in t["runs"]]
    if scale < 1.0:
        mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = (mask > 40).astype(np.uint8) * 255
        # The width was measured on the small copy, so measure it again on the full-size image
        gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        for t in trails:
            half_f = int(t["half_w"] + 8)
            t_min, t_max = min(a for a, _ in t["runs"]), max(b for _, b in t["runs"])
            strip, _, ds = _straighten(gray_full, t["cx"], t["cy"], t["ux"], t["uy"], half_f, t_min, t_max, 0.0)
            across = np.percentile(strip, 60, axis=1)
            ends = np.concatenate([across[:4], across[-4:]])
            across = across - float(np.median(ends))
            peak_i = int(np.argmax(across))
            peak = float(across[peak_i])
            if peak <= 0:
                continue
            edge = max(0.07 * peak, 2.0 * float(np.std(ends)))
            lo = hi = peak_i
            while lo > 0 and across[lo - 1] > edge:
                lo -= 1
            while hi < len(across) - 1 and across[hi + 1] > edge:
                hi += 1
            off = float(ds[0]) + (hi + lo) / 2.0
            t["cx"], t["cy"] = t["cx"] - t["uy"] * off, t["cy"] + t["ux"] * off
            t["half_w"] = (hi - lo) / 2.0 + 1.0
    else:
        mask = mask_small

    # Paint the mask: a band along each trail
    for t in trails:
        thickness = max(3, int(round(2 * t["half_w"] + 1)))
        for a, b in t["runs"]:
            p1 = (int(round(t["cx"] + a * t["ux"])), int(round(t["cy"] + a * t["uy"])))
            p2 = (int(round(t["cx"] + b * t["ux"])), int(round(t["cy"] + b * t["uy"])))
            cv2.line(mask, p1, p2, 255, thickness)
    return mask, trails


# ---------------------------------------------------------------------------
# 3. Restoration (OpenCV inpainting baseline)
# ---------------------------------------------------------------------------
def restore(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill the masked pixels using the surrounding sky."""
    if not mask.any():
        return rgb.copy()
    return cv2.inpaint(rgb, mask, 4, cv2.INPAINT_TELEA)


def make_overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The original image with the detected trail highlighted in amber."""
    out = rgb.astype(np.float32)
    colour = np.array(HIGHLIGHT, np.float32)
    sigma = max(1.5, max(rgb.shape[:2]) / 500.0)
    glow = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigma)[..., None]
    out = out + glow * colour * 0.25
    inside = (mask > 0)[..., None]
    out = np.where(inside, out * 0.35 + colour * 0.65, out)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Connection to the trained U-Net (the streakclean package in the main project)
# ---------------------------------------------------------------------------
def _project_root():
    """The main StreakClean project folder (the one holding src/streakclean)."""
    here = Path(__file__).resolve().parent
    candidates = []
    if os.environ.get("STREAKCLEAN_PROJECT"):
        candidates.append(Path(os.environ["STREAKCLEAN_PROJECT"]).expanduser())
    candidates += [Path.home() / "Downloads" / "streakclean", here.parent, here]
    with_code = [c for c in candidates if (c / "src" / "streakclean" / "pipeline.py").exists()]
    for c in with_code:                       # prefer a project that has a trained model
        if any(c.glob("outputs*/**/best.pt")):
            return c
    return with_code[0] if with_code else None


# The names the app shows for each training run (the folder that holds checkpoints/best.pt).
# Only these runs are offered, in this order: the first one found is the default.
# Each loads its own tuned settings from <run>/logs/postprocess.json (see load_unet).
MODEL_NAMES = {
    "outputs_finetune_v4_asta": "Specula IV-R (default)",
    "outputs_finetune_v5": "Specula V-R",
}


def _run_folder(ck: Path) -> Path:
    """The training run a checkpoint belongs to: outputs_v3/checkpoints/best.pt -> outputs_v3."""
    return ck.parent.parent if ck.parent.name == "checkpoints" else ck.parent


def list_models() -> list[dict]:
    """Every trained model (best.pt) in the main project, for the Model menu.
    One dict per model: {"name", "path"}, only the runs in MODEL_NAMES, in that order.
    Empty if there are none."""
    root = _project_root()
    if root is None:
        return []
    order = list(MODEL_NAMES)
    models = []
    for ck in root.glob("outputs*/**/best.pt"):
        folder = _run_folder(ck).name
        if folder not in MODEL_NAMES:
            continue
        models.append({"name": MODEL_NAMES.get(folder, folder), "path": str(ck.resolve()), "folder": folder})
    models.sort(key=lambda m: (order.index(m["folder"]) if m["folder"] in order else len(order), m["folder"]))
    seen = {}
    for m in models:                         # two runs with the same name: tell them apart
        seen[m["name"]] = seen.get(m["name"], 0) + 1
    for m in models:
        if seen[m["name"]] > 1:
            m["name"] += f'  ({Path(m["path"]).relative_to(root).parent.parent})'
    return models


def model_name(checkpoint) -> str:
    folder = _run_folder(Path(checkpoint)).name
    return MODEL_NAMES.get(folder, folder)


def load_unet(checkpoint):
    """Load one trained model with its own tuned settings.
    Returns a dict with the model, or with "error" if it cannot be used (the app then
    falls back to the baseline). The app keeps the result in memory (st.cache_resource),
    so each model is loaded only once."""
    try:
        if not checkpoint:
            raise FileNotFoundError("no trained model (best.pt) in the project's outputs folders")
        ck = Path(checkpoint)
        if not ck.exists():
            raise FileNotFoundError(f"{ck} does not exist")
        root = _project_root()
        if root is None:
            raise FileNotFoundError("the main StreakClean project (with src/streakclean) was not found")
        if str(root / "src") not in sys.path:
            sys.path.insert(0, str(root / "src"))
        from streakclean import pipeline as scp
        from streakclean.predict import load_model
        from streakclean.train import pick_device
        device = pick_device("auto")
        model, _ = load_model(ck, device)
        settings, settings_file = scp.load_settings(ck)
        return {"scp": scp, "model": model, "device": device, "settings": settings,
                "settings_file": settings_file, "checkpoint": ck, "root": root, "name": model_name(ck)}
    except Exception as e:                           # any problem: fall back to the baseline
        return {"error": f"{type(e).__name__}: {e}"}


def _usable(u):
    return u if u and "model" in u else None


def unet_status(u) -> dict:
    """What the app is running with this loaded model, for the About and Metrics pages."""
    if not _usable(u):
        return {"active": False, "method": "Baseline (line detection + inpainting)",
                "error": (u or {}).get("error")}
    ck = u["checkpoint"]
    try:
        shown = "~/" + str(ck.relative_to(Path.home()))
    except ValueError:
        shown = str(ck)
    return {"active": True, "method": "U-Net + trail subtraction", "name": u["name"], "model": shown,
            "device": str(u["device"]), "threshold": u["settings"]["threshold"], "tta": u["settings"]["tta"],
            "tuned": u["settings_file"] is not None}


def sensitivity_to_threshold(sensitivity: int, tuned: float = 0.5) -> float:
    """The sidebar slider (0-100) as the U-Net's threshold. 50 = the tuned threshold;
    higher sensitivity = lower threshold = fainter trails are marked."""
    s = float(np.clip(sensitivity, 0, 100))
    return float(np.clip(tuned - (s - 50) / 50 * 0.3, 0.05, 0.95))


def training_log_path(checkpoint):
    """A model's own training log (logs/history.csv in its run folder), or None."""
    if not checkpoint:
        return None
    log = _run_folder(Path(checkpoint)) / "logs" / "history.csv"
    return log if log.exists() else None


def _clean_with_unet(u, rgb: np.ndarray, sensitivity: int):
    """Run the project's own pipeline: U-Net detection (with its tuned settings), star
    protection, trail subtraction in two passes, then star repair (rebuilding bright stars
    a trail crossed). Returns (mask, cleaned) as 0-255. The same for every model."""
    img = rgb[..., ::-1].astype(np.float32) / 255.0          # RGB -> BGR order, 0..1, as the project uses
    settings = dict(u["settings"])
    settings["threshold"] = sensitivity_to_threshold(sensitivity, u["settings"]["threshold"])
    settings["star_repair"] = True                            # star repair: on for every model
    _, fill, cleaned = u["scp"].clean_one(u["model"], img, u["device"], settings)
    mask = (fill > 0).astype(np.uint8) * 255
    if (fill > 0).mean() > 0.5:                              # the project left the image untouched
        mask[:] = 0
    cleaned = np.clip(np.round(cleaned[..., ::-1] * 255.0), 0, 255).astype(np.uint8)
    return mask, cleaned


# ---------------------------------------------------------------------------
# The one function the app calls
# ---------------------------------------------------------------------------
def predict_mask_with_unet(rgb: np.ndarray, sensitivity: int, unet):
    """The U-Net's trail mask (255 = trail, 0 = sky), or None if no model is available."""
    u = _usable(unet)
    if u is None:
        return None
    return _clean_with_unet(u, rgb, sensitivity)[0]


def process(rgb: np.ndarray, sensitivity: int = 50, unet=None) -> dict:
    """Run the whole pipeline on one image and return everything the app shows.
    unet is a model from load_unet(); without a usable one, the baseline runs.
    Star repair is always on with a U-Net (any model); the baseline has none."""
    started = time.perf_counter()
    u = _usable(unet)
    if u is not None:
        method = f'{u["name"]}: U-Net + trail subtraction'
        mask, cleaned = _clean_with_unet(u, rgb, sensitivity)
        trail_count = max(0, cv2.connectedComponents((mask > 0).astype(np.uint8))[0] - 1)
    else:
        method = "Baseline (line detection + inpainting)"
        mask, trails = detect_trails(rgb, sensitivity)
        trail_count = len(trails)
        cleaned = restore(rgb, mask)
    seconds = time.perf_counter() - started
    return {
        "original": rgb,
        "mask": mask,
        "overlay": make_overlay(rgb, mask),
        "cleaned": cleaned,
        "trail_count": trail_count,
        "affected_pct": 100.0 * float((mask > 0).mean()),
        "seconds": seconds,
        "sensitivity": int(sensitivity),
        "method": method,
        "model_name": u["name"] if u is not None else "Baseline",
        "star_repair": u is not None,                           # on with every U-Net, off for the baseline
    }


# ---------------------------------------------------------------------------
# 4. Synthetic samples (clean sky + a trail we add ourselves, so the true answer is known)
# ---------------------------------------------------------------------------
def _starfield(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    # dark sky with a gentle gradient
    grad = 9 + 7 * (yy / h) + 4 * (xx / w)
    img += grad[..., None] * np.array([0.75, 0.85, 1.25], np.float32)
    # a couple of faint nebula patches
    for _ in range(2):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        sx, sy = rng.uniform(0.15, 0.35) * w, rng.uniform(0.15, 0.35) * h
        blob = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        tint = np.array(rng.choice([[16, 7, 20], [6, 12, 22], [18, 8, 10]]), np.float32)
        img += blob[..., None] * tint
    # stars
    tints = np.array([[1.0, 1.0, 1.0], [0.8, 0.9, 1.0], [1.0, 0.93, 0.8], [1.0, 0.82, 0.7]], np.float32)
    for _ in range(int(h * w / 850)):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        flux = min(255.0, float(np.exp(rng.normal(3.1, 1.0))))
        sig = rng.uniform(0.65, 1.1) + flux / 260.0
        r = int(4 * sig) + 2
        x0, x1 = max(0, int(cx) - r), min(w, int(cx) + r + 1)
        y0, y1 = max(0, int(cy) - r), min(h, int(cy) + r + 1)
        spot = np.exp(-0.5 * (((xx[y0:y1, x0:x1] - cx) ** 2 + (yy[y0:y1, x0:x1] - cy) ** 2) / sig ** 2))
        img[y0:y1, x0:x1] += spot[..., None] * flux * tints[rng.integers(len(tints))]
    return img


def _add_trail(img, truth, rng, kind, noise_sigma):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, math.pi)
    ux, uy = math.cos(ang), math.sin(ang)
    cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
    t = (xx - cx) * ux + (yy - cy) * uy                  # distance along the trail
    d = (xx - cx) * (-uy) + (yy - cy) * ux               # distance across the trail
    reach = 0.5 * math.hypot(h, w)

    sig, peak, along = 1.3, rng.uniform(110, 190), np.ones_like(t)
    offsets = [0.0]
    if kind == "faint":
        peak = rng.uniform(3.0, 4.0) * noise_sigma
    elif kind == "thick":
        sig, peak = rng.uniform(3.5, 5.0), rng.uniform(70, 120)
    elif kind == "fading":
        along = np.clip(0.55 - 0.6 * t / reach, 0.0, 1.0)
    elif kind == "flare":
        t0 = rng.uniform(-0.25, 0.25) * reach
        peak = rng.uniform(60, 90)
        along = 1.0 + 2.2 * np.exp(-0.5 * ((t - t0) / (0.07 * reach)) ** 2)
    elif kind == "dashed":
        period = rng.uniform(0.16, 0.22) * reach
        along = np.clip(4.0 * (np.sin(2 * math.pi * t / period) + 0.25), 0.0, 1.0)
    elif kind == "parallel":
        gap = rng.uniform(22, 32)
        offsets = [-gap, 0.0, gap]
        peak = rng.uniform(80, 140)

    colour = np.array([1.0, 0.97, 0.9], np.float32)
    for off in offsets:
        added = np.exp(-0.5 * ((d - off) / sig) ** 2) * along * peak
        img += added[..., None] * colour
        # true mask = every pixel where the trail adds more light than half the noise level
        truth |= added > 0.5 * noise_sigma


def make_sample(kind: str = "solid", seed: int = 0, size=(512, 768), extra_kind: str | None = None) -> dict:
    """
    Build one synthetic test image.
    Returns the image with a trail, the same sky without it, and the true mask.
    """
    h, w = size
    rng = np.random.default_rng(seed * 101 + TRAIL_KINDS.index(kind) * 7 + 3)
    noise_sigma = 3.0
    sky = _starfield(h, w, rng)
    streaked = sky.copy()
    truth = np.zeros((h, w), bool)
    _add_trail(streaked, truth, rng, kind, noise_sigma)
    if extra_kind:
        _add_trail(streaked, truth, rng, extra_kind, noise_sigma)
    noise = rng.normal(0, noise_sigma, (h, w, 1)).astype(np.float32) + rng.normal(0, 1.0, (h, w, 3)).astype(np.float32)
    to8 = lambda a: np.clip(a + noise, 0, 255).astype(np.uint8)
    return {"image": to8(streaked), "clean": to8(sky), "true_mask": truth.astype(np.uint8) * 255, "kind": kind}


# ---------------------------------------------------------------------------
# 5. Metrics
# ---------------------------------------------------------------------------
def mask_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    """Detection quality: compares the predicted mask to the true mask, pixel by pixel."""
    p, t = pred > 0, true > 0
    tp = float(np.sum(p & t))
    fp = float(np.sum(p & ~t))
    fn = float(np.sum(~p & t))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    m = mse(a, b)
    return 99.0 if m == 0 else float(10 * math.log10(255.0 ** 2 / m))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural similarity (standard formula, on the grey version of the images)."""
    x = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    score = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(score.mean())


def restoration_metrics(cleaned: np.ndarray, truth: np.ndarray) -> dict:
    return {"psnr": psnr(cleaned, truth), "ssim": ssim(cleaned, truth), "mse": mse(cleaned, truth)}


def run_benchmark(sensitivity: int = 50, per_kind: int = 4, size=(384, 512), unet=None) -> list[dict]:
    """Test the detector (unet, or the baseline) on synthetic images of every trail type. One row per image."""
    rows = []
    for kind in TRAIL_KINDS:
        for seed in range(per_kind):
            sample = make_sample(kind, seed=100 + seed, size=size)
            out = process(sample["image"], sensitivity, unet)
            row = {"kind": kind, "label": KIND_LABELS[kind], "seed": seed}
            row.update(mask_metrics(out["mask"], sample["true_mask"]))
            row.update(restoration_metrics(out["cleaned"], sample["clean"]))
            row["psnr_before"] = psnr(sample["image"], sample["clean"])
            rows.append(row)
    return rows
