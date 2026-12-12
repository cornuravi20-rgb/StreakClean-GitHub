"""Synthetic satellite trail generator for StreakClean.

Two kinds of choice, which you can combine:

  TYPE       the shape of the trail along its length.
             solid, faint, thick, fading, flare, dashed, parallel
  PARAMETERS angle, length, width, brightness, blur, color,
             transparency, position, number of trails

Every parameter takes a preset name, a fixed value, or a (min, max) range.
A parameter you leave out uses its default. A parameter you set overrides
the type's own default, for example width="thick" applies to every type.

    from synth import add_trails, TrailParams

    p = TrailParams(angle=(0, 30), length="long", width="thin",
                    brightness="faint", blur="slight", color="blue",
                    transparency="semi", position="center", n_trails=2)
    img, mask, used = add_trails(clean, rng, types=["solid"], params=p)

Images: 2D float32 (grayscale) or H x W x 3 float32 in RGB order, in [0, 1].
Color applies to RGB images only. A grayscale image ignores it.

Version 2 (matched to real ASTA trails, see compare_trails.py):
  - brightness is CONTRAST: how many times the image's own sky noise the trail's
    peak rises above the sky. 3 is faint, 10 is bright. Each image's noise is
    measured, so "faint" means faint on any background.
  - trails are wider (visible width mostly 4 to 12 px, real median 8.7 px)
  - masks stop at 55% of the trail's peak, about 0.9x its visible width, like the
    real hand-drawn masks (they were 20%, about 1.4x)
  - distractors: star spikes, halos, bent lines, edge glows and hot pixels are
    drawn with NO mask, so the model learns to ignore them
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # the generator works without PyTorch
    torch = None
    Dataset = object


PATCH = 256

TRAIL_TYPES = ("solid", "faint", "thick", "fading", "flare", "dashed", "parallel", "beaded", "thin")

FWHM_TO_SIGMA = 1.0 / 2.355


# ---------------------------------------------------------------- presets

ANGLE = {                       # degrees. 0 and 180 are the same line.
    "any": (0.0, 180.0),
    "horizontal": (-5.0, 5.0),
    "vertical": (85.0, 95.0),
    "diagonal": (30.0, 60.0),
}
LENGTH = {                      # in patch sizes. 1.0 = the patch width.
    "short": (0.15, 0.35),
    "medium": (0.35, 0.8),
    "long": (0.8, 1.4),
    "very_long": (1.4, 2.2),    # crosses the whole frame
}
WIDTH = {                       # full width at half maximum, in pixels
    "thin": (2.0, 4.0),
    "medium": (4.0, 8.0),
    "thick": (8.0, 14.0),
    "very_thick": (14.0, 22.0),
}
BRIGHTNESS = {                  # contrast: peak above the sky, in units of the sky's noise
    "faint": (2.0, 4.0),
    "medium": (4.0, 8.0),
    "bright": (8.0, 15.0),
    "very_bright": (15.0, 30.0),
}
BLUR = {                        # extra blur in pixels
    "none": 0.0,
    "slight": (0.5, 1.5),
    "medium": (1.5, 3.0),
    "heavy": (3.0, 5.0),
}
TRANSPARENCY = {                # 1.0 = opaque
    "opaque": (0.9, 1.0),
    "semi": (0.5, 0.9),
    "ghost": (0.2, 0.5),
}
COLORS = {                      # RGB gain of the trail
    "white": (1.0, 1.0, 1.0),
    "blue": (0.85, 0.92, 1.0),  # slightly blue
}
POSITION = {                    # ((x_min, x_max), (y_min, y_max)) in 0..1
    "anywhere": ((0.0, 1.0), (0.0, 1.0)),
    "center": ((0.33, 0.67), (0.33, 0.67)),
}

# Defaults when you leave a parameter out.
DEFAULT_ANGLE = (0.0, 180.0)
DEFAULT_LENGTH = (0.15, 2.2)            # short to very long
DEFAULT_BLUR = BLUR["slight"]
DEFAULT_TRANSPARENCY = (0.85, 1.0)      # slight variation; contrast sets the brightness
DEFAULT_COLOR = ["white", "blue"]       # white or slightly blue, equal chance
DEFAULT_N_TRAILS = {1: 0.7, 2: 0.2, 3: 0.1}   # usually one, sometimes 2 to 3

# Width and brightness defaults depend on the trail type.
# Width: visible width in pixels before blur. Brightness: contrast (see BRIGHTNESS).
# Chosen so that, like the real trails, about a third are faint (contrast under 5).
TYPE_DEFAULTS = {
    "solid":    {"width": (4.0, 12.0),  "brightness": (4.5, 18.0)},
    "faint":    {"width": (3.0, 10.0),  "brightness": (1.5, 5.0)},   # down to barely visible
    "thick":    {"width": (10.0, 18.0), "brightness": (4.0, 13.0)},
    "fading":   {"width": (4.0, 12.0),  "brightness": (5.0, 18.0)},
    "flare":    {"width": (4.0, 12.0),  "brightness": (5.0, 20.0)},
    "dashed":   {"width": (3.0, 10.0),  "brightness": (5.0, 18.0)},
    "parallel": {"width": (3.0, 8.0),   "brightness": (5.0, 15.0)},
    "beaded":   {"width": (2.0, 4.5),   "brightness": (3.5, 10.0)},  # brightness of a typical dot
    "thin":     {"width": (1.2, 2.5),   "brightness": (2.0, 6.0)},   # hair-thin, faint to medium
}

# How often each type is drawn when no types or weights are given. Faint and beaded
# trails are drawn more often: real tests showed these are the ones the model misses.
DEFAULT_TYPE_WEIGHTS = {"solid": 1.0, "faint": 1.5, "thick": 1.0, "fading": 1.0,
                        "flare": 1.0, "dashed": 1.0, "parallel": 1.0, "beaded": 1.5, "thin": 1.0}

MASK_THRESHOLD = 0.55   # share of a trail's peak where its mask stops (0.9x visible width)
DEFAULT_P_DISTRACTOR = 0.3   # chance that an image gets distractors with no mask


@dataclass
class TrailParams:
    """Choices for one call. None means use the default.

    angle:        degrees. Preset, number, or (min, max).
    length:       in patch sizes. Preset, number, or (min, max).
    width:        pixels (FWHM). Preset, number, or (min, max).
    brightness:   contrast: peak above the sky in units of its noise (3 faint,
                  10 bright). Preset, number, or (min, max).
    blur:         pixels. Preset, number, or (min, max).
    color:        "white", "blue", an (r, g, b) tuple, or a list of names.
    transparency: 0 to 1. Preset, number, or (min, max).
    position:     "anywhere", "center", or ((x_min, x_max), (y_min, y_max))
                  in 0..1. This is where the trail centre falls.
    n_trails:     a number, (min, max), or {count: probability}.
    """
    angle: object = None
    length: object = None
    width: object = None
    brightness: object = None
    blur: object = None
    color: object = None
    transparency: object = None
    position: object = None
    n_trails: object = None


# ---------------------------------------------------------------- sampling

def _pick(spec, rng, presets, default, name):
    """Turn a preset, number, or (min, max) into one random number."""
    if spec is None:
        spec = default
    if isinstance(spec, str):
        if spec not in presets:
            raise ValueError(f"Unknown {name} '{spec}'. Choose from {list(presets)}.")
        spec = presets[spec]
    if isinstance(spec, (int, float)):
        return float(spec)
    lo, hi = spec
    if name == "brightness" and 0 < lo < hi:   # log scale: as many faint as bright
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return float(rng.uniform(lo, hi))


BRIGHT_SCALE = 1.0  # makes every painted trail brighter (set by transplant --painted-boost)
MIN_NOISE = 0.0   # brightness floor for trails on very smooth skies (set by transplant --min-sigma)


def sky_level(img):
    """Median and robust noise (MAD) of an image, the sky's brightness and grain."""
    g = img.mean(axis=2) if img.ndim == 3 else img
    med = float(np.median(g))
    return med, float(1.4826 * np.median(np.abs(g - med)) + 1e-3)


def _pick_position(spec, rng, size):
    if spec is None:
        spec = "anywhere"
    if isinstance(spec, str):
        if spec not in POSITION:
            raise ValueError(f"Unknown position '{spec}'. Choose from {list(POSITION)} "
                             "or give ((x_min, x_max), (y_min, y_max)).")
        spec = POSITION[spec]
    (x0, x1), (y0, y1) = spec
    return float(rng.uniform(x0, x1) * size), float(rng.uniform(y0, y1) * size)


def _pick_color(spec, rng):
    """Return an RGB gain as a float32 array of 3 values."""
    if spec is None:
        spec = DEFAULT_COLOR
    if isinstance(spec, str):
        spec = [spec]
    if all(isinstance(s, str) for s in spec):
        name = str(rng.choice(list(spec)))
        if name not in COLORS:
            raise ValueError(f"Unknown color '{name}'. Choose from {list(COLORS)} "
                             "or give an (r, g, b) tuple.")
        return np.array(COLORS[name], dtype=np.float32)
    return np.array(spec, dtype=np.float32)


def _pick_count(spec, rng):
    if spec is None:
        spec = DEFAULT_N_TRAILS
    if isinstance(spec, dict):
        counts = list(spec)
        p = np.array([spec[k] for k in counts], dtype=np.float64)
        return int(rng.choice(counts, p=p / p.sum()))
    if isinstance(spec, (int, float)):
        return int(spec)
    lo, hi = spec
    return int(rng.integers(lo, hi + 1))


def _sample_common(rng, size, P, type_name):
    """Draw the numbers shared by all trail types."""
    td = TYPE_DEFAULTS[type_name]
    cx, cy = _pick_position(P.position, rng, size)
    return {
        "cx": cx,
        "cy": cy,
        "angle": math.radians(_pick(P.angle, rng, ANGLE, DEFAULT_ANGLE, "angle")),
        "length": size * _pick(P.length, rng, LENGTH, DEFAULT_LENGTH, "length"),
        "fwhm": _pick(P.width, rng, WIDTH, td["width"], "width"),
        "blur": _pick(P.blur, rng, BLUR, DEFAULT_BLUR, "blur"),
        "amp": (_pick(P.brightness, rng, BRIGHTNESS, td["brightness"], "brightness")
                * _pick(P.transparency, rng, TRANSPARENCY, DEFAULT_TRANSPARENCY,
                        "transparency")),
        "tint": _pick_color(P.color, rng),
    }


# ---------------------------------------------------------------- patches

def to_float01(img):
    """Convert uint8 or uint16 images to float32 in [0, 1]."""
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    if img.dtype == np.uint16:
        return img.astype(np.float32) / 65535.0
    return np.clip(img.astype(np.float32), 0.0, 1.0)


def extract_patches(img, size=PATCH, stride=PATCH):
    """Cut an image into size x size patches. Drops partial edge patches."""
    h, w = img.shape[:2]
    patches = []
    for y in range(0, h - size + 1, stride):
        for x in range(0, w - size + 1, stride):
            patches.append(img[y:y + size, x:x + size])
    return patches


# ---------------------------------------------------------------- rendering

def _render(size, c, along_fn, length=None, cx=None, cy=None, angle=None):
    """Render one trail. Returns (shape, core), float32, peak 1 on the trail axis.

    shape includes the brightness changes along the trail (dashes, fading, flare).
    core is the same trail at full brightness all along; it sets the mask's width.

    along_fn(t, s) gives brightness along the trail.
    t runs 0 to 1 from start to end. s is the distance in pixels from the start.
    """
    length = c["length"] if length is None else length
    cx = c["cx"] if cx is None else cx
    cy = c["cy"] if cy is None else cy
    angle = c["angle"] if angle is None else angle

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    along = dx * cos_a + dy * sin_a    # pixels from the trail centre
    across = -dx * sin_a + dy * cos_a  # pixels from the trail axis

    sigma_w = c["fwhm"] * FWHM_TO_SIGMA
    sigma = math.sqrt(sigma_w ** 2 + c["blur"] ** 2)   # width and blur combine
    cross = np.exp(-0.5 * (across / sigma) ** 2)
    inside = np.clip(length / 2 - np.abs(along), 0.0, 1.0)  # soft 1 px ends

    dist_from_start = np.clip(along + length / 2, 0.0, None)
    t = np.clip(dist_from_start / length, 0.0, 1.0)
    core = (cross * inside).astype(np.float32)        # the trail with full brightness along it
    return (core * along_fn(t, dist_from_start)).astype(np.float32), core


def _flat(t, s):
    return np.ones_like(t)


# ---------------------------------------------------------------- trail types
# Each maker returns a list of (shape, contrast, core).

def _make_solid(rng, size, c):
    shape, core = _render(size, c, _flat)
    return [(shape, c["amp"], core)]


def _make_faint(rng, size, c):
    shape, core = _render(size, c, _flat)
    return [(shape, c["amp"], core)]


def _make_thick(rng, size, c):
    shape, core = _render(size, c, _flat)
    return [(shape, c["amp"], core)]


def _make_fading(rng, size, c):
    if rng.random() < 0.5:       # fades toward one end
        p = rng.uniform(0.7, 2.0)
        flip = rng.random() < 0.5

        def along_fn(t, s):
            u = 1.0 - t if flip else t
            return (1.0 - u) ** p
    else:                        # fades toward both ends
        p = rng.uniform(0.5, 1.5)

        def along_fn(t, s):
            # float32 sin(pi) is slightly below zero. Clip so the power gives no NaN.
            return np.clip(np.sin(math.pi * t), 0.0, None) ** p

    shape, core = _render(size, c, along_fn)
    return [(shape, c["amp"], core)]


def _make_flare(rng, size, c):
    base = rng.uniform(0.15, 0.4)
    t0 = rng.uniform(0.25, 0.75)
    w = rng.uniform(0.04, 0.12)

    def along_fn(t, s):
        return base + (1.0 - base) * np.exp(-0.5 * ((t - t0) / w) ** 2)

    shape, core = _render(size, c, along_fn)
    return [(shape, c["amp"], core)]


def _make_dashed(rng, size, c):
    period = rng.uniform(12.0, 50.0)
    duty = rng.uniform(0.4, 0.7)
    offset = rng.uniform(0.0, 1.0)
    edge = 0.1

    def along_fn(t, s):
        phase = (s / period + offset) % 1.0
        return np.clip(phase / edge, 0, 1) * np.clip((duty - phase) / edge, 0, 1)

    shape, core = _render(size, c, along_fn)
    return [(shape, c["amp"], core)]


def _make_parallel(rng, size, c):
    """A satellite train: 3 to 6 near-parallel trails."""
    n = int(rng.integers(3, 7))
    spacing = rng.uniform(6.0, 20.0)
    nx, ny = -math.sin(c["angle"]), math.cos(c["angle"])  # perpendicular

    layers = []
    for i in range(n):
        shift = (i - (n - 1) / 2) * spacing
        shape, core = _render(
            size, c, _flat,
            length=c["length"] * rng.uniform(0.9, 1.1),
            cx=c["cx"] + shift * nx,
            cy=c["cy"] + shift * ny,
            angle=c["angle"] + rng.uniform(-0.015, 0.015),
        )
        layers.append((shape, c["amp"] * rng.uniform(0.8, 1.0), core))
    return layers


def _make_beaded(rng, size, c):
    """A chain of small faint dots along a straight line, like a flickering or
    tumbling satellite, or a very faint trail broken up by grain.

    The mask covers the whole line, as real labels do, not just the dots.
    """
    spacing = rng.uniform(4.0, 12.0)
    dot_sigma = rng.uniform(0.7, 1.8)         # length of each dot along the trail
    base = rng.uniform(0.0, 0.25)             # faint continuous glow between dots
    p_gap = rng.uniform(0.0, 0.2)             # some dots missing
    span = c["length"] + 4 * spacing
    pos, x = [], -2 * spacing
    while x < span:
        pos.append(x)
        x += spacing * rng.uniform(0.7, 1.3)
    pos = np.array(pos)
    amps = rng.lognormal(0.0, 0.35, len(pos)) * (rng.random(len(pos)) >= p_gap)
    amps = amps / max(np.median(amps[amps > 0]) if (amps > 0).any() else 1.0, 1e-6)  # typical dot = 1
    grid = np.arange(0.0, c["length"] + 1.0, 0.25)
    prof = base + (amps[None, :] * np.exp(-0.5 * ((grid[:, None] - pos[None, :]) / dot_sigma) ** 2)).sum(1)

    def along_fn(t, s):
        return np.interp(s, grid, prof).astype(np.float32)

    shape, core = _render(size, c, along_fn)
    return [(shape, c["amp"], core, np.ones_like(core))]


_MAKERS = {
    "solid": _make_solid,
    "faint": _make_faint,
    "thick": _make_thick,
    "fading": _make_fading,
    "flare": _make_flare,
    "dashed": _make_dashed,
    "parallel": _make_parallel,
    "beaded": _make_beaded,
    "thin": _make_faint,
}


# ---------------------------------------------------------------- selection

def _check_names(names):
    bad = [n for n in names if n not in _MAKERS]
    if bad:
        raise ValueError(f"Unknown trail type {bad}. Choose from {list(TRAIL_TYPES)}.")


def resolve_types(rng, types=None, counts=None, weights=None, n_trails=None):
    """Return the list of trail types to draw for one patch."""
    if counts:
        _check_names(counts)
        out = []
        for name, n in counts.items():
            out += [name] * int(n)
        return out

    n = _pick_count(n_trails, rng)
    if weights:
        _check_names(weights)
        names = list(weights)
        p = np.array([weights[k] for k in names], dtype=np.float64)
        p = p / p.sum()
    else:
        names = list(types) if types else list(TRAIL_TYPES)
        _check_names(names)
        p = np.array([DEFAULT_TYPE_WEIGHTS.get(k, 1.0) for k in names], dtype=np.float64)
        p = p / p.sum()
    return [str(x) for x in rng.choice(names, size=n, p=p)]


# ---------------------------------------------------------------- main API

# ---------------------------------------------------------------- distractors
# Bright things that are NOT satellite trails. They are drawn with no mask,
# so the model learns to leave them alone.

DISTRACTORS = ("spike_star", "long_spike_star", "halo", "bent_line", "edge_glow", "hot_pixels")


def _blur_line_layer(canvas, fwhm):
    """Blur thin drawn lines to a soft width and scale their peak to 1."""
    sigma = max(fwhm / 2.355, 0.6)
    out = cv2.GaussianBlur(canvas, (0, 0), sigma)
    peak = out.max()
    return out / peak if peak > 0 else out


def _spike_star(rng, size):
    layer = np.zeros((size, size), np.float32)
    cx, cy = rng.uniform(0, size, 2)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    s = rng.uniform(1.5, 4.0)
    layer += rng.uniform(20, 60) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    spikes = np.zeros_like(layer)
    base = rng.choice([0.0, 45.0]) + rng.uniform(-5, 5)
    length = rng.uniform(15, 60)
    for k in range(4):                       # four diffraction spikes, fading outward
        ang = np.radians(base + 90 * k)
        steps = np.linspace(0, 1, 40)
        for t0, t1 in zip(steps[:-1], steps[1:]):
            p0 = (int(cx + np.cos(ang) * length * t0), int(cy + np.sin(ang) * length * t0))
            p1 = (int(cx + np.cos(ang) * length * t1), int(cy + np.sin(ang) * length * t1))
            cv2.line(spikes, p0, p1, float(1 - t0), 1, cv2.LINE_AA)
    layer += rng.uniform(4, 15) * _blur_line_layer(spikes, rng.uniform(1.5, 3.0))
    return layer


def _long_spike_star(rng, size):
    """A very bright, maxed-out star with long diffraction spikes reaching far across
    the image. Its long straight spikes look a lot like a trail, but are not one."""
    layer = np.zeros((size, size), np.float32)
    cx, cy = rng.uniform(-30, size + 30, 2)    # sometimes just outside the image
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    s = rng.uniform(2.5, 6.0)
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    layer += rng.uniform(80, 400) * np.exp(-r2 / (2 * s * s))          # maxes out the pixels
    layer += rng.uniform(3, 10) * np.exp(-np.sqrt(r2) / rng.uniform(6, 15))  # wide glow
    spikes = np.zeros_like(layer)
    base = rng.choice([0.0, 45.0]) + rng.uniform(-8, 8)
    length = rng.uniform(80, 320)
    n_arms = 4 if rng.random() < 0.7 else 2     # sometimes only one spike direction shows
    fade = rng.uniform(0.3, 0.8)
    for k in range(n_arms):
        ang = np.radians(base + (360 / n_arms) * k)
        steps = np.linspace(0, 1, 60)
        for t0, t1 in zip(steps[:-1], steps[1:]):
            p0 = (int(cx + np.cos(ang) * length * t0), int(cy + np.sin(ang) * length * t0))
            p1 = (int(cx + np.cos(ang) * length * t1), int(cy + np.sin(ang) * length * t1))
            cv2.line(spikes, p0, p1, float(1 - fade * t0), 1, cv2.LINE_AA)
    layer += rng.uniform(5, 25) * _blur_line_layer(spikes, rng.uniform(1.5, 3.5))
    return layer


def _halo(rng, size):
    canvas = np.zeros((size, size), np.float32)
    centre = (int(rng.uniform(-size * 0.3, size * 1.3)), int(rng.uniform(-size * 0.3, size * 1.3)))
    r = int(rng.uniform(20, 90))
    a0 = rng.uniform(0, 360)
    cv2.ellipse(canvas, centre, (r, r), 0, a0, a0 + rng.uniform(60, 360), 1.0, 1, cv2.LINE_AA)
    return rng.uniform(2, 6) * _blur_line_layer(canvas, rng.uniform(3, 10))


def _bent_line(rng, size):
    """Two straight arms meeting at a clear bend inside the image: a kinked or
    curved edge, never a straight line (a straight line would look like a trail)."""
    canvas = np.zeros((size, size), np.float32)
    v = rng.uniform(0.3, 0.7, 2) * size                      # the bend, well inside
    a1 = rng.uniform(0, 2 * np.pi)
    a2 = a1 + np.pi + rng.choice([-1, 1]) * np.radians(rng.uniform(30, 75))  # turn of 30-75 deg
    p1 = v + rng.uniform(40, 100) * np.array([np.cos(a1), np.sin(a1)])
    p2 = v + rng.uniform(40, 100) * np.array([np.cos(a2), np.sin(a2)])
    cv2.polylines(canvas, [np.array([p1, v, p2], np.int32)], False, 1.0, 1, cv2.LINE_AA)
    return rng.uniform(3, 10) * _blur_line_layer(canvas, rng.uniform(3, 10))


def _edge_glow(rng, size):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = [xx, size - 1 - xx, yy, size - 1 - yy][int(rng.integers(4))]
    return rng.uniform(3, 10) * np.exp(-dist / rng.uniform(8, 40))


def _hot_pixels(rng, size):
    """Cosmic-ray hits: a few tiny, sharp, very bright dots and dashes."""
    canvas = np.zeros((size, size), np.float32)
    for _ in range(int(rng.integers(3, 12))):
        p0 = rng.uniform(0, size, 2)
        ang = rng.uniform(0, 2 * np.pi)
        p1 = p0 + rng.uniform(0, 12) * np.array([np.cos(ang), np.sin(ang)])
        cv2.line(canvas, tuple(int(v) for v in p0), tuple(int(v) for v in p1),
                 float(rng.uniform(10, 40)), 1, cv2.LINE_AA)
    return canvas


_DISTRACTOR_MAKERS = {"spike_star": _spike_star, "long_spike_star": _long_spike_star, "halo": _halo, "bent_line": _bent_line,
                      "edge_glow": _edge_glow, "hot_pixels": _hot_pixels}


def add_distractors(img, rng, n=None, kinds=None):
    """Add 1 to 3 non-trail features to an image. Returns (image, kinds_used).

    Brightness is set relative to the image's own sky noise, like the trails.
    The mask is not touched: these must stay unmarked.
    """
    kinds = list(kinds) if kinds else list(DISTRACTORS)
    n = int(rng.integers(1, 4)) if n is None else n
    chosen = [str(k) for k in rng.choice(kinds, size=n)]
    _, noise = sky_level(img)
    out = img.astype(np.float32).copy()
    for k in chosen:
        layer = _DISTRACTOR_MAKERS[k](rng, img.shape[0]) * noise
        out += layer[..., None] if out.ndim == 3 else layer
    return np.clip(out, 0.0, 1.0), chosen


# ---------------------------------------------------------------- main API

def add_trails(img, rng, types=None, counts=None, weights=None,
               params=None, mask_thresh=MASK_THRESHOLD, p_distractor=0.0, return_base=False):
    """Add trails to a clean float32 image in [0, 1].

    Trail type, pick one:
      counts:  exact trails per patch, e.g. {"solid": 1, "flare": 2}
      weights: random mix, e.g. {"solid": 0.5, "faint": 0.5}
      types:   random mix, equal chance, e.g. ["solid", "dashed"]
      none:    all eight types; faint and beaded a little more often (DEFAULT_TYPE_WEIGHTS)
    Number of trails: params.n_trails. With counts, the counts decide it.

    params: a TrailParams or a dict with the same names.
    Brightness is contrast against this image's own sky noise.
    p_distractor: chance of also adding distractors (spikes, halos, bent lines,
    edge glows, hot pixels), which get no mask.

    Returns (image, mask, types_used). Mask is uint8 {0, 1}. It marks pixels
    within the trail's width (where its full-brightness shape reaches
    mask_thresh of its peak) and where the trail is visible (contrast >= 1.5).
    With return_base=True, also returns the image with its distractors but no
    trails: the exact "right answer" for scoring trail removal.
    """
    if params is None:
        params = TrailParams()
    elif isinstance(params, dict):
        params = TrailParams(**params)

    size = img.shape[0]
    rgb = img.ndim == 3
    chosen = resolve_types(rng, types, counts, weights, params.n_trails)
    _, noise = sky_level(img)
    noise = max(noise, MIN_NOISE) * BRIGHT_SCALE     # smooth skies: a trail must still be seen

    out = img.astype(np.float32).copy()
    if p_distractor and rng.random() < p_distractor:
        out, _ = add_distractors(out, rng)
    base = out.copy() if return_base else None
    mask = np.zeros((size, size), dtype=np.uint8)
    for name in chosen:
        c = _sample_common(rng, size, params, name)
        for layer_parts in _MAKERS[name](rng, size, c):
            shape, contrast, core = layer_parts[:3]
            layer = contrast * noise * shape
            if rgb:
                out += layer[..., None] * c["tint"][None, None, :]
            else:
                out += layer
            if len(layer_parts) > 3:      # the maker says how bright to count it for the mask
                along = layer_parts[3]
            else:
                along = np.divide(shape, core, out=np.zeros_like(shape), where=core > 1e-6)
            mask |= ((core >= mask_thresh) & (contrast * along >= 1.5)).astype(np.uint8)
    if return_base:
        return np.clip(out, 0.0, 1.0), mask, chosen, np.clip(base, 0.0, 1.0)
    return np.clip(out, 0.0, 1.0), mask, chosen


class SyntheticTrailDataset(Dataset):
    """Generates a new random trail set on every access.

    patches:      list of clean float32 arrays in [0, 1], 256x256 or 256x256x3.
    length:       samples per epoch.
    types, counts, weights, params: see add_trails.
    p_empty:      share of trail-free samples. Ignored when counts is set.
    seed:         fixed seed gives a fixed set (validation).
                  None gives fresh trails each epoch (training).
    return_types: also return a multi-hot vector (one value per trail type) marking the types used.
                  Use it for scores per trail type.
    """

    def __init__(self, patches, length=2000, types=None, counts=None,
                 weights=None, params=None, p_empty=0.1, seed=None,
                 return_types=False, p_distractor=DEFAULT_P_DISTRACTOR):
        if torch is None:
            raise ImportError("Install PyTorch to use SyntheticTrailDataset.")
        self.patches = patches
        self.length = length
        self.types = types
        self.counts = counts
        self.weights = weights
        self.params = params
        self.p_empty = p_empty
        self.seed = seed
        self.return_types = return_types
        self.p_distractor = p_distractor

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng = np.random.default_rng(None if self.seed is None else self.seed + idx)
        clean = self.patches[int(rng.integers(len(self.patches)))]

        if not self.counts and rng.random() < self.p_empty:
            img = clean
            if rng.random() < self.p_distractor:
                img, _ = add_distractors(clean, rng)
            mask = np.zeros(clean.shape[:2], dtype=np.uint8)
            used = []
        else:
            img, mask, used = add_trails(
                clean, rng, types=self.types, counts=self.counts,
                weights=self.weights, params=self.params,
                p_distractor=self.p_distractor)

        img = img[None] if img.ndim == 2 else img.transpose(2, 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))
        y = torch.from_numpy(mask[None].astype(np.float32))
        if not self.return_types:
            return x, y
        hot = torch.zeros(len(TRAIL_TYPES))
        for name in used:
            hot[TRAIL_TYPES.index(name)] = 1.0
        return x, y, hot


# ---------------------------------------------------------------- smoke test

def _fake_star_field(seed=0, rgb=True):
    rng = np.random.default_rng(seed)
    bg = rng.normal(0.08, 0.02, (PATCH, PATCH)).astype(np.float32)
    for _ in range(60):
        x, y = rng.integers(0, PATCH, 2)
        bg[y, x] = rng.uniform(0.5, 1.0)
    bg = np.clip(cv2.GaussianBlur(bg, (0, 0), 1.0) * 3, 0, 1)
    if not rgb:
        return bg
    return np.stack([bg * 0.95, bg, bg * 1.05], axis=-1).clip(0, 1)


def _tile(img, mask, label):
    m = np.repeat(mask[..., None].astype(np.float32), 3, axis=2)
    pair = np.hstack([img, m])
    pair = (pair[..., ::-1] * 255).astype(np.uint8).copy()   # RGB to BGR
    cv2.putText(pair, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1, cv2.LINE_AA)
    return pair


if __name__ == "__main__":
    bg = _fake_star_field()
    combos = [
        ("thin faint long horizontal",
         dict(types=["solid"], params=TrailParams(
             width="thin", brightness="faint", length="long", angle="horizontal",
             n_trails=1))),
        ("thick bright short ghost",
         dict(types=["solid"], params=TrailParams(
             width="thick", brightness="bright", length="short",
             transparency="ghost", n_trails=1))),
        ("no blur",
         dict(types=["solid"], params=TrailParams(
             width="thin", blur="none", brightness="bright", n_trails=1))),
        ("heavy blur",
         dict(types=["solid"], params=TrailParams(
             width="thin", blur="heavy", brightness="bright", n_trails=1))),
        ("color blue",
         dict(types=["solid"], params=TrailParams(
             color="blue", brightness="very_bright", width="medium",
             transparency="opaque", n_trails=1))),
        ("center, 3 trails, diagonal",
         dict(types=["solid"], params=TrailParams(
             position="center", angle="diagonal", n_trails=3,
             length="medium"))),
        ("very long vertical dashed",
         dict(types=["dashed"], params=TrailParams(
             length="very_long", angle="vertical", brightness="bright",
             n_trails=1))),
        ("parallel, medium width",
         dict(counts={"parallel": 1}, params=TrailParams(
             width="medium", length="long"))),
    ]
    tiles = []
    for i, (label, kw) in enumerate(combos):
        img, mask, used = add_trails(bg, np.random.default_rng(20 + i), **kw)
        tiles.append(_tile(img, mask, label))
        print(f"{label:30s} types={used} mask pixels={int(mask.sum())}")
    rows = [np.hstack([tiles[i], tiles[i + 1]]) for i in range(0, len(tiles), 2)]
    cv2.imwrite("synth_preview.png", np.vstack(rows))
    print("saved synth_preview.png")
