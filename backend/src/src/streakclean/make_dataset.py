"""Build a synthetic training set from clean astrophotographs.

Run from the src/ folder:

    python -m streakclean.make_dataset

It reads every image in data/raw/clean/, splits the source images into
train, val, and test, cuts each into 256x256 patches, and adds synthetic
trails. Splitting happens by source image, so no photo feeds two splits.

Output, for each split in data/patches/:

    clean/        the clean patch (target for restoration)
    images/       the patch with synthetic trails (input)
    masks/        the exact trail mask, 0 or 255
    reference/    (test split by default) the image with its look-alikes but no trails:
                  the exact right answer for scoring trail removal
    metadata.csv  one row per sample: files, number of trails, trail types

Images are saved as 16-bit PNG by default (--bits 8 for 8-bit sources).

Settings come from configs/default.yaml. Change them there or on the command line:

    python -m streakclean.make_dataset --variants 10
    python -m streakclean.make_dataset --types solid dashed
    python -m streakclean.make_dataset --param length=long --param width=thin
    python -m streakclean.make_dataset --param angle=[0,30] --param n_trails=2
    python -m streakclean.make_dataset --color        # RGB patches, set in_channels: 3
"""

import argparse
import csv
import shutil
import sys
from contextlib import ExitStack
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np

from .synth import (DEFAULT_P_DISTRACTOR, TrailParams, add_distractors, add_trails,
                    extract_patches, to_float01)

try:
    import yaml
except ImportError:
    yaml = None

ROOT = Path(__file__).resolve().parents[2]
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
SUBDIRS = ("clean", "images", "masks")


# ---------------------------------------------------------------- files

def load_config(path):
    path = Path(path)
    if not path.exists():
        return {}
    if yaml is None:
        sys.exit("Reading the config needs PyYAML. Run: pip install pyyaml")
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_image(path, color):
    """Read an image as float32 in [0, 1]. Gray is 2D. Color is HxWx3 in RGB."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = img[..., :3]
        code = cv2.COLOR_BGR2RGB if color else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    elif color:
        img = np.dstack([img] * 3)
    return to_float01(img)


def save_image(path, img, bits=16):
    """Write a float image in [0, 1] as an 8-bit or 16-bit PNG."""
    if bits == 8:
        arr = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    else:
        arr = np.clip(img * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    if arr.ndim == 3:
        arr = arr[..., ::-1]  # RGB to BGR for OpenCV
    cv2.imwrite(str(path), arr)


def to_u8_bgr(img):
    arr = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR if arr.ndim == 3 else cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------- splitting

def group_name(path, sep):
    """Source group of a file. With sep "__", frameA__p1.png and frameA__p2.png
    share the group frameA, so they always land in the same split."""
    return path.stem.split(sep)[0] if sep and sep in path.stem else path.stem


def split_sources(n, fractions, rng):
    """Assign each of n source images (or groups) to train, val, or test."""
    order = rng.permutation(n)
    n_val = max(1, round(n * fractions["val"]))
    n_test = max(1, round(n * fractions["test"]))
    n_train = n - n_val - n_test
    labels = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    out = [None] * n
    for idx, label in zip(order, labels):
        out[idx] = label
    return out


# ---------------------------------------------------------------- main

def parse_args():
    ap = argparse.ArgumentParser(description="Build a synthetic trail dataset.")
    ap.add_argument("--input", default=str(ROOT / "data/raw/clean"), help="folder of clean images")
    ap.add_argument("--output", default=str(ROOT / "data/patches"), help="output folder")
    ap.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    ap.add_argument("--size", type=int, help="patch size in pixels (config: data.patch_size)")
    ap.add_argument("--stride", type=int, help="patch stride (config: data.stride)")
    ap.add_argument("--variants", type=int, default=5, help="trail variants per clean patch")
    ap.add_argument("--seed", type=int, help="random seed (config: data.seed)")
    ap.add_argument("--types", nargs="+", help="trail types, e.g. solid dashed (config: synth.types)")
    ap.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                    help="trail parameter, e.g. length=long or angle=[0,30]. Repeat for more.")
    ap.add_argument("--p-empty", type=float, help="share of trail-free samples (config: synth.p_empty)")
    ap.add_argument("--p-distractor", type=float,
                    help="chance an image also gets unmasked distractors such as star spikes "
                         f"and halos (config: synth.p_distractor, default {DEFAULT_P_DISTRACTOR})")
    ap.add_argument("--color", action="store_true", help="RGB patches instead of grayscale")
    ap.add_argument("--allow-patch-split", action="store_true",
                    help="with fewer than 3 source images, split by patch. Scores will look too good.")
    ap.add_argument("--group-sep", default="__",
                    help="files whose names share the part before this separator come from one "
                         "photo and stay in one split (default: __). Use '' to turn off.")
    ap.add_argument("--bits", type=int, choices=(8, 16), default=16,
                    help="PNG bit depth. 8 is enough for 8-bit sources and halves the size.")
    ap.add_argument("--reference-splits", nargs="*", default=["test"],
                    help="splits that also get reference/ images (look-alikes, no trails) "
                         "for exact restoration scores (default: test)")
    ap.add_argument("--overwrite", action="store_true",
                    help="delete the generated clean, images, masks folders first")
    return ap.parse_args()


def build_params(synth_cfg, overrides):
    params = {k: v for k, v in (synth_cfg.get("params") or {}).items() if v is not None}
    valid = {f.name for f in fields(TrailParams)}
    for item in overrides:
        if "=" not in item:
            sys.exit(f"--param needs NAME=VALUE, got '{item}'.")
        key, value = item.split("=", 1)
        key = key.strip()
        if key not in valid:
            sys.exit(f"Unknown parameter '{key}'. Choose from {sorted(valid)}.")
        if yaml is None:
            sys.exit("--param needs PyYAML. Run: pip install pyyaml")
        params[key] = yaml.safe_load(value)
    return TrailParams(**params)


def prepare_output(out_dir, overwrite, ref_splits=()):
    for split in SPLITS:
        d = out_dir / split
        if overwrite:
            for sub in SUBDIRS + ("reference",):
                shutil.rmtree(d / sub, ignore_errors=True)
            (d / "metadata.csv").unlink(missing_ok=True)
        elif (d / "images").exists() and any((d / "images").iterdir()):
            sys.exit(f"{d / 'images'} already has files. Use --overwrite to replace them.")
        for sub in SUBDIRS + (("reference",) if split in ref_splits else ()):
            (d / sub).mkdir(parents=True, exist_ok=True)


def main():
    a = parse_args()
    cfg = load_config(a.config)
    data_cfg, synth_cfg = cfg.get("data", {}), cfg.get("synth", {})

    size = a.size or data_cfg.get("patch_size", 256)
    stride = a.stride or data_cfg.get("stride", size)
    seed = a.seed if a.seed is not None else data_cfg.get("seed", 42)
    fractions = data_cfg.get("split", {"train": 0.7, "val": 0.15, "test": 0.15})
    types = a.types or synth_cfg.get("types")
    p_empty = a.p_empty if a.p_empty is not None else synth_cfg.get("p_empty", 0.1)
    p_distractor = (a.p_distractor if a.p_distractor is not None
                    else synth_cfg.get("p_distractor", DEFAULT_P_DISTRACTOR))
    params = build_params(synth_cfg, a.param)

    in_dir, out_dir = Path(a.input), Path(a.output)
    if not in_dir.is_dir():
        sys.exit(f"Input folder not found: {in_dir}")
    files = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"No images in {in_dir}. Put clean astrophotographs there (png, jpg, tif).")

    rng = np.random.default_rng(seed)

    groups = sorted({group_name(p, a.group_sep) for p in files})
    if len(groups) < len(files):
        print(f"{len(files)} files from {len(groups)} source photos. "
              "Splitting by source photo.")

    patch_split = False
    if len(groups) >= 3:
        g_split = dict(zip(groups, split_sources(len(groups), fractions, rng)))
        source_split = [g_split[group_name(p, a.group_sep)] for p in files]
    elif a.allow_patch_split:
        patch_split = True
        source_split = [None] * len(files)
        print("Warning: fewer than 3 images. Splitting by patch. Patches from one photo "
              "land in several splits, so validation scores will look better than they are.")
    else:
        sys.exit(f"Found {len(groups)} source photo(s). Splitting by source needs at least 3: "
                 "one each for train, val, and test.\nAdd more clean images, or use "
                 "--allow-patch-split for a quick test.")

    ref_splits = set(a.reference_splits or [])
    prepare_output(out_dir, a.overwrite, ref_splits)

    counts = {s: {"sources": set(), "patches": 0, "samples": 0} for s in SPLITS}
    preview = []
    seen = set()

    with ExitStack() as stack:
        writers = {}
        for split in SPLITS:
            f = stack.enter_context(open(out_dir / split / "metadata.csv", "w", newline=""))
            w = csv.writer(f)
            w.writerow(["file", "source", "patch", "variant", "clean_file", "n_trails", "types"])
            writers[split] = w

        for src_idx, path in enumerate(files):
            img = load_image(path, a.color)
            if img is None:
                print(f"Skipped (cannot read): {path.name}")
                continue
            patches = extract_patches(img, size, stride)
            if not patches:
                print(f"Skipped (smaller than {size}x{size}): {path.name}")
                continue

            stem = path.stem if path.stem not in seen else f"{path.stem}_{src_idx}"
            seen.add(stem)
            if not patch_split:
                counts[source_split[src_idx]]["sources"].add(group_name(path, a.group_sep))

            for p_idx, clean in enumerate(patches):
                split = (str(rng.choice(SPLITS, p=[fractions["train"], fractions["val"],
                                                   fractions["test"]]))
                         if patch_split else source_split[src_idx])
                d = out_dir / split
                clean_name = f"{stem}_p{p_idx:04d}.png"
                save_image(d / "clean" / clean_name, clean, a.bits)
                counts[split]["patches"] += 1

                for k in range(a.variants):
                    if rng.random() < p_empty:
                        out, used = clean, []
                        if rng.random() < p_distractor:
                            out, _ = add_distractors(clean, rng)
                        mask = np.zeros(clean.shape[:2], np.uint8)
                        ref = out
                    else:
                        out, mask, used, ref = add_trails(clean, rng, types=types, params=params,
                                                          p_distractor=p_distractor,
                                                          return_base=True)
                    name = f"{stem}_p{p_idx:04d}_v{k}.png"
                    save_image(d / "images" / name, out, a.bits)
                    if split in ref_splits:
                        save_image(d / "reference" / name, ref, a.bits)
                    cv2.imwrite(str(d / "masks" / name), mask * 255)
                    writers[split].writerow([name, path.name, p_idx, k, clean_name,
                                             len(used), ";".join(used)])
                    counts[split]["samples"] += 1
                    if split == "train" and k == 0 and len(preview) < 8:
                        preview.append((out, mask))

            print(f"{path.name}: {len(patches)} patches")

    print("\nDone.")
    for s in SPLITS:
        c = counts[s]
        print(f"  {s:5s} sources={len(c['sources'])}  patches={c['patches']}  samples={c['samples']}")
    print(f"Output: {out_dir}")

    if preview:
        rows = []
        for i in range(0, len(preview) - 1, 2):
            pair = [np.hstack([to_u8_bgr(im), to_u8_bgr(mk.astype(np.float32))])
                    for im, mk in preview[i:i + 2]]
            rows.append(np.hstack(pair))
        if rows:
            prev_dir = ROOT / "outputs/previews"
            prev_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(prev_dir / "dataset_preview.png"), np.vstack(rows))
            print(f"Preview: {prev_dir / 'dataset_preview.png'}")


if __name__ == "__main__":
    main()
