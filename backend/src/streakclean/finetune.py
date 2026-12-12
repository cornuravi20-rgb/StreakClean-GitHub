"""Fine-tune the trained U-Net on real satellite trails.

Run from the src/ folder:

    python -m streakclean.finetune --base ../outputs_10k/checkpoints/best.pt

What it does:

  1. Splits the real trails (data/real) by telescope frame into
     fine-tune train, fine-tune val and real test. Pieces of one frame stay together.
  2. Scores the starting model on the real test set and the synthetic test set.
  3. Trains it a little more on the real train pieces (with and without trails),
     mixed with some synthetic images so it does not forget them, at a low
     learning rate. Keeps the epoch with the best real-val IoU.
  4. Scores the fine-tuned model on the same test sets and prints a before/after table.

Writes to outputs_finetune/ (or --out):

    checkpoints/best.pt    the fine-tuned model
    checkpoints/last.pt    the latest epoch
    logs/real_split.json   which frames went where
    logs/history.csv, logs/training_curves.png
    logs/comparison.csv    before/after table
    logs/results.json      all scores
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from .model import BCEDiceLoss, UNet
from .train import PairDataset, evaluate, fmt_time, pick_device, save_curves

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- split

def frame_of(name):
    """Telescope frame of a piece: the part of the file name before '__'."""
    return name.split("__")[0]


def split_by_frame(files, test_share, val_share, seed):
    """Assign whole frames to test, val and train, aiming at the given shares of pieces."""
    by_frame = {}
    for f in files:
        by_frame.setdefault(frame_of(f), []).append(f)
    frames = sorted(by_frame)
    random.Random(seed).shuffle(frames)

    total = len(files)
    split = {"test": [], "val": [], "train": []}
    counts = {"test": 0, "val": 0, "train": 0}
    for fr in frames:
        n = len(by_frame[fr])
        if counts["test"] < test_share * total:
            part = "test"
        elif counts["val"] < val_share * total:
            part = "val"
        else:
            part = "train"
        split[part].append(fr)
        counts[part] += n
    pieces = {k: sorted(f for fr in v for f in by_frame[fr]) for k, v in split.items()}
    return split, pieces


def has_trail(mask_dir, name):
    import cv2
    m = cv2.imread(str(mask_dir / name), cv2.IMREAD_GRAYSCALE)
    return m is not None and bool((m > 127).any())


# ---------------------------------------------------------------- main

def parse_args():
    ap = argparse.ArgumentParser(description="Fine-tune the U-Net on real trails.")
    ap.add_argument("--base", default=str(ROOT / "outputs/checkpoints/best.pt"),
                    help="the trained model to start from")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "outputs_finetune"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4, help="10x lower than training")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patience", type=int, default=5, help="stop after this many epochs without a better real-val IoU")
    ap.add_argument("--synthetic-mix", type=float, default=0.5,
                    help="synthetic images per epoch, as a share of the real train pieces (0 = none)")
    ap.add_argument("--synthetic-test-limit", type=int, default=2000,
                    help="synthetic test images to score before and after (0 = all)")
    ap.add_argument("--test-share", type=float, default=0.25, help="share of real pieces held out for the final test")
    ap.add_argument("--val-share", type=float, default=0.15, help="share of real pieces for choosing the best epoch")
    ap.add_argument("--extra-real", nargs="*", default=[],
                    help="more real trails, already split: folders holding train/ val/ test/ "
                         "(each with images/ and masks/), e.g. data/real_sy/patches")
    ap.add_argument("--real-repeat", type=int, default=1,
                    help="show the ASTA real training pieces this many times per epoch "
                         "(gives them more weight next to a large --extra-real set)")
    ap.add_argument("--select-on", choices=["all", "asta"], default="all",
                    help="pick the best epoch on all real val images, or on the ASTA val frames only")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    a = parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    data, out = Path(a.data), Path(a.out)
    real_img, real_mask = data / "real/images", data / "real/masks"
    syn = data / "synthetic"
    base_path = Path(a.base)
    for p, what in [(base_path, "Starting model"), (real_img, "Real images"), (real_mask, "Real masks")]:
        if not p.exists():
            sys.exit(f"{what} not found: {p}")
    ck_dir, log_dir = out / "checkpoints", out / "logs"
    ck_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ split the real pieces by frame
    real_files = sorted(p.name for p in real_img.iterdir() if p.suffix.lower() == ".png")
    frames, pieces = split_by_frame(real_files, a.test_share, a.val_share, a.seed)
    with open(log_dir / "real_split.json", "w") as f:
        json.dump({"frames": frames, "pieces": {k: len(v) for k, v in pieces.items()},
                   "extra_real": [str(x) for x in a.extra_real]}, f, indent=2)
    with_trail = {k: sum(has_trail(real_mask, n) for n in v) for k, v in pieces.items()}
    print("Real trails split by telescope frame:")
    for k in ("train", "val", "test"):
        print(f"  {k:5s} {len(frames[k]):2d} frames | {len(pieces[k]):5,} pieces "
              f"({with_trail[k]:,} with a trail, {len(pieces[k]) - with_trail[k]:,} without)")

    # ------------------------------------------------ data
    device = pick_device(a.device)
    kw = dict(batch_size=a.batch_size, num_workers=a.workers,
              persistent_workers=a.workers > 0, pin_memory=device.type == "cuda")
    real_train = PairDataset(real_img, real_mask, augment=True, files=pieces["train"])
    real_val = PairDataset(real_img, real_mask, files=pieces["val"])
    real_test = PairDataset(real_img, real_mask, files=pieces["test"])
    if a.real_repeat > 1:
        real_train = ConcatDataset([real_train] * a.real_repeat)
    asta_val = real_val
    extra_tests = {}
    for ex in a.extra_real:
        ex = Path(ex)
        name = ex.parent.name if ex.name == "patches" else ex.name
        got = {k: PairDataset(ex / k / "images", ex / k / "masks", augment=(k == "train"))
               for k in ("train", "val", "test") if (ex / k / "images").is_dir()}
        if "train" in got:
            real_train = ConcatDataset([real_train, got["train"]])
        if "val" in got:
            real_val = ConcatDataset([real_val, got["val"]])
        if "test" in got:
            extra_tests[f"{name}_test"] = got["test"]
        print(f"  + {name}: " + " | ".join(f"{k} {len(v):,}" for k, v in got.items()))
    syn_train = syn_test = None
    if (syn / "train/images").is_dir():
        syn_train = PairDataset(syn / "train/images", syn / "train/masks", augment=True)
        syn_test = PairDataset(syn / "test/images", syn / "test/masks",
                               limit=a.synthetic_test_limit or None, seed=a.seed)
    elif a.synthetic_mix > 0:
        print("Synthetic data not found: fine-tuning on real pieces only.")
    n_syn = int(round(a.synthetic_mix * len(real_train))) if syn_train else 0

    val_dl = DataLoader(asta_val if a.select_on == "asta" else real_val, shuffle=False, **kw)
    test_sets = {"real_test": DataLoader(real_test, shuffle=False, **kw)}
    for name, ds in extra_tests.items():
        test_sets[name] = DataLoader(ds, shuffle=False, **kw)
    if syn_test is not None:
        test_sets["synthetic_test"] = DataLoader(syn_test, shuffle=False, **kw)

    # ------------------------------------------------ starting model
    ck = torch.load(base_path, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    model = UNet(in_channels=cfg.get("in_channels", 1), base=cfg.get("base", 16)).to(device)
    model.load_state_dict(ck["model"])
    loss_fn = BCEDiceLoss()
    print(f"Device: {device} | starting model: {base_path} (epoch {ck.get('epoch', '?')})")

    print("Scoring the starting model...")
    before = {name: evaluate(model, dl, device, loss_fn, a.threshold) for name, dl in test_sets.items()}
    base_val = evaluate(model, val_dl, device, loss_fn, a.threshold)
    for name, r in before.items():
        print(f"  {name:15s} P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f} IoU {r['iou']:.3f}")
    print(f"  {'real_val':15s} IoU {base_val['iou']:.3f}  (the score fine-tuning has to beat)")

    # ------------------------------------------------ fine-tune
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    best_iou, best_epoch, bad, history = base_val["iou"], 0, 0, []
    best_path = ck_dir / "best.pt"
    run_cfg = {**cfg, "threshold": a.threshold, "fine_tuned_from": str(base_path)}
    torch.save({"model": model.state_dict(), "epoch": 0, "val": base_val, "config": run_cfg}, best_path)

    print(f"Fine-tuning: {len(real_train):,} real + {n_syn:,} synthetic images per epoch | "
          f"lr {a.lr} | up to {a.epochs} epochs (stop after {a.patience} without progress)")
    print("-" * 96)
    t_run = time.time()
    rng = random.Random(a.seed)
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        parts = [real_train]
        if n_syn:
            parts.append(Subset(syn_train, rng.sample(range(len(syn_train)), n_syn)))
        train_dl = DataLoader(ConcatDataset(parts), shuffle=True, drop_last=True,
                              batch_size=a.batch_size, num_workers=a.workers,
                              pin_memory=device.type == "cuda")
        model.train()
        run_loss, seen = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * x.shape[0]
            seen += x.shape[0]

        val = evaluate(model, val_dl, device, loss_fn, a.threshold)
        sched.step(val["iou"])
        took = time.time() - t0
        row = {"epoch": epoch, "train_loss": run_loss / max(seen, 1), "val_loss": val["loss"],
               "val_precision": val["precision"], "val_recall": val["recall"],
               "val_f1": val["f1"], "val_iou": val["iou"],
               "lr": opt.param_groups[0]["lr"], "seconds": round(took, 1)}
        history.append(row)
        improved = val["iou"] > best_iou
        if improved:
            best_iou, best_epoch, bad = val["iou"], epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val, "config": run_cfg}, best_path)
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "epoch": epoch, "config": run_cfg}, ck_dir / "last.pt")
        with open(log_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)
        save_curves(history, log_dir / "training_curves.png")
        print(f"Epoch {epoch:2d} | train loss {row['train_loss']:.4f} | real val: "
              f"P {val['precision']:.3f} R {val['recall']:.3f} F1 {val['f1']:.3f} IoU {val['iou']:.3f}"
              f"{'  * best' if improved else ''} | {fmt_time(took)}")
        if bad >= a.patience:
            print(f"No improvement for {a.patience} epochs. Stopping early.")
            break
    print("-" * 96)
    print(f"Fine-tuning time: {fmt_time(time.time() - t_run)} | best real-val IoU {best_iou:.3f} "
          f"(epoch {best_epoch}{', no improvement: kept the starting model' if best_epoch == 0 else ''})")

    # ------------------------------------------------ before / after
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
    after = {name: evaluate(model, dl, device, loss_fn, a.threshold) for name, dl in test_sets.items()}

    print("\nBefore vs after fine-tuning (same test images):")
    print(f"  {'set':15s} {'':7s} {'P':>6s} {'R':>6s} {'F1':>6s} {'IoU':>6s}")
    rows = []
    for name in test_sets:
        for when, r in (("before", before[name]), ("after", after[name])):
            print(f"  {name:15s} {when:7s} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f} {r['iou']:6.3f}")
            rows.append({"set": name, "model": when, "precision": round(r["precision"], 4),
                         "recall": round(r["recall"], 4), "f1": round(r["f1"], 4), "iou": round(r["iou"], 4)})
    with open(log_dir / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(log_dir / "results.json", "w") as f:
        json.dump({"base_model": str(base_path), "best_epoch": best_epoch, "threshold": a.threshold,
                   "real_split_pieces": {k: len(v) for k, v in pieces.items()},
                   "before": before, "after": after, "best_real_val": best_iou}, f, indent=2)
    print(f"\nSaved: {best_path}, {log_dir / 'comparison.csv'}, {log_dir / 'training_curves.png'}")
    print(f"Use the real test frames listed in {log_dir / 'real_split.json'} for any further real-image scores.")


if __name__ == "__main__":
    main()
