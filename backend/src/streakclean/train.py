"""Train the StreakClean U-Net on the synthetic dataset.

Run from the src/ folder:

    python -m streakclean.train --quick      # 5-minute check that everything works
    python -m streakclean.train              # full training
    python -m streakclean.train --resume     # continue after a stop
    python -m streakclean.train --init path/to/best.pt --lr 0.0003   # build on an earlier model

Expects this layout (the downloaded dataset):

    data/synthetic/train/images, masks
    data/synthetic/val/images,   masks
    data/synthetic/test/images,  masks
    data/real/images, masks                  (optional: real trails)

Each epoch prints the loss, Precision, Recall, F1, IoU, and the time it took.
Writes to outputs/:

    checkpoints/best.pt     the model with the best validation IoU
    checkpoints/last.pt     the latest epoch (used by --resume)
    logs/history.csv        one row per epoch
    logs/training_curves.png
    logs/results.json       final scores on the synthetic test set and real images

Settings come from configs/default.yaml (train: section) or the command line.
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .model import BCEDiceLoss, UNet

try:
    import yaml
except ImportError:
    yaml = None

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- data

class PairDataset(Dataset):
    """Image and mask pairs with the same file name in two folders."""

    def __init__(self, img_dir, mask_dir, limit=None, augment=False, seed=0, files=None):
        self.img_dir, self.mask_dir = Path(img_dir), Path(mask_dir)
        if not self.img_dir.is_dir():
            raise FileNotFoundError(f"Folder not found: {self.img_dir}")
        if files is None:  # every PNG in the folder
            files = sorted(p.name for p in self.img_dir.iterdir() if p.suffix.lower() == ".png")
        else:
            files = sorted(files)
        missing = [f for f in files[:50] if not (self.mask_dir / f).exists()]
        if missing:
            raise FileNotFoundError(f"No mask for {missing[0]} in {self.mask_dir}")
        if limit and limit < len(files):
            files = sorted(random.Random(seed).sample(files, limit))
        self.files = files
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        name = self.files[i]
        img = cv2.imread(str(self.img_dir / name), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(self.mask_dir / name), cv2.IMREAD_GRAYSCALE)
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        scale = 65535.0 if img.dtype == np.uint16 else 255.0
        img = img.astype(np.float32) / scale
        mask = (mask > 127).astype(np.float32)

        if self.augment:  # flips and 90-degree turns: trails can point any way
            if random.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if random.random() < 0.5:
                img, mask = img[::-1], mask[::-1]
            k = random.randint(0, 3)
            img, mask = np.rot90(img, k), np.rot90(mask, k)

        return (torch.from_numpy(np.ascontiguousarray(img))[None],
                torch.from_numpy(np.ascontiguousarray(mask))[None])


# ---------------------------------------------------------------- metrics

class Scores:
    """Pixel-level Precision, Recall, F1, and IoU over a whole set."""

    def __init__(self, threshold=0.5):
        self.t = threshold
        self.tp = self.fp = self.fn = 0
        self.loss_sum, self.n = 0.0, 0

    def update(self, logits, target, loss=None):
        pred = torch.sigmoid(logits) > self.t
        truth = target > 0.5
        self.tp += int((pred & truth).sum())
        self.fp += int((pred & ~truth).sum())
        self.fn += int((~pred & truth).sum())
        if loss is not None:
            self.loss_sum += float(loss.detach()) * target.shape[0]
            self.n += target.shape[0]

    def result(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        out = {"precision": p, "recall": r, "f1": f1, "iou": iou}
        if self.n:
            out["loss"] = self.loss_sum / self.n
        return out


@torch.no_grad()
def evaluate(model, loader, device, loss_fn=None, threshold=0.5):
    model.eval()
    s = Scores(threshold)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        s.update(logits, y, loss_fn(logits, y) if loss_fn else None)
    return s.result()


# ---------------------------------------------------------------- helpers

def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")   # Apple Silicon GPU (M1, M2, ...)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def fmt_time(sec):
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


def load_config(path):
    path = Path(path)
    if not path.exists() or yaml is None:
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def save_curves(history, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    ax[0].set_title("Loss (BCE + Dice)")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    for key in ("val_iou", "val_f1", "val_precision", "val_recall"):
        ax[1].plot(ep, [h[key] for h in history], label=key.replace("val_", ""))
    ax[1].set_title("Validation scores")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylim(0, 1)
    ax[1].legend()
    from matplotlib.ticker import MaxNLocator
    for a_ in ax:
        a_.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def parse_args():
    ap = argparse.ArgumentParser(description="Train the StreakClean U-Net.")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder holding synthetic/ and real/")
    ap.add_argument("--out", default=str(ROOT / "outputs"), help="where checkpoints and logs go")
    ap.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    ap.add_argument("--epochs", type=int, help="max epochs (config: train.epochs)")
    ap.add_argument("--batch-size", type=int, help="config: train.batch_size")
    ap.add_argument("--lr", type=float, help="learning rate (config: train.lr)")
    ap.add_argument("--patience", type=int, help="stop after this many epochs without a better val IoU")
    ap.add_argument("--workers", type=int, help="data loading processes (config: train.num_workers)")
    ap.add_argument("--threshold", type=float, default=0.5, help="probability that counts as trail")
    ap.add_argument("--device", default="auto", help="auto, mps, cuda, or cpu")
    ap.add_argument("--quick", action="store_true",
                    help="small check run: 2,000 train and 500 val images, 5 epochs")
    ap.add_argument("--train-limit", type=int, help="use only this many training images")
    ap.add_argument("--val-limit", type=int, help="use only this many validation images")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoints/last.pt")
    ap.add_argument("--init", help="start from this model's weights (e.g. an earlier best.pt) "
                                   "as a new run: epochs, optimizer and best score start fresh")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    a = parse_args()
    cfg = load_config(a.config)
    tcfg, mcfg = cfg.get("train", {}) or {}, cfg.get("model", {}) or {}

    epochs = a.epochs or tcfg.get("epochs", 50)
    batch = a.batch_size or tcfg.get("batch_size", 16)
    lr = a.lr or tcfg.get("lr", 1e-3)
    patience = a.patience or tcfg.get("patience", 8)
    workers = a.workers if a.workers is not None else tcfg.get("num_workers", 2)
    train_limit, val_limit = a.train_limit, a.val_limit
    if a.quick:
        epochs = a.epochs or 5
        train_limit = train_limit or 2000
        val_limit = val_limit or 500

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    data, out = Path(a.data), Path(a.out)
    ck_dir, log_dir = out / "checkpoints", out / "logs"
    ck_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    syn = data / "synthetic"

    try:
        train_ds = PairDataset(syn / "train/images", syn / "train/masks", train_limit, augment=True, seed=a.seed)
        val_ds = PairDataset(syn / "val/images", syn / "val/masks", val_limit, seed=a.seed)
    except FileNotFoundError as e:
        sys.exit(f"{e}\nPut the dataset in {syn} (train/, val/, test/ with images/ and masks/).")

    device = pick_device(a.device)
    loader_kw = dict(batch_size=batch, num_workers=workers,
                     persistent_workers=workers > 0, pin_memory=device.type == "cuda")
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_dl = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = UNet(in_channels=mcfg.get("in_channels", 1), base=mcfg.get("base", 16)).to(device)
    loss_fn = BCEDiceLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)

    start_epoch, best_iou, bad_epochs, history = 1, -1.0, 0, []
    last_path, best_path = ck_dir / "last.pt", ck_dir / "best.pt"
    if a.resume:
        if not last_path.exists():
            sys.exit(f"Nothing to resume: {last_path} not found.")
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        best_iou, bad_epochs, history = ck["best_iou"], ck["bad_epochs"], ck["history"]
        print(f"Resuming from epoch {ck['epoch']} (best val IoU {best_iou:.4f})")
    elif a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"] if "model" in ck else ck)
        print(f"Starting from the weights in {a.init}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | parameters: {n_params:,}")
    print(f"Train: {len(train_ds):,} images | Val: {len(val_ds):,} images | "
          f"batch {batch} | lr {lr} | up to {epochs} epochs (stop after {patience} without progress)")
    print("-" * 96)

    run_cfg = {"in_channels": mcfg.get("in_channels", 1), "base": mcfg.get("base", 16),
               "threshold": a.threshold}
    hist_path = log_dir / "history.csv"
    t_run = time.time()

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, seen = 0.0, 0
        n_batches = len(train_dl)
        for i, (x, y) in enumerate(train_dl, 1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * x.shape[0]
            seen += x.shape[0]
            if i % 100 == 0 or i == n_batches:
                print(f"\r  epoch {epoch} | batch {i}/{n_batches} | loss {run_loss / seen:.4f} | "
                      f"{fmt_time(time.time() - t0)}", end="", flush=True)
        print()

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
            best_iou, bad_epochs = val["iou"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val,
                        "config": run_cfg}, best_path)
        else:
            bad_epochs += 1
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "epoch": epoch, "best_iou": best_iou,
                    "bad_epochs": bad_epochs, "history": history, "config": run_cfg}, last_path)

        with open(hist_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)
        save_curves(history, log_dir / "training_curves.png")

        left = (epochs - epoch) * took
        print(f"Epoch {epoch:3d} | train loss {row['train_loss']:.4f} | val loss {val['loss']:.4f} | "
              f"P {val['precision']:.3f} R {val['recall']:.3f} F1 {val['f1']:.3f} "
              f"IoU {val['iou']:.3f}{'  * best' if improved else ''} | {fmt_time(took)}"
              f" | up to {fmt_time(left)} left")

        if bad_epochs >= patience:
            print(f"No improvement for {patience} epochs. Stopping early.")
            break

    print("-" * 96)
    print(f"Training time: {fmt_time(time.time() - t_run)} | best val IoU {best_iou:.4f}")

    # ------------------------------------------------ final scores with the best model
    if not best_path.exists():
        return
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    results = {"best_epoch": ck["epoch"], "threshold": a.threshold, "validation": ck["val"]}
    sets = {"synthetic_test": (syn / "test/images", syn / "test/masks"),
            "real": (data / "real/images", data / "real/masks")}
    for name, (img_dir, mask_dir) in sets.items():
        if not img_dir.is_dir():
            print(f"{name}: skipped ({img_dir} not found)")
            continue
        ds = PairDataset(img_dir, mask_dir, val_limit if a.quick else None, seed=a.seed)
        dl = DataLoader(ds, shuffle=False, **loader_kw)
        r = evaluate(model, dl, device, loss_fn, a.threshold)
        r["images"] = len(ds)
        results[name] = r
        print(f"{name:15s} ({len(ds):,} images) | P {r['precision']:.3f} R {r['recall']:.3f} "
              f"F1 {r['f1']:.3f} IoU {r['iou']:.3f}")
    with open(log_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {best_path}, {log_dir / 'results.json'}, {log_dir / 'training_curves.png'}")


if __name__ == "__main__":
    main()
