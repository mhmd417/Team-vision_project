"""
train_transfer.py  --  Person 4: train / fine-tune a pre-trained CNN on Arabic-Indic digits.

Expected data layout (same for every team member):
    data/
      train/0 ... train/9      (each folder = one digit class, images inside)
      val/0   ... val/9
      test/0  ... test/9

Example:
    python train_transfer.py --data-dir data --arch resnet18     --out-dir runs/resnet18
    python train_transfer.py --data-dir data --arch mobilenet_v2 --out-dir runs/mobilenet_v2
    python train_transfer.py --smoke-test        # 1-minute sanity check on fake data (no download)

Training has 2 stages:
    1) head only     : backbone frozen, only the new 10-class layer is trained
    2) fine-tuning   : whole network unfrozen with a smaller learning rate
"""
import argparse
import json
import os
import random
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from torchvision import datasets

from tl_model import (SUPPORTED_ARCHS, build_model, eval_transform, head_parameters,
                      save_checkpoint, set_backbone_trainable, train_transform)


# --------------------------------------------------------------------------- #
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def detect_background(folder, n=200):
    """Return 0 (dark background) or 255 (light background) by looking at image borders."""
    ds = datasets.ImageFolder(folder)
    idxs = random.sample(range(len(ds.samples)), min(n, len(ds.samples)))
    vals = []
    for i in idxs:
        a = np.asarray(Image.open(ds.samples[i][0]).convert("L"))
        border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        vals.append(border.mean())
    return 255 if float(np.mean(vals)) > 127 else 0


def make_loaders(data_dir, img_size, batch_size, workers, bg_fill):
    data_dir = Path(data_dir)
    for split in ("train", "val"):
        if not (data_dir / split).is_dir():
            raise FileNotFoundError(f"Missing folder: {data_dir / split}")
    train_ds = datasets.ImageFolder(data_dir / "train", train_transform(img_size, bg_fill))
    val_ds = datasets.ImageFolder(data_dir / "val", eval_transform(img_size))
    test_ds = None
    if (data_dir / "test").is_dir():
        test_ds = datasets.ImageFolder(data_dir / "test", eval_transform(img_size))

    expected = [str(i) for i in range(10)]
    for name, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
        if ds is not None and ds.classes != expected:
            raise ValueError(f"[{name}] class folders must be exactly 0..9, found {ds.classes}")

    pin = torch.cuda.is_available()
    kw = dict(num_workers=workers, pin_memory=pin)
    train_dl = DataLoader(train_ds, batch_size, shuffle=True, **kw)
    val_dl = DataLoader(val_ds, batch_size, shuffle=False, **kw)
    test_dl = DataLoader(test_ds, batch_size, shuffle=False, **kw) if test_ds else None
    return train_ds, train_dl, val_dl, test_dl


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(1).cpu())
        labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


@torch.no_grad()
def latency_ms(model, device, img_size, runs=100, warmup=10):
    """Average time to classify ONE digit image (batch size 1)."""
    model = model.to(device).eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000


def plot_curves(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    stage_switch = next((h["epoch"] for h in history if h["stage"] == "finetune"), None)
    if stage_switch:
        for a in ax:
            a.axvline(stage_switch - 0.5, color="gray", ls="--", lw=0.8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix (test)")
    thr = cm.max() / 2 if cm.max() else 1
    for i in range(10):
        for j in range(10):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black", fontsize=8)
    fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- #
def make_synthetic_dataset(root, per_class=(24, 8, 8), size=28):
    """Tiny fake dataset (white digit characters on black) -- ONLY for a pipeline sanity check."""
    rng = random.Random(0)
    for split, n in zip(("train", "val", "test"), per_class):
        for d in range(10):
            folder = Path(root) / split / str(d)
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                img = Image.new("L", (size, size), 0)
                ImageDraw.Draw(img).text((rng.randint(4, 14), rng.randint(4, 12)), str(d), fill=255)
                img.save(folder / f"{i}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--arch", default="resnet18", choices=SUPPORTED_ARCHS)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--img-size", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs-head", type=int, default=3)
    ap.add_argument("--epochs-finetune", type=int, default=12)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-finetune", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (debug only)")
    ap.add_argument("--smoke-test", action="store_true", help="fast sanity check on fake data")
    args = ap.parse_args()

    tmp = None
    if args.smoke_test:
        tmp = tempfile.TemporaryDirectory()
        make_synthetic_dataset(tmp.name)
        args.data_dir, args.no_pretrained = tmp.name, True
        args.epochs_head, args.epochs_finetune, args.batch_size, args.workers = 1, 1, 32, 0
        args.out_dir = args.out_dir or os.path.join(tmp.name, "run")
    args.out_dir = args.out_dir or f"runs/{args.arch}"
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | arch: {args.arch} | img_size: {args.img_size}")

    bg_fill = detect_background(Path(args.data_dir) / "train")
    print(f"Detected background level: {bg_fill} ({'white' if bg_fill else 'black'} background)")
    train_ds, train_dl, val_dl, test_dl = make_loaders(
        args.data_dir, args.img_size, args.batch_size, args.workers, bg_fill)
    print(f"Train: {len(train_dl.dataset)} | Val: {len(val_dl.dataset)} | "
          f"Test: {len(test_dl.dataset) if test_dl else 0}")

    model = build_model(args.arch, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    ckpt_path = out / "best_model.pt"

    history, best = [], {"val_acc": -1.0, "val_loss": float("inf"), "epoch": 0}
    epoch, t_start = 0, time.time()

    stages = [("head", args.epochs_head, args.lr_head, False),
              ("finetune", args.epochs_finetune, args.lr_finetune, True)]
    for stage, n_ep, lr, unfreeze in stages:
        if n_ep <= 0:
            continue
        set_backbone_trainable(model, args.arch, unfreeze)
        params = model.parameters() if unfreeze else head_parameters(model, args.arch)
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_ep) if unfreeze else None
        for _ in range(n_ep):
            epoch += 1
            t0 = time.time()
            tr_loss, tr_acc = run_epoch(model, train_dl, criterion, device, optimizer)
            va_loss, va_acc = run_epoch(model, val_dl, criterion, device)
            cur_lr = optimizer.param_groups[0]["lr"]
            if scheduler:
                scheduler.step()
            history.append(dict(epoch=epoch, stage=stage, lr=cur_lr,
                                train_loss=tr_loss, train_acc=tr_acc,
                                val_loss=va_loss, val_acc=va_acc, seconds=time.time() - t0))
            print(f"[{stage:8s}] ep {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                  f"val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time() - t0:.1f}s")
            if va_acc > best["val_acc"] or (va_acc == best["val_acc"] and va_loss < best["val_loss"]):
                best = dict(val_acc=va_acc, val_loss=va_loss, epoch=epoch)
                save_checkpoint(ckpt_path, model, args.arch, args.img_size, train_ds.classes,
                                extra={"val_acc": float(va_acc), "epoch": epoch})
    train_seconds = time.time() - t_start
    print(f"Training time: {train_seconds:.1f}s | best epoch {best['epoch']} (val acc {best['val_acc']:.4f})")

    # ---- final evaluation of the BEST checkpoint on the unseen test set ---- #
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    metrics = {
        "arch": args.arch, "img_size": args.img_size, "pretrained": not args.no_pretrained,
        "train_seconds": round(train_seconds, 1), "best_epoch": best["epoch"],
        "best_val_acc": best["val_acc"], "best_val_loss": best["val_loss"],
        "model_size_mb": round(os.path.getsize(ckpt_path) / 1e6, 2),
        "num_params": sum(p.numel() for p in model.parameters()),
        "inference_ms_per_digit_cpu": round(latency_ms(model.cpu(), torch.device("cpu"), args.img_size), 2),
    }
    model.to(device)
    if device.type == "cuda":
        metrics["inference_ms_per_digit_gpu"] = round(latency_ms(model, device, args.img_size), 2)
    if test_dl is not None:
        te_loss, te_acc = run_epoch(model, test_dl, criterion, device)
        preds, labels = predict_all(model, test_dl, device)
        cm = np.zeros((10, 10), dtype=int)
        for t, p in zip(labels, preds):
            cm[t, p] += 1
        per_class = {str(c): float(cm[c, c] / cm[c].sum()) if cm[c].sum() else None for c in range(10)}
        metrics.update(test_loss=te_loss, test_acc=te_acc, per_class_acc=per_class)
        plot_confusion(cm, out / "confusion_matrix.png")
        print(f"TEST  loss {te_loss:.4f} | acc {te_acc:.4f}")
    else:
        print("No test/ folder found -> skipped test evaluation.")

    (out / "history.json").write_text(json.dumps(history, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    plot_curves(history, out / "training_curves.png")
    print("Saved to:", out.resolve())
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class_acc"}, indent=2))

    if args.smoke_test:
        from tl_model import DigitClassifier
        clf = DigitClassifier(ckpt_path, device="cpu")
        img = np.asarray(Image.open(next((Path(args.data_dir) / "test" / "3").glob("*.png"))))
        print("Smoke-test DigitClassifier.predict ->", clf.predict(img))
        print("SMOKE TEST PASSED")
        tmp.cleanup()


if __name__ == "__main__":
    main()
