"""Train the road-following regressor.

Example:
    python tools/train.py --epochs 30
    python tools/train.py --resume runs/checkpoints/last.pth --device cuda
"""
import argparse
import csv
import os
import random
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from common.config import load_config, resolve_path, get  # noqa: E402
from common.dataset import XYDataset  # noqa: E402
from common.model import build_model  # noqa: E402
from common.preprocess import build_transform  # noqa: E402
from common.utils import ensure_dir, load_checkpoint, pick_device, set_seed  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to JSON config")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--val-fraction", type=float, default=None)
    parser.add_argument("--device", default=None, help="auto/cpu/cuda")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    parser.add_argument("--out-dir", default=None, help="checkpoint output dir")
    parser.add_argument("--amp", action="store_true", help="enable CUDA AMP")
    return parser.parse_args()


def category_loss(outputs, category_index, xy, num_categories):
    """MSE over the (x, y) slice belonging to each sample's category."""
    predicted = outputs.view(-1, num_categories, 2)
    rows = torch.arange(predicted.size(0), device=predicted.device)
    selected = predicted[rows, category_index.long()]
    return F.mse_loss(selected, xy)


def mean_pixel_error(outputs, category_index, xy, num_categories, image_size):
    predicted = outputs.view(-1, num_categories, 2)
    rows = torch.arange(predicted.size(0), device=predicted.device)
    selected = predicted[rows, category_index.long()]
    pixel_delta = (selected - xy) * (float(image_size) / 2.0)
    return torch.sqrt((pixel_delta ** 2).sum(dim=1)).mean().item()


def evaluate(model, loader, device, num_categories, image_size, use_amp):
    model.eval()
    total_loss, total_px, count = 0.0, 0.0, 0
    with torch.no_grad():
        for images, category_index, xy in loader:
            images = images.to(device)
            xy = xy.to(device)
            category_index = category_index.to(device)
            if use_amp:
                with torch.cuda.amp.autocast():
                    outputs = model(images)
            else:
                outputs = model(images)
            batch_size = images.size(0)
            total_loss += float(category_loss(outputs, category_index, xy,
                                              num_categories)) * batch_size
            total_px += mean_pixel_error(outputs, category_index, xy,
                                         num_categories, image_size) * batch_size
            count += batch_size
    return (total_loss / max(count, 1), total_px / max(count, 1))


def main():
    args = parse_args()
    cfg = load_config(args.config)
    tcfg = cfg.get("train", {})
    mcfg = cfg.get("model", {})

    epochs = args.epochs if args.epochs is not None else int(get(cfg, "train", "epochs", default=20))
    batch_size = args.batch_size if args.batch_size is not None else int(get(cfg, "train", "batch_size", default=8))
    lr = args.lr if args.lr is not None else float(get(cfg, "train", "learning_rate", default=5e-4))
    val_fraction = args.val_fraction if args.val_fraction is not None else float(get(cfg, "train", "val_fraction", default=0.2))
    seed = int(get(cfg, "train", "seed", default=42))
    patience = int(get(cfg, "train", "patience", default=5))
    image_size = int(get(cfg, "image_size", default=224))
    bgr_to_rgb = bool(get(cfg, "bgr_to_rgb", default=False))
    categories = list(cfg.get("categories", ["apex"]))
    num_categories = len(categories)
    dataset_dir = resolve_path(cfg.get("dataset_dir", "data"))
    out_dir = ensure_dir(resolve_path(args.out_dir or "runs/checkpoints"))
    log_dir = ensure_dir(resolve_path("runs/logs"))

    set_seed(seed)
    device = pick_device(args.device or get(cfg, "train", "device", default="auto"))
    use_amp = bool(args.amp and device.type == "cuda" and hasattr(torch.cuda, "amp"))
    if args.amp and not use_amp:
        print("[warn] AMP unavailable; training without it")

    base = XYDataset(dataset_dir, categories, transform=None, random_hflip=False)
    if len(base) == 0:
        raise RuntimeError("no images found in %s/<category>/*.jpg" % dataset_dir)

    indices = list(range(len(base)))
    random.Random(seed).shuffle(indices)
    n_val = int(len(indices) * val_fraction) if len(indices) > 1 else 0
    n_val = min(max(n_val, 1 if len(indices) > 1 else 0), len(indices) - 1 if len(indices) > 1 else 0)
    val_indices, train_indices = indices[:n_val], indices[n_val:]

    jitter = float(get(cfg, "train", "color_jitter", default=0.2))
    transform_train = build_transform(image_size, augment=True, color_jitter=jitter,
                                      bgr_to_rgb=bgr_to_rgb)
    transform_val = build_transform(image_size, augment=False, bgr_to_rgb=bgr_to_rgb)
    train_ds = Subset(XYDataset(dataset_dir, categories, transform=transform_train,
                                random_hflip=bool(get(cfg, "train", "random_hflip", default=True))),
                      train_indices)
    val_ds = Subset(XYDataset(dataset_dir, categories, transform=transform_val,
                              random_hflip=False), val_indices)
    print("[data] %d train / %d val images (%s)" % (len(train_ds), len(val_ds), categories))

    loader_kwargs = dict(batch_size=batch_size, num_workers=int(get(cfg, "train", "num_workers", default=0)))
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    eval_loader = val_loader if len(val_ds) else train_loader

    model = build_model(2 * num_categories,
                        backbone=get(cfg, "model", "backbone", default="resnet18"),
                        pretrained=bool(get(cfg, "model", "pretrained", default=True))).to(device)
    if args.resume:
        meta = load_checkpoint(model, resolve_path(args.resume), map_location=str(device))
        print("[model] resumed from %s (epoch %s)" % (args.resume, meta.get("epoch", "?")))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=float(get(cfg, "train", "weight_decay", default=1e-4)))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
                                                           factor=0.5, patience=2)
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    best_loss = float("inf")
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, seen = 0.0, 0
        for images, category_index, xy in train_loader:
            images = images.to(device)
            xy = xy.to(device)
            category_index = category_index.to(device)
            optimizer.zero_grad()

            if use_amp:
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = category_loss(outputs, category_index, xy, num_categories)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = category_loss(outputs, category_index, xy, num_categories)
                loss.backward()
                optimizer.step()

            batch_size_now = images.size(0)
            running_loss += float(loss) * batch_size_now
            seen += batch_size_now

        train_loss = running_loss / max(seen, 1)
        val_loss, val_px = evaluate(model, eval_loader, device, num_categories, image_size, use_amp)
        scheduler.step(val_loss)
        history.append((epoch, train_loss, val_loss, val_px))
        print("epoch %02d/%02d  train %.5f  val %.5f  val_err %.1fpx  lr %.2e"
              % (epoch, epochs, train_loss, val_loss, val_px,
                 optimizer.param_groups[0]["lr"]))

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "categories": categories,
            "image_size": image_size,
            "epoch": epoch,
            "val_loss": val_loss,
        }
        torch.save(checkpoint, str(out_dir / "last.pth"))
        if val_loss < best_loss:
            best_loss = val_loss
            stale = 0
            torch.save(checkpoint, str(out_dir / "best.pth"))
            print("[checkpoint] new best: %.5f -> %s" % (val_loss, out_dir / "best.pth"))
        else:
            stale += 1
            if stale >= patience:
                print("[early-stop] no improvement for %d epochs" % patience)
                break

    with (log_dir / "train_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_mse", "val_mse", "val_mean_pixel_error"])
        writer.writerows(history)

    print("[done] best val MSE %.5f | checkpoints: %s | log: %s"
          % (best_loss, out_dir, log_dir / "train_history.csv"))


if __name__ == "__main__":
    main()
