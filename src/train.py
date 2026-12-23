"""Trains the dish classifier with the recipe of dp_final.ipynb and writes a 12 MB model file.

    python src/train.py --images <folder of the Kaggle images> --metadata indian_food.csv --out runs/dinov2

Images: Kaggle iamsouravbanerjee/indian-food-images-dataset. Metadata: Kaggle nehaprabhavalkar/indian-food-101.
The best epoch on the validation images is kept. Then the softmax temperature is fitted on the validation images
and the model is scored once on the test images.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dishes import dish_metadata
from food_data import FoodImages, build_transforms, find_image_root, make_splits, mixup_cutmix
from food_model import FoodModel, is_trained, save_trained


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--backbone", default="dinov2_large")
    p.add_argument("--img-size", type=int, default=518)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accumulate", type=int, default=2, help="batches per optimizer step (8 x 2 = 16 images)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--diet-weight", type=float, default=0.3)
    p.add_argument("--course-weight", type=float, default=0.2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--hours", type=float, default=None, help="stop starting new epochs after this long")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def autocast_dtype(device: str):
    if not device.startswith("cuda"):
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def aux_loss(logits, labels):
    """Cross-entropy over the images that have a label; zero, but still connected to the graph, if none do."""
    keep = labels != -100
    return F.cross_entropy(logits[keep], labels[keep]) if keep.any() else logits.sum() * 0


@torch.no_grad()
def predict(model, loader, device, dtype):
    model.eval()
    logits, labels = [], []
    for x, y, _, _ in loader:
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            out, _, _ = model(x.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def fit_temperature(logits, labels) -> float:
    """The notebook's temperature scaling: one number fitted by LBFGS on the validation logits."""
    t = nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=80)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / t.clamp(min=1e-3), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.detach().abs())


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf, right = probs.max(1), (probs.argmax(1) == labels).astype(float)
    edges, total = np.linspace(0, 1, n_bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(right[m].mean() - conf[m].mean())
    return float(total)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    import random
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = autocast_dtype(device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    splits = make_splits(find_image_root(args.images))
    classes = splits["classes"]
    meta = dish_metadata(classes, args.metadata)
    print(f"{len(classes)} classes, {', '.join(f'{k} {len(splits[k])}' for k in ('train', 'val', 'test'))}; "
          f"diet and course labels for {sum(m['matched'] is not None for m in meta.values())} classes", flush=True)
    (out / "splits.json").write_text(json.dumps(
        {k: [Path(r["path"]).parent.name + "/" + Path(r["path"]).name for r in v] if k != "classes" else v
         for k, v in splits.items()}))

    def loader(split, train=False):
        ds = FoodImages(splits[split], meta, build_transforms(split, args.img_size, "strong" if train else "basic"))
        return DataLoader(ds, batch_size=args.batch, shuffle=train, drop_last=train, num_workers=args.workers,
                          pin_memory=True, persistent_workers=args.workers > 0)

    train_loader, val_loader, test_loader = loader("train", True), loader("val"), loader("test")
    model = FoodModel(args.backbone, len(classes)).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.2f}M of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, autocast {dtype}", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * (len(train_loader) // args.accumulate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)

    history, best, best_state, since_best = [], -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        t0, total = time.time(), 0.0
        for i, (x, y, y_diet, y_course) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device)
            y_diet, y_course = y_diet.to(device), y_course.to(device)
            x, (ya, yb, lam), y_diet, y_course = mixup_cutmix(x, y, y_diet, y_course)
            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                dish, diet, course = model(x)
                loss = (lam * F.cross_entropy(dish, ya, label_smoothing=0.1)
                        + (1 - lam) * F.cross_entropy(dish, yb, label_smoothing=0.1)
                        + args.diet_weight * aux_loss(diet, y_diet) + args.course_weight * aux_loss(course, y_course))
            scaler.scale(loss / args.accumulate).backward()
            if (i + 1) % args.accumulate == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            total += loss.item()
        logits, labels = predict(model, val_loader, device, dtype)
        val_top1 = float((logits.argmax(1) == labels).float().mean())
        history.append({"epoch": epoch, "train_loss": total / len(train_loader), "val_top1": val_top1,
                        "seconds": time.time() - t0, "lr": sched.get_last_lr()[0]})
        improved = val_top1 > best + 1e-4
        print(f"epoch {epoch:2d}  loss {history[-1]['train_loss']:.3f}  val top-1 {val_top1:.4f}  "
              f"{history[-1]['seconds']:.0f} s{'  best' if improved else ''}", flush=True)
        if improved:
            best, since_best = val_top1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if is_trained(k)}
        else:
            since_best += 1
        (out / "history.json").write_text(json.dumps(history, indent=1))
        if since_best >= args.patience:
            print(f"stopping: no gain for {args.patience} epochs", flush=True)
            break
        if args.hours and (time.time() - start) / 3600 * (epoch + 1) / epoch > args.hours:
            print("stopping: the next epoch would pass the time limit", flush=True)
            break

    model.load_state_dict(best_state, strict=False)
    best_epoch = max(history, key=lambda h: h["val_top1"])["epoch"]
    val_logits, val_labels = predict(model, val_loader, device, dtype)
    temperature = fit_temperature(val_logits, val_labels)
    test_logits, test_labels = predict(model, test_loader, device, dtype)
    probs = F.softmax(test_logits, 1).numpy()
    calibrated = F.softmax(test_logits / temperature, 1).numpy()
    y = test_labels.numpy()
    top5 = test_logits.topk(5, 1).indices.numpy()
    summary = {
        "backbone": args.backbone, "img_size": args.img_size, "epochs_run": len(history), "best_epoch": best_epoch,
        "val_top1": best, "test_top1": float((probs.argmax(1) == y).mean()),
        "test_top5": float((top5 == y[:, None]).any(1).mean()), "test_images": int(len(y)),
        "temperature": temperature, "ece_before": ece(probs, y), "ece_after": ece(calibrated, y),
        "hours": (time.time() - start) / 3600, "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "args": vars(args),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "test_predictions.json").write_text(json.dumps([
        {"image": Path(r["path"]).parent.name + "/" + Path(r["path"]).name, "true": r["class"],
         "top5": [classes[j] for j in top5[i]], "confidence": float(calibrated[i].max())}
        for i, r in enumerate(splits["test"])], indent=0))
    info = {"classes": classes, "backbone": args.backbone, "img_size": args.img_size, "lora_r": 16,
            "temperature": temperature, "val_top1": best, "test_top1": summary["test_top1"],
            "test_top5": summary["test_top5"], "best_epoch": best_epoch}
    save_trained(model, out / f"{args.backbone}_lora.safetensors", info)
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
