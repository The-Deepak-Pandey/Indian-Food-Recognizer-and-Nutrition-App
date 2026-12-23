"""Data for training: the split, the diet and course labels, and the image transforms of dp_final.ipynb."""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def find_image_root(folder: str | Path) -> Path:
    """The folder with one sub-folder per dish, found anywhere below `folder`."""
    candidates = [p for p in [Path(folder), *Path(folder).rglob("*")]
                  if p.is_dir() and sum(s.is_dir() for s in p.iterdir()) >= 50]
    if not candidates:
        raise FileNotFoundError(f"No folder with 50 or more class folders under {folder}")
    return max(candidates, key=lambda p: sum(s.is_dir() for s in p.iterdir()))


def make_splits(image_root: str | Path, seed: int = 42) -> dict:
    """80/10/10 per class, exactly as in the notebook, so the test images are the same ones."""
    root = Path(image_root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    splits = {"classes": classes, "train": [], "val": [], "test": []}
    for label, c in enumerate(classes):
        files = sorted(list((root / c).glob("*.[jJ][pP][gG]")) + list((root / c).glob("*.[pP][nN][gG]")))
        random.Random(seed).shuffle(files)
        n_train, n_val = int(0.8 * len(files)), int(0.1 * len(files))
        for i, path in enumerate(files):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            splits[split].append({"path": str(path), "class": c, "label": label})
    return splits


def build_transforms(split: str, img_size: int = 518, profile: str = "strong"):
    if split == "train":
        ops = [transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip()]
        if profile == "strong":
            ops.append(transforms.RandAugment(num_ops=2, magnitude=9))
        ops += [transforms.ColorJitter(0.3, 0.3, 0.3, 0.1), transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        if profile == "strong":
            ops.append(transforms.RandomErasing(p=0.25))
        return transforms.Compose(ops)
    return transforms.Compose([transforms.Resize(int(img_size * 1.14)), transforms.CenterCrop(img_size),
                               transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class FoodImages(Dataset):
    def __init__(self, records: list[dict], metadata: dict[str, dict], transform):
        self.records, self.metadata, self.transform = records, metadata, transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        m = self.metadata.get(r["class"], {})
        return (self.transform(Image.open(r["path"]).convert("RGB")), r["label"], m.get("diet", -100),
                m.get("course", -100))


def mixup_cutmix(x, y_dish, y_diet, y_course, alpha_mix=0.2, alpha_cut=1.0, prob=0.5):
    """MixUp or CutMix on half the batches. Diet and course labels are dropped for mixed batches."""
    if random.random() > prob:
        return x, (y_dish, y_dish, 1.0), y_diet, y_course
    perm = torch.randperm(x.size(0), device=x.device)
    if random.random() < 0.5:
        lam = float(np.random.beta(alpha_mix, alpha_mix))
        x = lam * x + (1 - lam) * x[perm]
    else:
        lam = float(np.random.beta(alpha_cut, alpha_cut))
        H, W = x.shape[2:]
        cut_h, cut_w = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
        cy, cx = np.random.randint(H), np.random.randint(W)
        y1, y2 = max(0, cy - cut_h // 2), min(H, cy + cut_h // 2)
        x1, x2 = max(0, cx - cut_w // 2), min(W, cx + cut_w // 2)
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1 - ((y2 - y1) * (x2 - x1) / float(H * W))
    return x, (y_dish, y_dish[perm], lam), torch.full_like(y_diet, -100), torch.full_like(y_course, -100)
