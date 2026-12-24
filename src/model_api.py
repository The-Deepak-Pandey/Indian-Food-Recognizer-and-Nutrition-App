"""Inference for the web app: the dish classifier plus the nutrition and allergen table.

Settings, all optional, as environment variables:
    DP_MODEL_CKPT       the model: the 12 MB .safetensors file written by train.py (default
                        models/dinov2_large_lora.safetensors), or a full .pt checkpoint from dp_final.ipynb
    DP_NUTRITION_DB     the nutrition table (default data/nutrition/nutrition_db.json)
    DP_DEVICE           'cuda', 'cuda:0', 'cpu', ... (default: a GPU with 3 GB free, otherwise the CPU)
    DP_T_VAL            softmax temperature (default: the one fitted on the validation images and saved with the model)
    DP_OOD_THRESHOLD    below this top probability the photo is reported as possibly not Indian food (default 0.30)
"""
from __future__ import annotations

import io
import json
import os
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from food_model import load_model, read_info

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = PROJECT_ROOT / "models" / "dinov2_large_lora.safetensors"
DEFAULT_NUTRITION = PROJECT_ROOT / "data" / "nutrition" / "nutrition_db.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def checkpoint_path() -> Path:
    return Path(os.environ.get("DP_MODEL_CKPT", DEFAULT_CKPT))


def model_summary() -> dict[str, Any]:
    """The model file's saved information (accuracy and so on) without loading the model; {} if unavailable."""
    path = checkpoint_path()
    try:
        return read_info(path) if path.suffix == ".safetensors" and path.exists() else {}
    except Exception:
        return {}


def _eval_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _pretty_class(name: str) -> str:
    return name.replace("_", " ").title()


class DishRecognizer:
    """Wraps the trained model and the nutrition table. Construct once, call predict() per request."""

    def __init__(self, ckpt_path: str | Path | None = None, nutrition_path: str | Path | None = None,
                 device: str | None = None, t_val: float | None = None, ood_threshold: float | None = None,
                 model: torch.nn.Module | None = None, info: dict[str, Any] | None = None):
        self.ckpt_path = Path(ckpt_path) if ckpt_path else checkpoint_path()
        self.nutrition_path = Path(nutrition_path or os.environ.get("DP_NUTRITION_DB", DEFAULT_NUTRITION))
        self.device = device or os.environ.get("DP_DEVICE") or self._pick_device()
        self.ood_threshold = float(ood_threshold if ood_threshold is not None
                                   else os.environ.get("DP_OOD_THRESHOLD", 0.30))
        if not self.nutrition_path.exists():
            raise FileNotFoundError(f"Nutrition table not found at {self.nutrition_path}. "
                                    "Run scripts/build_nutrition_db.py or set DP_NUTRITION_DB.")
        if model is None:  # `model` and `info` let tests pass in a small model
            if not self.ckpt_path.exists():
                raise FileNotFoundError(f"Model not found at {self.ckpt_path}. Set DP_MODEL_CKPT to a file written "
                                        "by src/train.py or to a checkpoint saved by dp_final.ipynb.")
            model, info = load_model(self.ckpt_path, self.device)
        self.model, self.info = model.to(self.device).eval(), dict(info or {})
        self.classes: list[str] = self.info["classes"]
        self.backbone: str = self.info.get("backbone", "dinov2_large")
        self.img_size: int = int(self.info.get("img_size", 518))
        self.val_top1: float = float(self.info.get("val_top1", 0.0))
        self.test_top1: float | None = self.info.get("test_top1")
        self.t_val = float(t_val if t_val is not None else os.environ.get("DP_T_VAL", self.info.get("temperature", 1.0)))
        self.transform = _eval_transform(self.img_size)
        self.nutrition_db: dict[str, dict[str, Any]] = json.loads(self.nutrition_path.read_text(encoding="utf-8"))

    @staticmethod
    def _pick_device(min_free_gb: float = 3.0) -> str:
        """A GPU with at least `min_free_gb` free, else the CPU. DINOv2-L at 518 px needs about 3 GB."""
        if not torch.cuda.is_available():
            return "cpu"
        for i in range(torch.cuda.device_count()):
            try:
                free, _ = torch.cuda.mem_get_info(i)
                if free / 1e9 >= min_free_gb:
                    return f"cuda:{i}"
            except Exception:
                continue
        return "cpu"

    def _autocast(self):
        if not self.device.startswith("cuda"):
            return torch.autocast("cpu", enabled=False)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        return torch.autocast("cuda", dtype=dtype)

    @torch.no_grad()
    def predict(self, image: Image.Image | bytes | str | Path, k: int = 5) -> dict[str, Any]:
        """Top-k dishes with calibrated probabilities, plus nutrition and allergens for the top one.

        Raises PIL.UnidentifiedImageError if the file is not an image.
        """
        if isinstance(image, (bytes, bytearray)):
            img = Image.open(io.BytesIO(image)).convert("RGB")
        elif isinstance(image, (str, Path)):
            img = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            img = image.convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(image)!r}")

        x = self.transform(img).unsqueeze(0).to(self.device)
        with self._autocast():
            logits, _, _ = self.model(x)
        probs = F.softmax(logits.float() / self.t_val, dim=1)[0].cpu()
        top_p, top_i = probs.topk(min(k, len(self.classes)))
        top = [{"class": self.classes[i], "label": _pretty_class(self.classes[i]), "confidence": float(p)}
               for p, i in zip(top_p.tolist(), top_i.tolist())]
        msp = top[0]["confidence"]
        result: dict[str, Any] = {"predictions": top, "top": top[0], "msp": msp, "is_ood": msp < self.ood_threshold,
                                  "model_val_top1": self.val_top1, "temperature": self.t_val}
        if result["is_ood"]:
            result.update(message="Low confidence: the photo may not be one of the 80 Indian dishes.",
                          nutrition=None, allergens=None)
            return result

        entry = self.nutrition_db.get(top[0]["class"]) or {}
        result["nutrition"] = self._format_nutrition(entry)
        result["allergens"] = self._format_allergens(entry.get("allergens") or {})
        result["meta"] = {"diet": entry.get("diet", "unknown"), "course": entry.get("course", "unknown"),
                          "region": entry.get("region", "unknown"), "provenance": entry.get("provenance", {})}
        return result

    @staticmethod
    def _format_nutrition(entry: dict[str, Any]) -> dict[str, Any]:
        keys = [("kcal", "Calories", "kcal"), ("carb", "Carbs", "g"), ("protein", "Protein", "g"), ("fat", "Fat", "g")]
        out: dict[str, Any] = {}
        for key, label, unit in keys:
            v = entry.get(key)
            if isinstance(v, dict):
                out[key] = {"label": label, "unit": unit, "point": round(float(v.get("point", 0)), 1),
                            "low": round(float(v.get("low", 0)), 1), "high": round(float(v.get("high", 0)), 1)}
        return out

    @staticmethod
    def _format_allergens(entry: dict[str, Any]) -> list[dict[str, str]]:
        legend = {"red": "Contains allergen (high risk)", "yellow": "May contain / uncertain",
                  "green": "Safe / not present"}
        out = []
        for key, label in [("peanuts", "Peanuts"), ("dairy", "Dairy"), ("gluten", "Gluten")]:
            code = entry.get(key) if entry.get(key) in legend else "unknown"
            out.append({"key": key, "label": label, "code": code, "description": legend.get(code, "Unknown")})
        return out


_singleton: DishRecognizer | None = None
_lock = threading.Lock()


def get_recognizer() -> DishRecognizer:
    """Builds the recognizer once per process; Flask serves requests on several threads."""
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = DishRecognizer()
    return _singleton
