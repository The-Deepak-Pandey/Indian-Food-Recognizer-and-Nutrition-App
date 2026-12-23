"""The dish classifier from dp_final.ipynb: DINOv2 with LoRA, attentive pooling and three heads.

Only about 6 million of the 310 million weights are trained: the LoRA matrices, the pooling layer and the heads.
`save_trained` writes just those, so a model file is about 12 MB instead of 1.2 GB. The frozen DINOv2 weights
are downloaded from Hugging Face when the model is built.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

BACKBONES = {"dinov2_large": "facebook/dinov2-large", "dinov2_base": "facebook/dinov2-base"}

# Transformers 5 renamed DINOv2's attention layers. Files are saved with the new names and translated on loading,
# so a model trained with either version loads in either.
_RENAMED = [(".attention.attention.query.", ".attention.q_proj."), (".attention.attention.key.", ".attention.k_proj."),
            (".attention.attention.value.", ".attention.v_proj."), (".attention.output.dense.", ".attention.o_proj.")]


def canonical(name: str) -> str:
    for old, new in _RENAMED:
        name = name.replace(old, new)
    return name


def _match_names(state: dict[str, torch.Tensor], model: nn.Module) -> dict[str, torch.Tensor]:
    """Renames the keys of `state` to the names this version of transformers gives the same weights."""
    current = {canonical(k): k for k in model.state_dict()}
    return {current.get(canonical(k), k): v for k, v in state.items()}


class AttentivePool(nn.Module):
    """One learned query attends over the patch tokens."""

    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads=heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        q = self.q.expand(tokens.size(0), -1, -1)
        out, _ = self.attn(q, tokens, tokens)
        return self.norm(out.squeeze(1))


class MultiTaskHead(nn.Module):
    def __init__(self, dim: int, n_dish: int, n_diet: int = 3, n_course: int = 4, dropout: float = 0.2):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.dish = nn.Linear(dim, n_dish)
        self.diet = nn.Linear(dim, n_diet)
        self.course = nn.Linear(dim, n_course)

    def forward(self, feat: torch.Tensor):
        feat = self.drop(feat)
        return self.dish(feat), self.diet(feat), self.course(feat)


class FoodModel(nn.Module):
    """DINOv2 (frozen) + LoRA on the query and value projections + AttentivePool + MultiTaskHead.

    pretrained=True downloads the DINOv2 weights. pretrained=False builds the same network with random weights,
    for loading a full checkpoint. `config` builds a backbone from a transformers config instead (used in tests).
    """

    def __init__(self, backbone: str = "dinov2_large", n_dish: int = 80, lora_r: int = 16,
                 pretrained: bool = True, config: Any = None):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoConfig, AutoModel

        self.backbone_name = backbone
        if config is not None:
            base = AutoModel.from_config(config)
        elif pretrained:
            base = AutoModel.from_pretrained(BACKBONES[backbone])
        else:
            base = AutoModel.from_config(AutoConfig.from_pretrained(BACKBONES[backbone]))
        for p in base.parameters():
            p.requires_grad = False
        layers = {name.rsplit(".", 1)[-1] for name, _ in base.named_modules()}
        targets = ["q_proj", "v_proj"] if "q_proj" in layers else ["query", "value"]  # transformers 5, or 4
        lora = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, target_modules=targets, bias="none")
        self.backbone = get_peft_model(base, lora)
        dim = base.config.hidden_size
        self.pool = AttentivePool(dim)
        self.head = MultiTaskHead(dim, n_dish)

    def forward(self, x: torch.Tensor):
        tokens = self.backbone(pixel_values=x).last_hidden_state[:, 1:, :]  # patch tokens, without CLS
        return self.head(self.pool(tokens))


def is_trained(name: str) -> bool:
    """True for the weights that training changes; the rest are DINOv2's own."""
    return "lora_" in name or name.startswith(("pool.", "head."))


def save_trained(model: FoodModel, path: str | Path, info: dict[str, Any]) -> None:
    """Writes the trained weights in half precision, with `info` (classes, temperature, ...) in the header."""
    from safetensors.torch import save_file

    state = {canonical(k): v.detach().to("cpu", torch.float16).contiguous() for k, v in model.state_dict().items()
             if is_trained(k)}
    save_file(state, str(path), metadata={"food_model": json.dumps(info)})


def read_info(path: str | Path) -> dict[str, Any]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        return json.loads(f.metadata()["food_model"])


def load_model(path: str | Path, device: str = "cpu", config: Any = None) -> tuple[FoodModel, dict[str, Any]]:
    """Builds the model from a file written by `save_trained`, or from a full checkpoint saved by dp_final.ipynb.

    Returns the model in eval mode and the file's information: classes, img_size, temperature and so on.
    """
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        info = read_info(path)
        model = FoodModel(info["backbone"], len(info["classes"]), info.get("lora_r", 16), config=config)
        state = _match_names({k: v.float() for k, v in load_file(str(path)).items()}, model)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or any(is_trained(k) for k in missing):
            raise ValueError(f"{path} does not match the model: unexpected {unexpected[:3]}, "
                             f"missing {[k for k in missing if is_trained(k)][:3]}")
    else:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        info = {"classes": ckpt["classes"], "backbone": ckpt.get("backbone", "dinov2_large"),
                "img_size": int(ckpt.get("img_size", 518)), "val_top1": float(ckpt.get("val_top1", 0.0)),
                "temperature": 1.0}
        if not info["backbone"].startswith("dinov2"):
            raise ValueError(f"Only DINOv2 checkpoints are supported, not {info['backbone']!r}")
        model = FoodModel(info["backbone"], len(info["classes"]), pretrained=False, config=config)
        model.load_state_dict(_match_names(ckpt["model"], model))  # the full checkpoint holds DINOv2's weights too
    return model.to(device).eval(), info
