"""Turns a full checkpoint saved by dp_final.ipynb (1.2 GB) into the 12 MB file the app loads.

    python scripts/export_checkpoint.py models/dinov2_large_best.pt models/dinov2_large_lora.safetensors \
        --temperature 0.738 --test-top1 0.87

The full checkpoint holds DINOv2's frozen weights as well; the new file keeps only the trained ones (LoRA, pooling
and heads) and takes DINOv2 from Hugging Face instead. The notebook stored no temperature in the checkpoint, so pass
the one it printed (results/summary.json has 0.738 for the original model).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from food_model import load_model, save_trained  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--test-top1", type=float, default=None)
    args = p.parse_args()
    model, info = load_model(args.checkpoint)
    info.update(temperature=args.temperature, lora_r=16)
    if args.test_top1 is not None:
        info["test_top1"] = args.test_top1
    save_trained(model, args.out, info)
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB)")
