#!/usr/bin/env python3
"""Edit one input portrait, producing one image for each target age."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

ROOT = Path(__file__).resolve().parent
DEFAULTS = {
    "ages": [10, 20, 30, 40, 50, 60, 70],
    "prompt": "A portrait of a person",
    "negative_prompt": "monochrome, lowres, bad anatomy, worst quality, low quality, blurry",
    "lora_scale": 1.0, "ip_scale": 0.75, "age_scale": 1.5, "age_text_scale": 1.5,
    "guidance_scale": 2.5, "strength": 0.65, "seed": 2023, "steps": 47,
    "format": "png", "crop_mode": "face", "padding": 75,
    "background_labels": [0, 16, 18], "protect_labels": [],
    "protect_dilation": 0, "mask_border": 0, "mask_blur": 0.0,
}
GENERATION_KEYS = (
    "lora_scale", "ip_scale", "age_scale", "age_text_scale", "guidance_scale",
    "strength", "seed", "steps",
)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, help="Optional JSON parameters; CLI values take precedence")
    p.add_argument("--model-root", type=Path, default=ROOT, help="Folder containing ckpt/ and external_models/")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ages", type=int, nargs="+", help="Default: 10 20 30 40 50 60 70")
    p.add_argument("--prompt")
    p.add_argument("--negative-prompt")
    p.add_argument("--strength", type=float, help="Inpainting denoising strength; default 0.65")
    p.add_argument("--guidance-scale", type=float, help="Classifier-free guidance scale; default 2.5")
    p.add_argument("--ip-scale", type=float, help="Identity conditioning scale; default 0.75")
    p.add_argument("--age-scale", type=float, help="Age-codebook conditioning scale; default 1.5")
    p.add_argument("--seed", type=int, help="Random seed; default 2023")
    p.add_argument("--steps", type=int, help="DDIM steps before strength is applied; default 47")
    p.add_argument("--mask", help="Optional 512x512 mask path, or 'auto' to generate a mask")
    p.add_argument("--crop-mode", choices=["face", "full"], help="Default face crop; full for already prepared inputs")
    args = p.parse_args()
    config = json.loads(args.config.read_text()) if args.config else {}
    for name, default in DEFAULTS.items():
        if getattr(args, name, None) is None:
            setattr(args, name, config.get(name, default))
    if args.mask is not None:
        args.mask = None if args.mask == "auto" else Path(args.mask)
    elif config.get("mask") and config["mask"] != "auto":
        args.mask = args.config.parent / config["mask"]
    return args


def main():
    args = arguments()
    from timemachine.preprocess import prepare
    from timemachine.model import TimeMachine

    image, mask, identity = prepare(args)
    model = TimeMachine(args.model_root, args.device)
    parameters = {key: getattr(args, key) for key in GENERATION_KEYS}
    args.output.mkdir(parents=True, exist_ok=True)
    for age in args.ages:
        result = model.generate(image, mask, identity, age, args.prompt, args.negative_prompt, parameters)
        path = args.output / f"age{age}.{args.format}"
        result.save(path)
        print(path)


if __name__ == "__main__":
    main()
