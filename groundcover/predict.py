"""Predict native-resolution label PNGs with a frozen checkpoint and overlapping tiles."""
import argparse
import json
from itertools import product
from pathlib import Path

import torch
from filelock import FileLock
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm

from .data import image_tensor
from .layout import CLASSES, sha256, write_json
from .runtime import choose_device, load_model


def starts(length, tile, stride):
    last = max(0, length - tile)
    offsets = list(range(0, last + 1, stride))
    if offsets[-1] != last:
        offsets.append(last)
    return offsets


@torch.inference_mode()
def predict_image(model, image, device, tile, overlap, batch_size, amp=False):
    if tile < 16 or not 0 <= overlap < tile or batch_size < 1:
        raise ValueError("Require tile >= 16, 0 <= overlap < tile and positive tile batch size")
    tensor = image_tensor(image)
    height, width = tensor.shape[-2:]
    tensor = F.pad(tensor[None], (0, max(0, 16 - width), 0, max(0, 16 - height)), mode="replicate")[0]
    h, w = tensor.shape[-2:]
    th, tw = min(h, tile), min(w, tile)
    stride = tile - overlap
    positions = list(product(starts(h, th, stride), starts(w, tw, stride)))
    # Positive taper gives every border pixel a vote. The common denominator cancels in argmax.
    wy = torch.hann_window(th, periodic=False).clamp_min(0.05)
    wx = torch.hann_window(tw, periodic=False).clamp_min(0.05)
    weight = wy[:, None] * wx[None, :]
    logits_sum = torch.zeros(len(CLASSES), h, w)
    for offset in range(0, len(positions), batch_size):
        group = positions[offset:offset + batch_size]
        patches = torch.stack([tensor[:, y:y+th, x:x+tw] for y, x in group]).to(device)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits, _ = model(patches)
        for (y, x), patch in zip(group, logits.float().cpu()):
            logits_sum[:, y:y+th, x:x+tw] += patch * weight
    return logits_sum[:, :height, :width].argmax(0).byte().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="Directory containing color images")
    parser.add_argument("--out", type=Path, required=True, help="Directory for class-ID PNGs")
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=2, help="Number of tiles per forward pass")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.images.resolve() == args.out.resolve():
        parser.error("Choose a different directory for predictions")
    formats = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    images = sorted(p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in formats)
    stems = {p.stem for p in images}
    if not images or len(stems) != len(images):
        parser.error("Expected at least one image and unique filename stems")
    device = choose_device(args.device)
    model, _ = load_model(args.checkpoint, device)
    args.out.mkdir(parents=True, exist_ok=True)
    amp = args.amp and device.type == "cuda"
    spec = {"checkpoint_sha256": sha256(args.checkpoint), "tile": args.tile, "overlap": args.overlap,
            "amp": amp, "device": device.type, "batch_size": args.batch_size,
            "images_dir": str(args.images.resolve()),
            "inputs": {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in images}}
    with FileLock(str(args.out / ".predict.lock"), timeout=0):
        record, pending = args.out / "prediction.json", args.out / ".incomplete"
        if record.exists():
            if json.loads(record.read_text(encoding="utf-8")) != spec:
                parser.error("This directory belongs to another prediction run. Choose another --out.")
            if {p.stem for p in args.out.glob("*.png")} - stems:
                parser.error("Unexpected masks in the prediction directory")
        elif any(p.name not in {".predict.lock", ".incomplete", "prediction.json.tmp"} for p in args.out.iterdir()):
            parser.error("Choose an empty prediction directory for the first run")
        pending.touch()
        write_json(record, spec)
        for path in tqdm(images, desc="predict", disable=None):
            dest = args.out / (path.stem + ".png")
            if dest.is_file():
                continue
            with Image.open(path) as source:
                mask = predict_image(model, source.convert("RGB"), device, args.tile, args.overlap,
                                     args.batch_size, amp)
            temp = dest.with_suffix(".png.tmp")
            Image.fromarray(mask).save(temp, format="PNG")
            temp.replace(dest)
        pending.unlink()
    print(f"Saved {len(images)} masks to {args.out}")


if __name__ == "__main__":
    main()
