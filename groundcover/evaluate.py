"""Measure clean, fixed appearance shifts and boundary-band quality on source validation."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import CourseTiles, VIEWS
from .layout import CLASSES, DEFAULT_DATA, IGNORE, write_json
from .runtime import choose_device, course_data, load_model, loader, run_epoch
from .scoring import confusion, scores

PALETTE = np.zeros((256, 3), dtype=np.uint8)
PALETTE[[0, 1, 2, 3, IGNORE]] = [(138, 138, 138), (222, 99, 57), (53, 126, 199),
                                    (62, 157, 80), (204, 90, 182)]


def save_example(path, image, truth, pred):
    rgb = ((image.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    truth, pred = truth.cpu().numpy(), pred.cpu().numpy()
    errors = rgb // 3
    errors[(truth != pred) & (truth != IGNORE)] = (255, 210, 55)
    errors[truth == IGNORE] = PALETTE[IGNORE]
    panel = np.concatenate((rgb, PALETTE[truth], PALETTE[pred], errors), axis=1)
    Image.fromarray(panel).save(path)


def evaluate(args):
    device = choose_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    rows, source = course_data(args.data_dir)
    out = args.out or args.checkpoint.parent / "evaluation"
    for view in args.views:
        dataset = CourseTiles(args.data_dir, rows, "val", view=view, limit=args.limit)
        gallery = {dataset.rows[i].id for i in np.linspace(
            0, len(dataset) - 1, min(len(dataset), args.examples), dtype=int)}
        folder = out / view
        folder.mkdir(parents=True, exist_ok=True)
        archive_counts = defaultdict(lambda: torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.long))

        def observe(images, truth, pred, ids):
            by_archive = defaultdict(list)
            for i, tile_id in enumerate(ids):
                by_archive[tile_id.split("/")[0]].append(i)
                if tile_id in gallery:
                    save_example(folder / (tile_id.replace("/", "__") + ".png"), images[i], truth[i], pred[i])
            for archive, indices in by_archive.items():
                archive_counts[archive] += confusion(pred[indices], truth[indices]).cpu()

        batches = loader(dataset, args.batch_size, args.workers, device)
        result, matrix = run_epoch(model, batches, device, args.amp and device.type == "cuda", observe=observe)
        report = {"view": view, "source": source, "samples": len(dataset), "epoch": checkpoint["epoch"],
                  "checkpoint": str(args.checkpoint), "model_args": checkpoint["model_args"],
                  "classes": CLASSES, "scores": result, "confusion_true_by_pred": matrix,
                  "by_source_archive": {k: scores(v) for k, v in archive_counts.items()}}
        write_json(folder / "metrics.json", report)
        print(f"{view}: Dice={result['macro_dice']:.4f} mIoU={result['miou']:.4f} -> {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--views", choices=VIEWS, nargs="+", default=["clean"])
    parser.add_argument("--examples", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if min(args.examples, args.workers, args.limit) < 0 or args.batch_size < 1:
        parser.error("Invalid sample or batch settings")
    evaluate(args)


if __name__ == "__main__":
    main()
