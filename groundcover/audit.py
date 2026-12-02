"""Report label coverage and optionally check decoded RGB hashes across source splits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .data import read_pair, select_pairs
from .layout import CLASSES, DEFAULT_DATA, IGNORE, write_json
from .runtime import course_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=Path("outputs/data-audit.json"))
    parser.add_argument("--verify-rgb", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Optional fixed sample per split")
    args = parser.parse_args()
    rows, info = course_data(args.data_dir)
    report = {"source": info, "splits": {}}
    seen = {}
    overlaps = 0
    for split in ("train", "val"):
        selected = select_pairs(rows, split, args.limit)
        counts = np.zeros(256, dtype=np.int64)
        with_class = np.zeros(len(CLASSES), dtype=np.int64)
        for row in tqdm(selected, desc=split, disable=None):
            image, mask = read_pair(args.data_dir, row)
            hist = np.bincount(mask.ravel(), minlength=256)
            counts += hist
            with_class += hist[:len(CLASSES)] > 0
            if args.verify_rgb:
                digest = hashlib.sha256(image.tobytes()).digest()
                if seen.setdefault(digest, split) != split:
                    overlaps += 1
        labeled = counts[:len(CLASSES)].sum()
        report["splits"][split] = {
            "pairs": len(selected), "ignore_pixels": int(counts[IGNORE]),
            "classes": {name: {"pixels": int(counts[i]), "images": int(with_class[i]),
                               "labeled_pixel_fraction": float(counts[i] / max(labeled, 1))}
                        for i, name in enumerate(CLASSES)}}
    if args.verify_rgb:
        report["validation_images_matching_train_rgb"] = overlaps
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(json.dumps(report, indent=2))
    if overlaps:
        raise SystemExit("Decoded RGB overlap detected between train and val; see the audit report.")


if __name__ == "__main__":
    main()
