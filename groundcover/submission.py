"""Export the public Ground Cover Challenge's official four-row, column-major RLE CSV."""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .layout import CLASSES

COLUMNS = ("id", "class", "predicted")


def encode(binary):
    """One-based start and length for each run, scanning down columns first."""
    pixels = np.asarray(binary, dtype=np.uint8).ravel(order="F")
    padded = np.pad(pixels, (1, 1))
    changes = np.flatnonzero(padded[:-1] != padded[1:])
    if not len(changes):
        return " "
    pairs = np.column_stack((changes[::2] + 1, changes[1::2] - changes[::2]))
    return " ".join(map(str, pairs.ravel()))


def export(masks, output, template=None):
    if (masks / ".incomplete").exists():
        raise ValueError("Prediction run is incomplete")
    paths = {path.stem: path for path in sorted(masks.glob("*.png"))}
    if not paths:
        raise ValueError(f"No mask PNGs in {masks}")
    record = masks / "prediction.json"
    if record.is_file():
        inputs = json.loads(record.read_text(encoding="utf-8"))["inputs"]
        if set(paths) != {Path(name).stem for name in inputs}:
            raise ValueError("Prediction PNGs do not cover the original image list")
    expected = {f"{stem}_{cls}": (stem, cls) for stem in paths for cls in range(len(CLASSES))}
    order = list(expected)
    if template:
        if template.resolve() == output.resolve():
            raise ValueError("Output would overwrite the example submission")
        # Fragmented masks can exceed the standard csv reader limit.
        csv.field_size_limit(2**31 - 1)
        with template.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if tuple(reader.fieldnames or ()) != COLUMNS:
                raise ValueError(f"Expected template columns {COLUMNS}")
            order = []
            for row in reader:
                key = row["id"]
                if key not in expected or row["class"].strip() != str(expected[key][1]):
                    raise ValueError(f"Template ID or class has no matching prediction: {key}")
                order.append(key)
        if len(order) != len(expected) or set(order) != set(expected):
            raise ValueError("Template contains duplicates, missing IDs, or an incomplete class set")

    @lru_cache(maxsize=4)
    def read(stem):
        with Image.open(paths[stem]) as source:
            mask = np.array(source)
        if mask.dtype != np.uint8 or mask.ndim != 2 or mask.max() >= len(CLASSES):
            raise ValueError(f"{stem}: expected a uint8 mask with IDs 0..3")
        return mask

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for key in order:
            stem, cls = expected[key]
            writer.writerow((key, cls, encode(read(stem) == cls)))
    temp.replace(output)
    return len(order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/submission.csv"))
    parser.add_argument("--template", type=Path, help="Optional official CSV to validate IDs and match row order")
    args = parser.parse_args()
    count = export(args.masks, args.out, args.template)
    print(f"Wrote {count} rows to {args.out}")


if __name__ == "__main__":
    main()
