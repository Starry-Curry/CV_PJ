"""Plot per-epoch logs and compare checkpoints selected by source-validation Dice."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .layout import CLASSES


def curves(folder, rows):
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    panels = [
        ("Objective", ["train_loss", "val_loss"]),
        ("Pixel accuracy", ["train_accuracy", "val_accuracy"]),
        ("Validation overlap", ["val_macro_dice", "val_miou", "val_boundary_miou"]),
        ("Validation Dice by class", ["val_dice_" + name for name in CLASSES]),
    ]
    for ax, (title, columns) in zip(axes.flat, panels):
        for column in columns:
            values = [float(row[column]) if row[column] else float("nan") for row in rows]
            ax.plot(epochs, values, label=column, marker="." if len(rows) < 5 else None)
        ax.set(title=title, xlabel="Epoch")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(folder / "curves.png", dpi=160)
    plt.close(fig)


def write_table(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    comparisons, groups = [], defaultdict(dict)
    for folder in dict.fromkeys(path.resolve() for path in args.runs):
        record = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        with (folder / "history.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            raise ValueError(f"No completed epoch in {folder}")
        curves(folder, rows)
        best = max(rows, key=lambda row: float(row["val_macro_dice"]))
        cfg = record["settings"]
        meta = {"run": folder.name, "experiment": cfg["experiment"], "seed": cfg["seed"],
                "water_crop_prob": cfg.get("water_crop_prob", 0.0),
                "train_count": record["samples"]["train"], "val_count": record["samples"]["val"],
                "manifest": record["source"]["manifest_sha256"], "epochs_completed": len(rows),
                "best_epoch": int(best["epoch"]), "parameters": record["parameters"]}
        comparisons.append({**meta, **{k: v for k, v in best.items() if k.startswith("val_")}})
        shared = {k: v for k, v in cfg.items() if k != "seed"}
        group = (meta["manifest"], len(rows), json.dumps(shared, sort_keys=True))
        if cfg["seed"] in groups[group]:
            raise ValueError(f"Duplicate seed {cfg['seed']} among equivalent runs.")
        groups[group][cfg["seed"]] = float(best["val_macro_dice"])
    summaries = []
    for (manifest, epochs, settings), by_seed in groups.items():
        vals = list(by_seed.values())
        summaries.append({"experiment": json.loads(settings)["experiment"], "seeds": " ".join(map(str, sorted(by_seed))),
                          "macro_dice_mean": statistics.mean(vals),
                          "macro_dice_sample_sd": statistics.stdev(vals) if len(vals) > 1 else "",
                          "manifest": manifest, "epochs_completed": epochs, "settings": settings})
    write_table(args.out / "comparison.csv", comparisons)
    write_table(args.out / "seeds.csv", summaries)
    print(f"Saved curves.png per run and comparison.csv, seeds.csv in {args.out}")


if __name__ == "__main__":
    main()
