"""Train or resume a scratch U-Net on the course's train/val split."""
import argparse
import json
import math
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import torch
from filelock import FileLock

from .data import CourseTiles
from .layout import CLASSES, DEFAULT_DATA, write_json
from .model import EXPERIMENTS, UNet
from .runtime import (choose_device, course_data, loader, run_epoch, save_checkpoint,
                      seed_all, write_history)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "train.json"


def parse_args():
    defaults = json.loads(CONFIG.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON overrides of configs/train.json")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--resume", action="store_true", help="Continue last.pt in the same run")
    for key, value in defaults.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction)
        elif key == "experiment":
            parser.add_argument(flag, choices=EXPERIMENTS)
        else:
            parser.add_argument(flag, type=type(value))
    args = parser.parse_args()
    custom = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if custom.keys() - defaults.keys():
        parser.error(f"Unknown configuration keys: {custom.keys() - defaults.keys()}")
    custom.update({key: getattr(args, key) for key in defaults if getattr(args, key) is not None})
    cfg = {**defaults, **custom}
    out = args.out or Path(f"runs/{cfg['experiment']}-s{cfg['seed']}")
    root = args.data_dir or DEFAULT_DATA
    if args.resume:
        previous = json.loads((out / "config.json").read_text(encoding="utf-8"))
        cfg = {**previous["settings"], **custom}
        root = args.data_dir or Path(previous["data_dir"])
        if cfg != previous["settings"]:
            parser.error("A resumed run must use its saved settings; start a new run for changes.")
    if (cfg["experiment"] not in EXPERIMENTS or cfg["epochs"] < 1 or cfg["batch_size"] < 1
            or not 16 <= cfg["crop"] <= 512 or cfg["width"] < 8 or cfg["width"] % 8
            or min(cfg["workers"], cfg["limit_train"], cfg["limit_val"], cfg["seed"]) < 0
            or cfg["lr"] <= 0 or cfg["weight_decay"] < 0
            or not 0 <= cfg.get("water_crop_prob", 0) <= 1
            or not 0 <= cfg.get("blur_prob", 0) <= 1
            or not 0 <= cfg.get("blur_target_mix", 0) <= 1
            or not 0 <= cfg.get("semantic_boundary_weight", 0) < math.inf):
        parser.error("Invalid training settings; see configs/train.json")
    if cfg.get("blur_target_mix", 0) and not cfg.get("blur_prob", 0):
        parser.error("--blur-target-mix requires a positive --blur-prob")
    if cfg.get("blur_target_uniform", False) and not cfg.get("blur_target_mix", 0):
        parser.error("--blur-target-uniform requires a positive --blur-target-mix")
    return cfg, root, out, choose_device(args.device), args.resume


def learning_rate(base, epoch, epochs):
    warmup = min(3, epochs // 5)
    if epoch <= warmup:
        return base * epoch / warmup
    progress = (epoch - warmup - 1) / max(epochs - warmup - 1, 1)
    return base * (0.02 + 0.98 * (1 + math.cos(math.pi * progress)) / 2)


def environment(device):
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                          text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git_sha = None
    return {"python": platform.python_version(), "platform": platform.platform(), "git": git_sha,
            "packages": {k: version(k) for k in ("torch", "numpy", "Pillow", "huggingface_hub")},
            "cuda_runtime": torch.version.cuda, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def fit(cfg, root, out, device, resume):
    rows, source = course_data(root)
    train = CourseTiles(root, rows, "train", crop=cfg["crop"], limit=cfg["limit_train"],
                        water_crop_prob=cfg.get("water_crop_prob", 0.0), blur_prob=cfg.get("blur_prob", 0.0))
    val = CourseTiles(root, rows, "val", limit=cfg["limit_val"])
    if cfg["experiment"] in ("style", "full") and min(cfg["batch_size"], len(train)) < 2:
        raise ValueError("MixStyle needs at least two training examples in a batch.")
    train_loader = loader(train, cfg["batch_size"], cfg["workers"], device, shuffle=True)
    val_loader = loader(val, cfg["batch_size"], cfg["workers"], device)
    seed_all(cfg["seed"])
    amp = cfg["amp"] and device.type == "cuda"
    model_args = {"experiment": cfg["experiment"], "width": cfg["width"]}
    model = UNet(**model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    config_path, last = out / "config.json", out / "last.pt"
    history, best, best_epoch = [], -1.0, 0
    if resume:
        original = json.loads(config_path.read_text(encoding="utf-8"))
        if original["source"]["manifest_sha256"] != source["manifest_sha256"]:
            raise ValueError("The original run used a different data manifest")
        if last.exists():
            state = torch.load(last, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if amp and state["scaler"]:
                scaler.load_state_dict(state["scaler"])
            history, best, best_epoch = state["history"], state["best_score"], state["best_epoch"]
            if best_epoch == state["epoch"]:
                save_checkpoint(out / "best.pt", {k: state[k] for k in
                                ("model", "model_args", "classes", "epoch", "best_score", "manifest_sha256")})
            del state
            write_history(out, history)
    else:
        if config_path.exists() or last.exists() or (out / "best.pt").exists():
            raise FileExistsError(f"Run exists in {out}. Choose another --out or pass --resume.")
        record = {"settings": cfg, "data_dir": str(root.resolve()), "source": source,
                  "samples": {"train": len(train), "val": len(val)}, "classes": CLASSES,
                  "selection": "val_macro_dice", "initialization": "random",
                  "parameters": sum(p.numel() for p in model.parameters()), "environment": environment(device)}
        write_json(config_path, record)
    print(f"{out} | {device} | train={len(train)} val={len(val)} | epoch {len(history)}/{cfg['epochs']}",
          flush=True)
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        seed_all(cfg["seed"] + epoch)
        started = time.monotonic()
        lr = learning_rate(cfg["lr"], epoch, cfg["epochs"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        tr, _ = run_epoch(model, train_loader, device, amp, optimizer, scaler,
                          blur_target_mix=cfg.get("blur_target_mix", 0.0),
                          blur_target_uniform=cfg.get("blur_target_uniform", False),
                          semantic_boundary_weight=cfg.get("semantic_boundary_weight", 0.0))
        va, _ = run_epoch(model, val_loader, device, amp)
        row = {"epoch": epoch, "lr": lr, "seconds": time.monotonic() - started,
               **{"train_" + k: v for k, v in tr.items()}, **{"val_" + k: v for k, v in va.items()}}
        history.append(row)
        improved = va["macro_dice"] > best
        if improved:
            best, best_epoch = va["macro_dice"], epoch
        weights = {"model": model.state_dict(), "model_args": model_args, "classes": list(CLASSES),
                   "epoch": epoch, "best_score": best, "manifest_sha256": source["manifest_sha256"]}
        save_checkpoint(last, {**weights, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                               "history": history, "best_epoch": best_epoch})
        if improved:
            save_checkpoint(out / "best.pt", weights)
        write_history(out, history)
        print(f"epoch={epoch} train_loss={tr['loss']:.4f} val_loss={va['loss']:.4f} "
              f"val_dice={va['macro_dice']:.4f} val_mIoU={va['miou']:.4f} best_epoch={best_epoch}",
              flush=True)
    print(f"Best validation Dice {best:.4f} at epoch {best_epoch}. Checkpoint: {out / 'best.pt'}")


def main():
    cfg, root, out, device, resume = parse_args()
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / ".train.lock"), timeout=0):
        fit(cfg, root, out, device, resume)


if __name__ == "__main__":
    main()
