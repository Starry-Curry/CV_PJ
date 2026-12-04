import csv
import json
import random
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .blur import KERNELS
from .layout import CLASSES, IGNORE, read_pairs, sha256
from .model import UNet
from .scoring import boundary_confusion, confusion, objective, scores


def course_data(root):
    path = root / "pairs.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run python -m groundcover.prepare first.")
    rows = read_pairs(path)
    digest = sha256(path)
    info_path = root / "dataset.json"
    counts = dict(Counter(row.split for row in rows))
    info = {"manifest_sha256": digest, "counts": counts, "dataset": "local manifest"}
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info["manifest_sha256"] != digest or info["counts"] != counts:
            raise ValueError("Manifest changed since preparation; run groundcover.prepare again.")
    return rows, info


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the server driver and installed PyTorch wheel.")
    return torch.device(name)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def loader(dataset, batch_size, workers, device, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=device.type == "cuda")


def run_epoch(model, batches, device, amp, optimizer=None, scaler=None, observe=None, *,
              blur_target_mix=0.0, blur_target_uniform=False, semantic_boundary_weight=0.0):
    training = optimizer is not None
    model.train(training)
    size = len(CLASSES)
    matrix = torch.zeros((size, size), dtype=torch.int64, device=device)
    band = torch.zeros_like(matrix)
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    blur_bank = None
    if blur_target_mix:
        blur_bank = torch.tensor(KERNELS, dtype=torch.float32, device=device)
        if blur_target_uniform:
            blur_bank[1:].fill_(1 / blur_bank[0].numel())
    iterator = tqdm(batches, desc="train" if training else "val", leave=False, disable=None)
    for images, target, ids, *augmentation in iterator:
        if not (target != IGNORE).any():
            continue
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=amp):
                logits, edge_logits = model(images)
            kernel_ids = augmentation[0].to(device, non_blocking=True) if blur_target_mix else None
            loss = objective(logits, edge_logits, target, blur_target_mix=blur_target_mix,
                             kernel_ids=kernel_ids, blur_bank=blur_bank,
                             semantic_boundary_weight=semantic_boundary_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss for IDs {ids}")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        with torch.no_grad():
            pred = logits.argmax(1)
            matrix += confusion(pred, target)
            loss_sum += loss.detach().double() * (target != IGNORE).sum()
            if not training:
                band += boundary_confusion(pred, target)
                if observe is not None:
                    observe(images, target, pred, ids)
    matrix = matrix.cpu()
    if not matrix.sum():
        raise ValueError("Split contains no labeled pixels")
    result = scores(matrix)
    result["loss"] = loss_sum.item() / matrix.sum().item()
    if not training:
        result["boundary_miou"] = scores(band)["miou"]
    return result, matrix.tolist()


def save_checkpoint(path, state):
    temp = path.with_suffix(".pt.tmp")
    torch.save(state, temp)
    temp.replace(path)


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != CLASSES:
        raise ValueError("Checkpoint uses different class IDs")
    model = UNet(**checkpoint["model_args"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def write_history(out, history):
    if history:
        path = out / "history.csv"
        temp = out / "history.csv.tmp"
        with temp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        temp.replace(path)
