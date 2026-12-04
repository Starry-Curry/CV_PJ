"""Ignore-aware objectives and pixel-pooled segmentation scores."""
import torch
from torch.nn import functional as F

from .blur import blur_targets
from .layout import CLASSES, IGNORE

N = len(CLASSES)


def boundaries(target):
    """Label both sides of four-neighbor transitions. Exclude void neighborhoods."""
    valid = target != IGNORE
    edge = torch.zeros_like(valid)
    dx = (target[:, :, 1:] != target[:, :, :-1]) & valid[:, :, 1:] & valid[:, :, :-1]
    dy = (target[:, 1:, :] != target[:, :-1, :]) & valid[:, 1:, :] & valid[:, :-1, :]
    edge[:, :, 1:] |= dx
    edge[:, :, :-1] |= dx
    edge[:, 1:, :] |= dy
    edge[:, :-1, :] |= dy
    safe = F.max_pool2d((~valid).float().unsqueeze(1), 3, 1, 1).squeeze(1) == 0
    return edge & safe, safe


def semantic_boundary_loss(logits, target, valid):
    """Require the correct side's class to beat the other side on both pixels."""
    safe_target = target.masked_fill(~valid, 0).unsqueeze(1)
    total = logits.new_zeros(())
    count = logits.new_zeros(())
    for axis in (-2, -1):
        length = target.shape[axis] - 1
        left, right = (safe_target.narrow(axis, offset, length) for offset in (0, 1))
        first, second = (logits.narrow(axis, offset, length) for offset in (0, 1))
        common = valid.narrow(axis, 0, length) & valid.narrow(axis, 1, length)
        transition = common & (left != right).squeeze(1)
        first_loss = F.softplus(first.gather(1, right) - first.gather(1, left)).squeeze(1)
        second_loss = F.softplus(second.gather(1, left) - second.gather(1, right)).squeeze(1)
        total = total + ((first_loss + second_loss) * transition).sum()
        count = count + transition.sum()
    return total / (2 * count.clamp_min(1))


def objective(logits, edge_logits, target, *, blur_target_mix=0.0, kernel_ids=None, blur_bank=None,
              semantic_boundary_weight=0.0):
    valid = target != IGNORE
    logits = logits.float()
    labels = F.one_hot(target.masked_fill(~valid, 0), N).permute(0, 3, 1, 2)
    labels = labels * valid.unsqueeze(1)
    total_valid = valid.sum().clamp_min(1)
    if blur_target_mix:
        hard = labels.float()
        spread = blur_targets(hard, kernel_ids, blur_bank)
        supervision = hard.lerp(spread, blur_target_mix)
        ce = -(logits.log_softmax(dim=1) * supervision * valid.unsqueeze(1)).sum() / total_valid
    else:
        ce = F.cross_entropy(logits, target, ignore_index=IGNORE, reduction="sum") / total_valid
    probs = logits.softmax(dim=1) * valid.unsqueeze(1)
    dims = (0, 2, 3)
    truth = labels.sum(dims)
    dice = (2 * (probs * labels).sum(dims) + 1) / (probs.sum(dims) + truth + 1)
    present = truth > 0
    dice_loss = ((1 - dice) * present).sum() / present.sum().clamp_min(1)
    loss = ce + 0.5 * dice_loss
    if edge_logits is not None:
        edge, safe = boundaries(target)
        positives = edge.sum()
        pos_weight = ((safe.sum() - positives) / positives.clamp_min(1)).clamp(1, 15)
        bce = F.binary_cross_entropy_with_logits(edge_logits.float(), edge.float(),
                                                 pos_weight=pos_weight, reduction="none")
        loss = loss + 0.2 * (bce * safe).sum() / safe.sum().clamp_min(1)
    if semantic_boundary_weight:
        loss = loss + semantic_boundary_weight * semantic_boundary_loss(logits, target, valid)
    return loss


def confusion(pred, target, include=None):
    valid = target != IGNORE
    if include is not None:
        valid = valid & include
    indices = N * target[valid].long() + pred[valid].long()
    return torch.bincount(indices, minlength=N*N).reshape(N, N)


def boundary_confusion(pred, target):
    edge, safe = boundaries(target)
    band = F.max_pool2d(edge.float().unsqueeze(1), 3, 1, 1).squeeze(1) > 0
    return confusion(pred, target, band & safe)


def scores(matrix):
    matrix = matrix.detach().cpu().double()
    hits = matrix.diag()
    mass = matrix.sum(0) + matrix.sum(1)
    present = mass > 0
    union = mass - hits
    dice, iou = 2 * hits / mass.clamp_min(1), hits / union.clamp_min(1)
    values = {
        "macro_dice": dice[present].mean().item() if present.any() else None,
        "miou": iou[present].mean().item() if present.any() else None,
        "accuracy": (hits.sum() / matrix.sum()).item() if matrix.sum() else None,
    }
    for i, name in enumerate(CLASSES):
        values["dice_" + name] = dice[i].item() if present[i] else None
        values["iou_" + name] = iou[i].item() if present[i] else None
    return values
