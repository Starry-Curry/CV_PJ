"""Discrete RGB blur kernels and their corresponding class distributions."""
import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.nn import functional as F

KERNEL_SIZE = 5
RADIUS = KERNEL_SIZE // 2


def _kernels():
    y, x = np.mgrid[-RADIUS:RADIUS + 1, -RADIUS:RADIUS + 1]
    identity = (x == 0) & (y == 0)
    gaussians = [np.exp(-(x**2 + y**2) / (2 * sigma**2)) for sigma in (0.65, 1.10)]
    motion = [y == 0, x == 0, x == y, x == -y]
    return np.stack([kernel / kernel.sum() for kernel in [identity, *gaussians, *motion]])


KERNELS = _kernels()
RGB_FILTERS = tuple(ImageFilter.Kernel((KERNEL_SIZE, KERNEL_SIZE), kernel[::-1].ravel(), scale=1)
                    for kernel in KERNELS[1:])


def augment_blur(image, probability, rng):
    if rng.random() >= probability:
        return image, 0
    index = rng.randrange(len(RGB_FILTERS))
    return image.filter(RGB_FILTERS[index]), index + 1


def oblique_motion_blur(image):
    """Hold out this longer oblique displacement from the augmentation bank."""
    rgb = np.asarray(image, dtype=np.uint8)
    height, width = rgb.shape[:2]
    padded = np.pad(rgb, ((3, 3), (6, 6), (0, 0)), mode="edge")
    accumulated = np.zeros(rgb.shape, dtype=np.uint16)
    for shift in range(-3, 4):
        y, x = 3 + shift, 6 + 2 * shift
        accumulated += padded[y:y + height, x:x + width]
    return Image.fromarray(((accumulated + 3) // 7).astype(np.uint8))


def blur_targets(labels, kernel_ids, bank):
    """Convolve one-hot labels with the RGB kernel and renormalize around void pixels."""
    batch, classes, height, width = labels.shape
    weights = bank[kernel_ids].repeat_interleave(classes, dim=0).unsqueeze(1)
    distributions = F.conv2d(labels.reshape(1, batch * classes, height, width), weights,
                             padding=RADIUS, groups=batch * classes).reshape_as(labels)
    distributions = distributions / distributions.sum(dim=1, keepdim=True).clamp_min(1e-8)
    # Pillow preserves its kernel halo. Keep that same halo hard in the target.
    distributions[..., :RADIUS, :] = labels[..., :RADIUS, :]
    distributions[..., -RADIUS:, :] = labels[..., -RADIUS:, :]
    distributions[..., :RADIUS] = labels[..., :RADIUS]
    distributions[..., -RADIUS:] = labels[..., -RADIUS:]
    return distributions
