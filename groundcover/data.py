import random

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

from .blur import augment_blur, oblique_motion_blur
from .layout import CLASSES, IGNORE

VIEWS = ("clean", "haze", "blur", "motion")


def select_pairs(rows, split, limit=0):
    selected = [row for row in rows if row.split == split]
    if limit < 0:
        raise ValueError("A sample limit must be nonnegative")
    if 0 < limit < len(selected):
        indices = sorted(random.Random(1729).sample(range(len(selected)), limit))
        return [selected[i] for i in indices]
    return selected


def read_pair(root, row):
    with Image.open(root / row.image) as source:
        image = source.convert("RGB")
    with Image.open(root / row.mask) as source:
        mask = np.array(source)
    if mask.dtype != np.uint8 or mask.shape != (image.height, image.width):
        raise ValueError(f"{row.id}: expected matching RGB and single-channel uint8 mask")
    if np.any((mask >= len(CLASSES)) & (mask != IGNORE)):
        raise ValueError(f"{row.id}: invalid mask IDs {np.unique(mask).tolist()}")
    return image, mask


def image_tensor(image):
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)
    return pixels.float().div_(127.5).sub_(1.0)


def crop_origin(mask, size, water_probability):
    height, width = mask.shape
    if size > min(height, width):
        raise ValueError(f"Crop {size} exceeds mask shape {mask.shape}")
    if water_probability and random.random() < water_probability:
        pixels = np.flatnonzero(mask == 2)
        if pixels.size:
            y, x = divmod(int(pixels[random.randrange(pixels.size)]), width)
            # Sample a feasible origin uniformly so water need not be at the crop center.
            left = random.randint(max(0, x - size + 1), min(x, width - size))
            top = random.randint(max(0, y - size + 1), min(y, height - size))
            return left, top
    return random.randint(0, width - size), random.randint(0, height - size)


class CourseTiles(Dataset):
    def __init__(self, root, rows, split, crop=384, view="clean", limit=0, water_crop_prob=0.0,
                 blur_prob=0.0):
        if split not in ("train", "val") or view not in VIEWS:
            raise ValueError("Unknown split or validation view")
        self.root = root
        self.rows = select_pairs(rows, split, limit)
        self.train = split == "train"
        self.crop = crop
        self.water_crop_prob = water_crop_prob
        self.blur_prob = blur_prob if self.train else 0.0
        self.view = view

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image, mask = read_pair(self.root, row)
        if self.train:
            x, y = crop_origin(mask, self.crop, self.water_crop_prob)
            image = image.crop((x, y, x + self.crop, y + self.crop))
            mask = mask[y:y + self.crop, x:x + self.crop]
            # A quarter-turn and optional mirror yield all eight square symmetries.
            turns = random.randrange(4)
            if turns:
                rotation = (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                            Image.Transpose.ROTATE_270)[turns - 1]
                image = image.transpose(rotation)
                mask = np.rot90(mask, turns)
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = np.fliplr(mask)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
        elif self.view == "haze":
            image = Image.blend(image, Image.new("RGB", image.size, (220, 220, 220)), 0.25)
        elif self.view == "blur":
            image = image.filter(ImageFilter.GaussianBlur(radius=1.5))
        elif self.view == "motion":
            image = oblique_motion_blur(image)
        target = torch.from_numpy(np.ascontiguousarray(mask)).long()
        if self.blur_prob:
            blur_rng = random.Random(f"{torch.initial_seed()}:{index}")
            image, kernel_id = augment_blur(image, self.blur_prob, blur_rng)
            return image_tensor(image), target, row.id, kernel_id
        return image_tensor(image), target, row.id
