"""comma10k: colours, splits, conditions and the training dataset."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = ["road", "lane", "undrivable", "movable", "my_car"]
# RGB colours from the comma10k README, in class order.
PALETTE = np.array([[0x40, 0x20, 0x20], [0xFF, 0, 0], [0x80, 0x80, 0x60], [0, 0xFF, 0x66], [0xCC, 0, 0xFF]], np.uint8)
SIZE = (512, 384)  # width, height; the same 4:3 shape as the photos
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def mask_to_classes(rgb):
    """Give each pixel the class with the nearest colour (some masks have blended edge colours)."""
    codes = (rgb.reshape(-1, 3).astype(np.int64) @ [65536, 256, 1])
    unique, inverse = np.unique(codes, return_inverse=True)
    colours = np.stack([unique >> 16, (unique >> 8) & 255, unique & 255], 1)
    nearest = ((colours[:, None] - PALETTE[None].astype(np.int64)) ** 2).sum(-1).argmin(1)
    return nearest[inverse].reshape(rgb.shape[:2]).astype(np.uint8)


def device_of(name):
    return name.split("_")[1]


def hour_of(name):
    return int(name.split("_")[2].split("--")[1][:2])


def split_of(name):
    """train, calib, test_new (cameras never seen in training) or test_seen (new photos, known cameras)."""
    bucket = int(hashlib.md5(device_of(name).encode()).hexdigest(), 16) % 10
    if bucket < 2:
        return "test_new"
    if bucket == 2:
        return "calib"
    return "test_seen" if name.endswith("9.png") else "train"


def list_images(root, split=None):
    names = sorted(p.name for p in (Path(root) / "imgs").glob("*.png"))
    if not names:
        raise FileNotFoundError(f"No PNG files in {Path(root) / 'imgs'}. Download comma10k first (see README.md).")
    return [n for n in names if split is None or split_of(n) == split]


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def change_exposure(rgb, stops, rng=None):
    """Make the photo brighter or darker by `stops` (1 stop = 2x light), as a camera does at a tunnel mouth."""
    linear = (rgb.astype(np.float32) / 255) ** 2.2 * 2.0**stops
    if rng is not None:
        linear += rng.normal(0, 0.002, rgb.shape)  # sensor noise, visible only in dark areas
    return (np.clip(linear, 0, 1) ** (1 / 2.2) * 255).round().astype(np.uint8)


def to_tensor(rgb):
    return torch.from_numpy(((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))


class Comma10k(Dataset):
    def __init__(self, root, names, train=False, exposure_aug=False):
        self.root, self.names, self.train, self.exposure_aug = Path(root), names, train, exposure_aug

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        image = cv2.resize(read_rgb(self.root / "imgs" / name), SIZE, interpolation=cv2.INTER_AREA)
        mask = mask_to_classes(cv2.resize(read_rgb(self.root / "masks" / name), SIZE, interpolation=cv2.INTER_NEAREST))
        if self.train:
            rng = np.random.default_rng(torch.randint(2**31, (1,)).item())
            if rng.random() < 0.5:
                image, mask = image[:, ::-1].copy(), mask[:, ::-1].copy()
            if self.exposure_aug and rng.random() < 0.5:
                image = change_exposure(image, rng.uniform(-4, 3), rng)
        return to_tensor(image), torch.from_numpy(mask.astype(np.int64)), i
