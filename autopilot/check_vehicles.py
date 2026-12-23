"""Count missed vehicles and false alarms on new cameras, with and without --more-vehicles: python -m autopilot.check_vehicles"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Comma10k, list_images
from .evaluate import condition_groups
from .model import load
from .paint import MORE_VEHICLES, MOVABLE

SMALLEST = 50  # pixels at 512 x 384


def areas(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [labels == i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= SMALLEST]


def count(found, true):
    """Labeled areas, missed areas (less than 30% covered) and false areas (less than 20% on a labeled vehicle)."""
    real = areas(true)
    return len(real), sum(found[a].mean() < 0.3 for a in real), sum(true[a].mean() < 0.2 for a in areas(found))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/comma10k")
    p.add_argument("--run", default="runs/exposure")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(Path(a.run) / "last.pt", device)
    names = list_images(a.data, "test_new")
    counts = np.zeros((len(names), 2, 3), int)
    for image, mask, index in DataLoader(Comma10k(a.data, names), 8, num_workers=a.workers):
        scores = model(image.to(device)).softmax(1)
        default = scores.argmax(1) == MOVABLE
        more = default | (scores[:, MOVABLE] > MORE_VEHICLES)
        for i, d, m, t in zip(index, default.cpu().numpy(), more.cpu().numpy(), mask.numpy() == MOVABLE):
            counts[i] = count(d, t), count(m, t)
    for group, keep in condition_groups(names).items():
        for option, (real, missed, false) in zip(("default", "more vehicles"), counts[keep].sum(0)):
            print(f"{group}, {option}: {keep.sum()} photos, {missed} of {real} missed, {false / keep.sum():.2f} false areas per photo")


if __name__ == "__main__":
    main()
