"""Compare distance_ahead with laser-measured distances from KITTI: python -m autopilot.check_distance

Needs data/kitti/training (image_2, label_2, calib) and data/kitti/mapping from the KITTI object detection downloads.
"""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import SIZE
from .distance import FARTHEST, HALF_PATH, Camera, distance_ahead
from .model import load
from .paint import classify

CAMERA_HEIGHT = 1.65  # metres, from the KITTI car
VEHICLES = {"Car", "Van", "Truck", "Tram", "Pedestrian", "Person_sitting", "Cyclist"}


def used_to_set_bumper(drive):
    """A third of the drives set the BUMPER constant, so they are not in the test."""
    return int(hashlib.md5(drive.encode()).hexdigest(), 16) % 3 == 0


def true_distance(label_file, shift):
    """Metres to the nearest labeled object that fills at least half of the path. NaN if there is none."""
    nearest = np.nan
    for line in label_file.read_text().splitlines():
        kind, *rest = line.split()
        if kind not in VEHICLES:
            continue
        _, width, length, x, _, z, turn = map(float, rest[7:14])
        along, across = np.meshgrid(np.linspace(-length / 2, length / 2, 60), np.linspace(-width / 2, width / 2, 30))
        side = x + shift + along * np.cos(turn) + across * np.sin(turn)
        ahead = z - along * np.sin(turn) + across * np.cos(turn)
        inside = (np.abs(side) < HALF_PATH) & (ahead > 0)
        if inside.any() and np.ptp(side[inside]) >= HALF_PATH:
            nearest = np.fmin(nearest, ahead[inside].min())
    return nearest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/kitti")
    p.add_argument("--run", default="runs/exposure")
    a = p.parse_args()
    root = Path(a.data)
    order = [int(n) for n in (root / "mapping/train_rand.txt").read_text().split(",")]
    drives = [line.split()[1] for line in (root / "mapping/train_mapping.txt").read_text().splitlines()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(Path(a.run) / "last.pt", device)

    rows, tested = [], set()
    for photo in sorted((root / "training/image_2").glob("*.png")):
        drive = drives[order[int(photo.stem)] - 1]
        if used_to_set_bumper(drive):
            continue
        tested.add(drive)
        lens = [float(v) for v in (root / f"training/calib/{photo.stem}.txt").read_text().splitlines()[2].split()[1:]]
        image = cv2.imread(str(photo))
        # The photos are very wide. Keep a 4:3 part around the centre, as in a dashcam photo.
        width, scale = image.shape[0] * 4 // 3, SIZE[1] / image.shape[0]
        left = round(lens[2] - width / 2)
        classes = classify(model, device, image[:, left : left + width])
        camera = Camera(lens[0] * scale, CAMERA_HEIGHT, lens[6] * scale, (lens[2] - left) * scale)
        found = distance_ahead(classes, camera)
        rows.append((true_distance(root / f"training/label_2/{photo.stem}.txt", lens[3] / lens[0]), found[0] if found else np.nan))

    true, found = np.array(rows).T
    print(f"{len(rows)} photos, {len(tested)} drives")
    for low, high in ((0, 10), (10, 20), (20, 30), (30, 45), (45, FARTHEST)):
        here = (true >= low) & (true < high)
        error = (found / true - 1)[here & ~np.isnan(found)]
        print(f"{low} to {high} m: {here.sum()} photos, {len(error)} found, median error {np.median(np.abs(error)):.0%}, "
              f"bias {np.median(error):+.0%}, more than 50% wrong {np.mean(np.abs(error) > 0.5):.0%}")
    clear = np.isnan(true)
    print(f"path clear: {clear.sum()} photos, {np.sum(~np.isnan(found[clear]))} with a wrong distance")


if __name__ == "__main__":
    main()
