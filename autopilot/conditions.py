"""Measure how bright each photo is, to compare bright and dark driving."""
import argparse
import csv
from pathlib import Path

import cv2

from .data import device_of, hour_of, list_images, split_of

# Checked by eye on 84 photos: below 40 is almost always night (a few are underpasses), 85 and up is day.
# Between the limits, night and shaded day photos mix, so those photos are not in either group.
# shortcut: brightness cannot find rain or tunnels, replace it when a person has checked the labels.
DARK, BRIGHT = 40, 85


def brightness(path):
    """Mean grey level (0 to 255) of the top 60% of the photo, which leaves out the car's own dashboard."""
    grey = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if grey is None:
        raise FileNotFoundError(f"Cannot read image {path}")
    return float(grey[: int(grey.shape[0] * 0.6)].mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/comma10k")
    p.add_argument("--out", default="runs/conditions.csv")
    a = p.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "camera", "split", "hour", "brightness"])
        for n in list_images(a.data):
            w.writerow([n, device_of(n), split_of(n), hour_of(n), round(brightness(Path(a.data) / "imgs" / n), 1)])


if __name__ == "__main__":
    main()
