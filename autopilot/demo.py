"""Make a before-and-after video from test photos: python -m autopilot.demo --run runs/exposure (score the run first)"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import CLASSES
from .evaluate import condition_groups, iou
from .model import load
from .paint import classify, paint, video_writer

SECONDS, FPS, W, H, BAR = 3, 20, 640, 480, 60


def choose(names, matrices, each, rng):
    """Random photos of each condition, then the photos with the lowest road score. Failures are always shown."""
    picks = []
    for group, keep in condition_groups(names).items():
        photos = np.flatnonzero(keep)
        picks += [(i, f"{group}, random photo") for i in rng.choice(photos, min(each, len(photos)), replace=False)]
    road = CLASSES.index("road")
    share = matrices[:, road].sum(1) / matrices.sum((1, 2))
    score = np.array([iou(m)[road] if s > 0.05 else 1.0 for m, s in zip(matrices, share)])  # needs a visible road
    used = {i for i, _ in picks}
    worst = [i for i in np.argsort(score) if i not in used][:each]
    return picks + [(i, f"failure, road score {score[i]:.2f}") for i in worst]


def text(frame, words, x):
    cv2.putText(frame, words, (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/comma10k")
    p.add_argument("--run", default="runs/exposure")
    p.add_argument("--out", default="demo.mp4")
    p.add_argument("--each", type=int, default=4, help="photos for each condition, and failures")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(Path(a.run) / "last.pt", device)
    scored = np.load(Path(a.run) / "photos.npz")
    names = scored["names"]
    writer = video_writer(a.out, FPS, np.zeros((H + BAR, 2 * W, 3), np.uint8))
    for i, label in choose(names, scored["matrices"], a.each, np.random.default_rng(0)):
        photo = cv2.imread(str(Path(a.data) / "imgs" / names[i]))
        if photo is None:
            raise SystemExit(f"Cannot read photo {names[i]} in {a.data}")
        sides = [cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA) for x in (photo, paint(photo, classify(model, device, photo)))]
        frame = np.vstack([np.zeros((BAR, 2 * W, 3), np.uint8), np.hstack(sides)])
        text(frame, label.capitalize(), 16)
        text(frame, "Blue: road  Red: lane  Green: vehicle", W + 16)
        for _ in range(SECONDS * FPS):
            writer.write(frame)
        print(f"{label}: {names[i]}")
    writer.release()
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
