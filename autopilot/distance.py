"""Write the distance to the vehicle ahead on a dashcam video: python -m autopilot.distance my_drive.mp4 --height 1.2"""
import argparse
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import CLASSES, SIZE
from .model import load
from .paint import MOVABLE, classify, paint

LANE = CLASSES.index("lane")
HALF_PATH = 0.9  # metres to each side of the camera: about the width of a car
# The lowest visible edge of a vehicle is its bumper, not the road. Set on 47 KITTI drives, tested on 59 others.
BUMPER = 0.2
FARTHEST = 80
NEAR, FAR = 10, 45  # metres; outside these limits the error is too large to show a number
MIN_CROSSINGS = 20

# In pixels of the class map, except height: metres from the road to the camera.
Camera = namedtuple("Camera", "focal height horizon centre")


def distance_ahead(classes, camera):
    """Metres to the nearest vehicle or person in the path straight ahead, and its lowest row. None if there is none."""
    for row in range(classes.shape[0] - 1, int(camera.horizon), -1):
        metres = camera.focal * (camera.height - BUMPER) / (row + 0.5 - camera.horizon)
        if metres > FARTHEST:
            break
        half = camera.focal * HALF_PATH / metres
        left, right = round(camera.centre - half), round(camera.centre + half) + 1
        if (classes[row, max(left, 0) : right] == MOVABLE).mean() >= 0.5:
            return metres, row
    return None


def crossings(classes):
    """Points (row, column) where a left and a right lane line meet: straight ahead on the horizon of a flat road."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((classes == LANE).astype(np.uint8))
    lines = []
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < 60 or stats[i, cv2.CC_STAT_HEIGHT] < 12:
            continue
        y, x = np.nonzero(labels == i)
        slope, start = np.polyfit(y, x, 1)
        if np.std(x - slope * y - start) < 3:  # leave out curves and painted arrows
            lines.append((slope, start))
    rows = [((b2 - b1) / (a1 - a2), a1, b1) for a1, b1 in lines for a2, b2 in lines if a1 < 0 < a2 and a2 - a1 > 0.5]
    return [(row, a * row + b) for row, a, b in rows]


def label(metres):
    return f"under {NEAR} m" if metres < NEAR else f"over {FAR} m" if metres > FAR else f"{metres:.0f} m"


def frames(path):
    video = cv2.VideoCapture(path)
    if not video.isOpened():
        raise SystemExit(f"Cannot open video {path}")
    while True:
        ok, frame = video.read()
        if not ok:
            return
        yield frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--height", type=float, required=True, help="metres from the road to the camera")
    p.add_argument("--fov", type=float, default=65, help="horizontal field of view of the camera, in degrees")
    p.add_argument("--horizon", type=float,
                   help="part of the frame height (0 = top), for a camera that points straight ahead; default: from lane lines")
    p.add_argument("--run", default="runs/exposure")
    p.add_argument("--out", help="default: <video name>_distance.mp4")
    a = p.parse_args()
    if a.height <= BUMPER:
        raise SystemExit(f"--height is in metres and must be more than {BUMPER}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(Path(a.run) / "last.pt", device)

    if a.horizon is None:
        found = [p for i, f in enumerate(frames(a.video)) if i % 10 == 0 for p in crossings(classify(model, device, f))]
        if len(found) < MIN_CROSSINGS:
            raise SystemExit("Too few straight lane lines to find the horizon. Give it with --horizon, for example 0.45.")
        horizon, centre = np.median(found, axis=0)
        print(f"Horizon at {horizon / SIZE[1]:.2f} of the frame height. If this looks wrong, use --horizon.")
    else:
        horizon, centre = a.horizon * SIZE[1], SIZE[0] / 2
    camera = Camera(SIZE[0] / 2 / np.tan(np.radians(a.fov / 2)), a.height, horizon, centre)

    source = cv2.VideoCapture(a.video)
    rate, size = source.get(cv2.CAP_PROP_FPS) or 20, (int(source.get(3)), int(source.get(4)))
    out = a.out or str(Path(a.video).with_name(Path(a.video).stem + "_distance.mp4"))
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), rate, size)
    for frame in frames(a.video):
        classes = classify(model, device, frame)
        painted, ahead = paint(frame, classes), distance_ahead(classes, camera)
        if ahead:
            metres, row = ahead
            y, middle = int(row * size[1] / SIZE[1]), int(centre * size[0] / SIZE[0])
            half = int(camera.focal * HALF_PATH / metres * size[0] / SIZE[0])
            cv2.line(painted, (middle - half, y), (middle + half, y), (255, 255, 255), 3)
            cv2.putText(painted, label(metres), (middle + half + 8, y), cv2.FONT_HERSHEY_SIMPLEX, size[1] / 700, (255, 255, 255), 2)
        writer.write(painted)
    writer.release()
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
