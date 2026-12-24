"""Draw a suggested path on a dashcam video: python -m autopilot.steer my_drive.mp4 --height 1.2

The path is only a drawing. It must not control a car.
"""
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import CLASSES, SIZE
from .distance import HALF_PATH, camera_options, find_camera, save_video
from .model import load
from .paint import classify, paint

ROAD, LANE, UNDRIVABLE, MY_CAR = (CLASSES.index(c) for c in ("road", "lane", "undrivable", "my_car"))
CLOSEST, FARTHEST = 4, 50  # metres of road used for the path
MIN_ROWS = 40  # rows with a lane line or road edge, necessary for a path
# These were set on 15 KITTI drives, and tested on others.
EDGE_TRUST = 0.3  # a road edge follows the road less exactly than a lane line
STIFF = 0.3  # keeps the path almost straight when the lines are short
TOLERANCE = 0.03  # metres to the side for each metre ahead
DRAWN = 20  # metres; farther away the error is too large in bends
SMOOTH = 0.2  # part of each new path that goes into the drawn path


def lane_lines(classes):
    """Rows and middle columns of each lane line."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((classes == LANE).astype(np.uint8))
    for i in range(1, count):
        top, height = stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_HEIGHT]
        inside = labels[top : top + height] == i
        yield np.arange(top, top + height), (inside * np.arange(classes.shape[1])).sum(1) / inside.sum(1)


def road_edges(classes, centre, first, last):
    """Rows and columns where the road straight ahead ends at the left and at the right, from the car outwards."""
    road, left, right = np.isin(classes, (ROAD, LANE, MY_CAR)), [], []
    for row in range(last, first - 1, -1):
        if not road[row, centre]:
            break
        a, b = np.flatnonzero(~road[row, :centre]), np.flatnonzero(~road[row, centre:])
        # A vehicle hides the edge, so only the change to undrivable ground counts.
        if len(a) and classes[row, a[-1]] == UNDRIVABLE:
            left.append((row, a[-1] + 0.5))
        if len(b) and classes[row, centre + b[0]] == UNDRIVABLE:
            right.append((row, centre + b[0] - 0.5))
    return [tuple(np.array(side).T) for side in (left, right) if len(side) >= 15]


def path_ahead(classes, camera):
    """(a, b) of the path x = a * z + b * z**2, in metres to the right (x) and ahead (z). None if the road is unclear.

    Lane lines and road edges have the same shape and different positions, so one fit uses all of them.
    """
    down = camera.focal * camera.stretch * camera.height
    far, near = (camera.horizon + down / m - 0.5 for m in (FARTHEST, CLOSEST))
    first, last = max(int(np.ceil(far)), 0), min(int(near), classes.shape[0] - 1)
    centre = int(np.clip(camera.centre, 1, classes.shape[1] - 2))
    found = [(*line, 1.0) for line in lane_lines(classes)]
    found += [(*edge, EDGE_TRUST) for edge in road_edges(classes, centre, first, last)]
    lines = []
    for rows, columns, trust in found:
        use = (rows >= first) & (rows <= last)
        if use.sum() >= 6:
            z = down / (rows[use] + 0.5 - camera.horizon)
            lines.append((z, (columns[use] + 0.5 - camera.centre) * z / camera.focal, np.full(len(z), trust)))
    if sum(len(z) for z, _, _ in lines) < MIN_ROWS:
        return None
    z, x, trust = (np.concatenate(v) for v in zip(*lines))
    line = np.repeat(np.arange(len(lines)), [len(v[0]) for v in lines])
    known = np.column_stack([z, z**2 / 10, *(line == i for i in range(len(lines)))]).astype(float)
    pull = np.zeros((2, known.shape[1]))
    pull[0, 0], pull[1, 1] = 1, STIFF
    weight = trust / z  # one pixel is more metres far away
    for _ in range(6):
        fit = np.linalg.lstsq(np.vstack([known * weight[:, None], pull]), np.append(x * weight, [0, 0]), rcond=None)[0]
        wrong = np.abs(x - known @ fit) / z
        weight = trust / z / (1 + (wrong / TOLERANCE) ** 2)  # arrows and side roads do not follow the path
    return fit[0], fit[1] / 10


def draw_path(painted, path, camera):
    height, width = painted.shape[:2]
    z = np.linspace(CLOSEST, DRAWN, 30)
    middle = path[0] * z + path[1] * z**2
    row = (camera.horizon + camera.focal * camera.stretch * camera.height / z) * height / SIZE[1]
    left, right = ((camera.centre + camera.focal * (middle + side) / z) * width / SIZE[0] for side in (-HALF_PATH, HALF_PATH))
    shape = np.concatenate([np.stack([left, row], 1), np.stack([right, row], 1)[::-1]]).round().astype(np.int32)
    filled = cv2.fillPoly(painted.copy(), [shape], (0, 230, 255))
    return cv2.polylines(cv2.addWeighted(filled, 0.6, painted, 0.4, 0), [shape], True, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    a = camera_options("path")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(Path(a.run) / "last.pt", device)
    camera = find_camera(a, model, device)
    drawn = None

    def draw(frame):
        nonlocal drawn
        classes = classify(model, device, frame)
        new, painted = path_ahead(classes, camera), paint(frame, classes)
        if new is None:
            drawn = None
            return painted
        drawn = new if drawn is None else tuple(o + SMOOTH * (n - o) for o, n in zip(drawn, new))
        return draw_path(painted, drawn, camera)

    save_video(a, draw)


if __name__ == "__main__":
    main()
