"""Compare path_ahead with the path that a driver took, from KITTI raw data: python -m autopilot.check_path

Needs data/kitti_raw/<date>/ with the calibration files and the synced drives.
"""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from .check_distance import CAMERA_HEIGHT
from .data import SIZE
from .distance import Camera
from .model import load
from .paint import classify
from .steer import path_ahead

EARTH = 6378137.0
AHEAD = (10, 20, 30)  # metres
BEND = 1.0  # metres to the side at 30 m


def used_to_tune(drive):
    """A third of the drives set the constants in steer.py, so they are not in the test."""
    return int(hashlib.md5(drive.encode()).hexdigest(), 16) % 3 == 0


def numbers(path):
    lines = (line.split(":", 1) for line in path.read_text().splitlines())
    return {k: np.array(v.split(), float) for k, v in lines if not k.startswith(("calib_time", "corner_dist"))}


def rigid(rotation, move=(0, 0, 0)):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = np.reshape(rotation, (3, 3)), move
    return out


def calibration(day):
    camera, velo, imu = (numbers(day / f"calib_{n}.txt") for n in ("cam_to_cam", "velo_to_cam", "imu_to_velo"))
    return camera["P_rect_02"].reshape(3, 4), rigid(camera["R_rect_00"]) @ rigid(velo["R"], velo["T"]) @ rigid(imu["R"], imu["T"])


def poses(files):
    """Position and direction of the car for each GPS file, in metres, and the speed."""
    rows = np.array([np.array(f.read_text().split()[:9], float) for f in files])
    scale, out = np.cos(np.radians(rows[0, 0])), []
    for lat, lon, height, roll, pitch, yaw in rows[:, :6]:
        (cr, cp, cy), (sr, sp, sy) = np.cos([roll, pitch, yaw]), np.sin([roll, pitch, yaw])
        turn = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ [[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]] @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        out.append(rigid(turn, (scale * EARTH * np.radians(lon), scale * EARTH * np.log(np.tan(np.pi * (90 + lat) / 360)), height)))
    return np.array(out), np.hypot(rows[:, 7], rows[:, 8])


def driven_path(cars, to_camera):
    """Metres to the right at each distance in AHEAD, as seen from the first position. NaN if the car did not get there."""
    places = (to_camera @ np.linalg.inv(cars[0]) @ cars[:, :, 3].T)[:3].T
    places -= places[0]
    back = np.flatnonzero(np.diff(places[:, 2]) <= 0)
    end = back[0] + 1 if len(back) else len(places)
    side, ahead = places[:end, 0], places[:end, 2]
    return [np.interp(m, ahead, side) if ahead[-1] >= m else np.nan for m in AHEAD]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/kitti_raw")
    p.add_argument("--run", default="runs/exposure")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(Path(a.run) / "last.pt", device)
    true, found, drives = [], [], 0
    for folder in sorted(Path(a.data).glob("*/*_sync")):
        if used_to_tune(folder.name.removesuffix("_sync")):
            continue
        drives += 1
        lens, to_camera = calibration(folder.parent)
        gps = sorted((folder / "oxts/data").glob("*.txt"))
        cars, speed = poses(gps)
        photos = sorted((folder / "image_02/data").glob("*.png"))
        for photo in photos[5 :: max(10, len(photos) // 50)]:
            i = int(photo.stem)
            if speed[i] < 3:  # metres per second
                continue
            image = cv2.imread(str(photo))
            width, scale = image.shape[0] * 4 // 3, SIZE[1] / image.shape[0]
            left = round(lens[0, 2] - width / 2)
            camera = Camera(lens[0, 0] * scale, CAMERA_HEIGHT, lens[1, 2] * scale, (lens[0, 2] - left) * scale)
            path = path_ahead(classify(model, device, image[:, left : left + width]), camera)
            true.append(driven_path(cars[i : i + 100], to_camera))
            found.append([path[0] * m + path[1] * m**2 if path else np.nan for m in AHEAD])
    true, found = np.array(true), np.array(found)
    print(f"{len(true)} photos, {drives} drives, path drawn in {np.sum(~np.isnan(found[:, 0]))}")
    use = ~np.isnan(true[:, -1]) & ~np.isnan(found[:, 0])
    bend = np.abs(true[:, -1]) >= BEND
    for name, group in (("straight", use & ~bend), ("bend", use & bend)):
        for j, m in enumerate(AHEAD):
            for method, error in (("path", np.abs(found - true)[group, j]), ("straight on", np.abs(true[group, j]))):
                print(f"{name}, {m} m, {method}: {len(error)} photos, median error {np.median(error):.2f} m, more than 1 m {np.mean(error > 1):.0%}")


if __name__ == "__main__":
    main()
