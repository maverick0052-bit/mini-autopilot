"""Paint the road on a dashcam video: python -m autopilot.paint my_drive.mp4"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import CLASSES, SIZE, to_tensor
from .model import load

# Bright colours for the screen (BGR): road, lane, undrivable, movable, my_car. Black means "do not paint".
SCREEN = np.array([[200, 120, 0], [0, 0, 255], [0, 0, 0], [0, 220, 80], [0, 0, 0]], np.uint8)
MOVABLE = CLASSES.index("movable")
MORE_VEHICLES = 0.2  # set on the dark photos of the calib cameras


@torch.inference_mode()
def classify(model, device, frame_bgr, more_vehicles=False):
    """The class of each pixel. more_vehicles also accepts a vehicle that the model is only 20% sure of."""
    rgb = cv2.cvtColor(cv2.resize(frame_bgr, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    scores = model(to_tensor(rgb)[None].to(device))[0]
    classes = scores.argmax(0)
    if more_vehicles:
        classes[scores.softmax(0)[MOVABLE] > MORE_VEHICLES] = MOVABLE
    return classes.byte().cpu().numpy()


def paint(frame_bgr, classes):
    colour = SCREEN[cv2.resize(classes, frame_bgr.shape[1::-1], interpolation=cv2.INTER_NEAREST)]
    mixed = cv2.addWeighted(frame_bgr, 0.5, colour, 0.5, 0)
    return np.where(colour.any(-1, keepdims=True), mixed, frame_bgr)


def video_writer(path, rate, frame):
    """OpenCV gives no error when it cannot write, so check it. The size comes from a real frame."""
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), rate, frame.shape[1::-1])
    if not writer.isOpened():
        raise SystemExit(f"Cannot write {path}. Check that the folder exists.")
    return writer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--run", default="runs/exposure")
    p.add_argument("--out", help="default: <video name>_painted.mp4")
    p.add_argument("--show", action="store_true", help="show the result in a window while it runs")
    p.add_argument("--more-vehicles", action="store_true", help="miss fewer vehicles, but with more false alarms")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(Path(a.run) / "last.pt", device)
    video = cv2.VideoCapture(a.video)
    if not video.isOpened():
        raise SystemExit(f"Cannot open video {a.video}")
    out = a.out or str(Path(a.video).with_name(Path(a.video).stem + "_painted.mp4"))
    writer = None
    frames, began = 0, time.time()
    while True:
        ok, frame = video.read()
        if not ok:
            break
        painted = paint(frame, classify(model, device, frame, a.more_vehicles))
        writer = writer or video_writer(out, video.get(cv2.CAP_PROP_FPS) or 20, painted)
        writer.write(painted)
        frames += 1
        if a.show:
            cv2.imshow("mini-autopilot (press q to stop)", painted)
            if cv2.waitKey(1) == ord("q"):
                break
    if not frames:
        raise SystemExit(f"No frames in {a.video}")
    writer.release()
    print(f"{frames} frames, {frames / (time.time() - began):.1f} frames per second, saved to {out}")


if __name__ == "__main__":
    main()
