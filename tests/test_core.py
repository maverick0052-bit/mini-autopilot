import numpy as np

from autopilot.data import PALETTE, change_exposure, device_of, hour_of, mask_to_classes, split_of
from autopilot.evaluate import confusion, iou

NAME = "0003_97a4ec76e41e8853_2018-09-29--22-46-37_5_585.png"


def test_filename_parts():
    assert device_of(NAME) == "97a4ec76e41e8853" and hour_of(NAME) == 22


def test_no_test_camera_is_in_training():
    names = [f"{i:04d}_{i % 299:016x}_2018-09-29--22-46-37_5_{i}.png" for i in range(5000)]
    cameras = {}
    for n in names:
        cameras.setdefault(split_of(n), set()).add(device_of(n))
    assert set(cameras) == {"train", "test_seen", "calib", "test_new"}
    assert not cameras["test_new"] & (cameras["train"] | cameras["calib"])
    assert cameras["test_seen"] <= cameras["train"]


def test_mask_colours_and_blended_edges():
    rgb = np.concatenate([PALETTE, PALETTE])[None].copy()
    rgb[0, 5] += 3  # a slightly wrong road colour
    assert mask_to_classes(rgb).tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]]


def test_exposure_change():
    grey = np.full((2, 2, 3), 100, np.uint8)
    assert (change_exposure(grey, 0) == grey).all()
    assert change_exposure(grey, -3).max() < 100 < change_exposure(grey, 1).min()


def test_iou():
    true = np.array([0, 0, 0, 1])
    pred = np.array([0, 0, 1, 1])
    scores = iou(confusion(pred, true))
    assert np.isclose(scores[0], 2 / 3) and np.isclose(scores[1], 1 / 2) and np.isnan(scores[2])
