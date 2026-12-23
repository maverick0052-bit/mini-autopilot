import csv
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import torch

from autopilot.compare import change
from autopilot.data import PALETTE, change_exposure, device_of, hour_of, mask_to_classes, split_of
from autopilot.demo import choose
from autopilot.evaluate import LABELS, condition_groups, confusion, iou
from autopilot.model import UNet
from autopilot.train import HARD, photo_weights
from autopilot.web import FRAME, serve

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


def test_labels_cover_only_new_cameras():
    with open(LABELS, newline="") as f:
        names = [r["name"] for r in csv.DictReader(f)]
    assert len(names) == len(set(names)) == 1951 and {split_of(n) for n in names} == {"test_new"}
    groups = condition_groups(names)
    assert sum(groups.values()).max() == 1  # no photo is in two groups
    for keep in groups.values():
        assert keep.sum() >= 30 and len({device_of(n) for n, k in zip(names, keep) if k}) >= 10


def test_change_between_models():
    names = [f"0_{d}_x_{i}.png" for i, d in enumerate("aabbcc")]
    good = np.stack([np.eye(5, dtype=int)] * 6)
    bad = good + 1
    assert set(change(good, good, names)["iou_change"]["road"]) == {0.0}
    assert change(bad, good, names)["iou_change"]["road"][1] > 0


def test_hard_photos_are_training_photos():
    with open(HARD, newline="") as f:
        hard = {r["name"]: r["condition"] for r in csv.DictReader(f)}
    assert {split_of(n) for n in hard} == {"train"}
    names = [next(n for n, c in hard.items() if c == want) for want in ("dark", "wet", "dark wet")]
    assert photo_weights([*names, "not in the list"]) == [2, 3, 6, 1]


def test_demo_shows_failures():
    with open(LABELS, newline="") as f:
        names = np.array([r["name"] for r in csv.DictReader(f)])
    matrices = np.stack([np.eye(5, dtype=int) * 20] * len(names))
    matrices[7] = 0
    matrices[7, 0, 2] = 100  # all road, all missed
    picks = choose(names, matrices, 2, np.random.default_rng(0))
    assert len(picks) == len({i for i, _ in picks}) == 12
    assert (7, "failure, road score 0.00") in picks


def test_page_paints_a_frame(tmp_path):
    model = UNet(pretrained=False)
    (tmp_path / "exposure").mkdir()
    torch.save({"encoder": "efficientnet_b0", "model": model.state_dict()}, tmp_path / "exposure" / "last.pt")
    server = serve(tmp_path, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        assert b"mini-autopilot" in urllib.request.urlopen(url).read()
        assert urllib.request.urlopen(url + "/models").read() == b'["exposure"]'
        frame = np.random.default_rng(0).integers(0, 255, FRAME, np.uint8).tobytes()
        answer = np.frombuffer(urllib.request.urlopen(f"{url}/paint?model=exposure", frame).read(), np.uint8)
        assert len(answer) == FRAME and answer.reshape(-1, 4).sum(1, dtype=int).max() <= 257  # rounding
        for path, body in (("/paint?model=baseline", frame), ("/paint?model=exposure", b"short"), ("/other", frame)):
            with pytest.raises((urllib.error.HTTPError, ConnectionError, urllib.error.URLError)):
                urllib.request.urlopen(url + path, body)
    finally:
        server.shutdown()
        server.server_close()
