import csv
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from autopilot.compare import change
from autopilot.data import PALETTE, SIZE, change_exposure, device_of, hour_of, mask_to_classes, split_of
from autopilot.demo import choose
from autopilot.distance import Camera, crossings, distance_ahead, find_camera, frames, label, save_video
from autopilot.evaluate import LABELS, condition_groups, confusion, iou
from autopilot.india import counts, read, teach
from autopilot.model import UNet
from autopilot.paint import classify
from autopilot.steer import draw_path, path_ahead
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


def test_distance_on_a_flat_road():
    camera = Camera(focal=400, height=1.2, horizon=180, centre=256)
    classes = np.zeros((384, 512), np.uint8)
    assert distance_ahead(classes, camera) is None
    classes[150:200, 226:286] = 3  # a car, 20 rows below the horizon
    metres, row = distance_ahead(classes, camera)
    assert row == 199 and np.isclose(metres, 400 * (1.2 - 0.2) / 19.5)
    classes[:, :150] = 3  # a parked row beside the path
    assert distance_ahead(classes, camera)[1] == 199
    assert [label(m) for m in (7, 23.4, 60)] == ["under 10 m", "23 m", "over 45 m"]


def test_horizon_from_lane_lines():
    classes = np.zeros((384, 512), np.uint8)
    for x in (60, 450):
        cv2.line(classes, (x, 380), (256 + (x - 256) // 4, 230), 1, 4)  # both lines point to row 180
    points = crossings(classes)
    assert len(points) == 1 and np.allclose(points[0], (180, 256), atol=4)


def test_more_vehicles_lowers_the_limit():
    scores = torch.log(torch.tensor([[0.7, 0.01, 0.01, 0.27, 0.01], [0.85, 0.01, 0.01, 0.12, 0.01]]))  # two pixels
    frame = np.zeros((384, 512, 3), np.uint8)
    assert classify(lambda x: scores.T[None, :, :, None], "cpu", frame).ravel().tolist() == [0, 0]
    assert classify(lambda x: scores.T[None, :, :, None], "cpu", frame, True).ravel().tolist() == [3, 0]


def test_path_follows_a_bend():
    camera = Camera(focal=400, height=1.2, horizon=180, centre=256)
    classes = np.full((384, 512), 2, np.uint8)
    assert path_ahead(classes, camera) is None
    for row in range(190, 384):  # a road that bends to the right, 3.5 m wide, with a line at each side
        z = 480 / (row + 0.5 - 180)
        left, right = (256 + 400 * (side + 0.005 * z**2) / z for side in (-1.75, 1.75))
        classes[row, max(round(left), 0) : max(round(right), 0)] = 0
        for x in (left, right):
            classes[row, max(round(x) - 2, 0) : max(round(x) + 2, 0)] = 1
    a, b = path_ahead(classes, camera)
    assert abs(a * 20 + b * 400 - 2) < 0.3
    drawn = draw_path(np.zeros((768, 1024, 3), np.uint8), (a, b), camera)
    assert drawn[500:].any() and not drawn[:400].any()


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


def test_india_outline_changes_only_missed_road(tmp_path):
    road = np.array([[False, False, False], [True, True, True]])
    classes = np.array([[2, 0, 3], [2, 1, 3]])
    assert teach(classes, road).tolist() == [[2, 0, 3], [0, 1, 3]]
    assert counts(np.array([[0, 0, 0], [0, 2, 0]]), np.array([[False] * 3, [True, True, False]])) == (2, 1, 2)
    photo = np.zeros((600, 600, 3), np.uint8)
    photo[:, 100:500] = 200  # black bars at both sides
    for part in ("images", "labels"):
        (tmp_path / part).mkdir()
    cv2.imwrite(str(tmp_path / "images" / "a.jpg"), photo)
    points = "0.1667 0.5 0.5 0.5 0.5 1 0.1667 1"  # the lower left quarter of the photo without bars
    (tmp_path / "labels" / "a.txt").write_text(f"0 {points}\n")
    rgb, outline = read(tmp_path, "a.jpg")
    assert rgb.min() > 150 and outline[200:, :250].all() and not outline[:190].any() and not outline[:, 262:].any()


# --- found by the bug review ---

def video(path, width, height, frames=3):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (width, height))
    for _ in range(frames):
        writer.write(np.zeros((height, width, 3), np.uint8))
    writer.release()
    return str(path)


@pytest.mark.parametrize(("width", "height"), [(1280, 960), (1280, 720)])
def test_distance_is_correct_for_wide_videos(tmp_path, width, height):
    """The model gets each video in a 4:3 shape, so a 16:9 video is stretched from top to bottom."""
    a = SimpleNamespace(video=video(tmp_path / "v.mp4", width, height), horizon=0.5, fov=65, height=1.2)
    camera = find_camera(a, None, "cpu")
    lens = width / 2 / np.tan(np.radians(65 / 2))  # in pixels of the video
    for true in (12, 20, 35):
        bumper = (height / 2 + lens * (1.2 - 0.2) / true) * SIZE[1] / height
        classes = np.zeros((384, 512), np.uint8)
        classes[150 : round(bumper - 0.5) + 1, 200:312] = 3
        assert np.isclose(distance_ahead(classes, camera)[0], true, rtol=0.05)


def test_path_is_correct_for_wide_videos():
    camera = Camera(focal=400, height=1.2, horizon=180, centre=256, stretch=4 / 3)
    classes = np.full((384, 512), 2, np.uint8)
    for row in range(190, 384):  # a straight road, 3.5 m wide, that goes 0.1 m to the right for each metre
        z = 640 / (row + 0.5 - 180)
        left, right = (256 + 400 * (side + 0.1 * z) / z for side in (-1.75, 1.75))
        classes[row, max(round(left), 0) : max(round(right), 0)] = 0
        for x in (left, right):
            classes[row, max(round(x) - 2, 0) : max(round(x) + 2, 0)] = 1
    a, b = path_ahead(classes, camera)
    assert abs(a * 20 + b * 400 - 2) < 0.3


def test_a_horizon_above_the_picture_does_not_wrap_to_the_bottom():
    camera = Camera(focal=400, height=1.5, horizon=-20, centre=256)
    classes = np.zeros((384, 512), np.uint8)
    classes[-1, 250:263] = 3  # too narrow for the path at the lowest row
    assert distance_ahead(classes, camera) is None


def test_a_video_that_cannot_be_written_is_an_error(tmp_path):
    a = SimpleNamespace(video=video(tmp_path / "v.mp4", 64, 48), out=str(tmp_path / "missing" / "x.mp4"))
    with pytest.raises(SystemExit, match="Cannot write"):
        save_video(a, lambda frame: frame)
    a.out = str(tmp_path / "x.mp4")
    save_video(a, lambda frame: frame)
    assert len(list(frames(a.out))) == 3


def test_a_photo_without_a_label_is_in_no_condition():
    assert not any(keep.any() for keep in condition_groups(["9999_a_2018-09-29--22-46-37_5_1.png"]).values())


def test_page_works_with_only_the_baseline_model(tmp_path):
    """The page must ask for a model that the server has."""
    page = (Path(__file__).parents[1] / "autopilot" / "page" / "app.js").read_text(encoding="utf-8")
    assert '"/models"' in page and '"exposure"' not in page
