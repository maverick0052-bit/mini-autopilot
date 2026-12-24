"""Score a model: cameras it knows or not, bright or dark photos, and sudden light changes."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .conditions import BRIGHT, DARK, brightness
from .data import CLASSES, SIZE, Comma10k, change_exposure, device_of, list_images, read_rgb, to_tensor
from .model import load

LABELS = Path(__file__).parents[1] / "docs" / "labels.csv"
STOPS = [-4, -3, -2, -1, 0, 1, 2, 3]


def confusion(pred, true):
    """Rows are the true class, columns are the predicted class."""
    n = len(CLASSES)
    return np.bincount(true.ravel() * n + pred.ravel(), minlength=n * n).reshape(n, n)


def iou(matrix):
    hit = np.diag(matrix).astype(float)
    union = matrix.sum(0) + matrix.sum(1) - hit
    return np.divide(hit, union, out=np.full(len(hit), np.nan), where=union > 0)


def summary(matrices, names, rounds=1000):
    """IoU for each class, and a 95% range from resampling whole cameras (photos from one camera are alike)."""
    if not len(names):
        return None
    devices = np.array([device_of(n) for n in names])
    groups = np.stack([matrices[devices == d].sum(0) for d in np.unique(devices)])
    rng = np.random.default_rng(0)
    draws = np.stack([iou(groups[rng.integers(len(groups), size=len(groups))].sum(0)) for _ in range(rounds)])
    low, high = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    score = iou(matrices.sum(0))
    return {"photos": len(names), "cameras": len(groups), "mean_iou": round(float(np.nanmean(score)), 4),
            "iou": {c: [round(float(v), 4) for v in (score[i], low[i], high[i])] for i, c in enumerate(CLASSES)}}


def condition_groups(names):
    """One condition for each photo, so that rain by day and rain at night stay apart. Unclear photos get none."""
    with open(LABELS, newline="") as f:
        labels = {r["name"]: r["condition"] for r in csv.DictReader(f)}
    found = [labels.get(n, "") for n in names]  # comma10k can have newer photos without a label
    found = np.array(["tunnel" if "tunnel" in c else c for c in found])
    return {g: found == g for g in ("clear day", "rain", "night", "night rain", "tunnel")}


@torch.inference_mode()
def score_split(model, root, names, device, batch, workers):
    out = np.zeros((len(names), len(CLASSES), len(CLASSES)), np.int64)
    for image, mask, index in DataLoader(Comma10k(root, names), batch, num_workers=workers):
        pred = model(image.to(device)).argmax(1).cpu().numpy()
        for p, m, i in zip(pred, mask.numpy(), index.numpy()):
            out[i] = confusion(p, m)
    return out


@torch.inference_mode()
def tunnel_shock(model, root, names, device):
    """The labels stay correct because only the light changes, so no new labels are necessary."""
    data = Comma10k(root, names)
    totals = np.zeros((len(STOPS), len(CLASSES), len(CLASSES)), np.int64)
    for i, name in enumerate(names):
        image = cv2.resize(read_rgb(Path(root) / "imgs" / name), SIZE, interpolation=cv2.INTER_AREA)
        mask = data[i][1].numpy()
        x = torch.stack([to_tensor(change_exposure(image, s, np.random.default_rng(i)) if s else image) for s in STOPS])
        for k, pred in enumerate(model(x.to(device)).argmax(1).cpu().numpy()):
            totals[k] += confusion(pred, mask)
    return {str(s): {c: round(float(v), 4) for c, v in zip(CLASSES, iou(t))} for s, t in zip(STOPS, totals)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/comma10k")
    p.add_argument("--run", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--shock-photos", type=int, default=300)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(Path(a.run) / "last.pt", device)

    result = {}
    for split in ("test_seen", "test_new"):
        names = list_images(a.data, split)[: a.limit]
        matrices = score_split(model, a.data, names, device, a.batch, a.workers)
        light = np.array([brightness(Path(a.data) / "imgs" / n) for n in names])
        result[split] = {"all": summary(matrices, names)}
        groups = {"bright": light >= BRIGHT, "dark": light < DARK}
        if split == "test_new":
            groups |= condition_groups(names)
            np.savez_compressed(Path(a.run) / "photos.npz", names=names, matrices=matrices)
        for group, keep in groups.items():
            result[split][group] = summary(matrices[keep], [n for n, k in zip(names, keep) if k])
    # Bright photos from new cameras, taken at even steps through the list.
    day = [n for n, level in zip(names, light) if level >= BRIGHT]
    step = max(1, len(day) // a.shock_photos)
    result["tunnel_shock_stops"] = tunnel_shock(model, a.data, day[::step][: a.shock_photos], device)
    text = json.dumps(result, indent=1)
    (Path(a.run) / "scores.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
