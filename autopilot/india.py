"""Teach the model Indian village roads, and test it on drives that it did not train on."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from .data import CLASSES, PALETTE, SIZE, Comma10k, list_images, read_rgb, to_tensor
from .model import load

# One row for each photo without its copies. The December drives and the later drives are in different places.
PHOTOS = Path(__file__).parents[1] / "docs" / "india.csv"
ROAD, LANE, MOVABLE = (CLASSES.index(c) for c in ("road", "lane", "movable"))


def photos(drives=None):
    with open(PHOTOS, newline="") as f:
        return [r["name"] for r in csv.DictReader(f) if drives in (None, r["drives"])]


def read(folder, name):
    """A photo without its black side bars, in the shape that the model uses, and the area inside the road outline."""
    path = next(Path(folder).rglob(name))
    rgb = read_rgb(path)
    height, width = rgb.shape[:2]
    bright = np.flatnonzero(rgb[height // 6 : height * 2 // 3].max((0, 2)) > 40)  # the stamp at the bottom is no use here
    left, right = bright[0], bright[-1] + 1
    road = np.zeros(SIZE[::-1], np.uint8)
    for line in (path.parents[1] / "labels" / name).with_suffix(".txt").read_text().splitlines():
        points = np.array(line.split()[1:], float).reshape(-1, 2)
        points[:, 0] = (points[:, 0] * width - left) / (right - left)
        cv2.fillPoly(road, [(points * SIZE).round().astype(np.int32)], 1)
    return cv2.resize(rgb[:, left:right], SIZE, interpolation=cv2.INTER_AREA), road > 0


def teach(classes, road):
    """The outlines show only a part of the road, so all other pixels keep the answer of the old model."""
    return np.where(road & (classes != LANE) & (classes != MOVABLE), ROAD, classes)


def counts(classes, road):
    """Outlined road, the part of it that was found, and all road found in the same rows as the outline."""
    found = (classes == ROAD) | (classes == LANE)
    rows = road.any(1)
    return road.sum(), (road & found).sum(), found[rows].sum()


@torch.inference_mode()
def predict(model, device, rgb):
    return model(to_tensor(rgb)[None].to(device))[0].argmax(0).cpu().numpy()


def prepare(a, model, device):
    """Save the photos and their new masks in the comma10k format."""
    for part in ("imgs", "masks"):
        (Path(a.data) / part).mkdir(parents=True, exist_ok=True)
    for name in photos():
        rgb, road = read(a.source, name)
        mask = PALETTE[teach(predict(model, device, rgb), road)]
        for part, image in (("imgs", rgb), ("masks", mask)):
            cv2.imwrite(str((Path(a.data) / part / name).with_suffix(".png")), image[..., ::-1])


def train(a, model, device):
    """Half of each batch is comma10k, so that the model does not forget it."""
    names = {a.comma: list_images(a.comma, "train"), a.data: [Path(n).stem + ".png" for n in photos(a.train_on)]}
    data = ConcatDataset([Comma10k(root, n, train=True, exposure_aug=True) for root, n in names.items()])
    torch.manual_seed(0)
    sampler = WeightedRandomSampler([1 / len(n) for n in names.values() for _ in n], a.steps * 16)
    optimizer = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, a.lr, total_steps=a.steps)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    model.train()
    for step, (image, mask, _) in enumerate(DataLoader(data, 16, sampler=sampler, num_workers=a.workers), 1):
        with torch.autocast(device, enabled=device == "cuda"):
            loss = F.cross_entropy(model(image.to(device)), mask.to(device))
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if step % 100 == 0:
            print(f"step {step} of {a.steps}, loss {loss.item():.4f}", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "encoder": "efficientnet_b0"}, Path(a.out) / "last.pt")


def test(a, model, device):
    for drives in ("december", "later"):
        rows = np.array([counts(predict(model, device, rgb), road)
                         for rgb, road in (read(a.source, n) for n in photos(drives))])
        outlined, hit, found = rows.sum(0)
        print(f"{drives}: {len(rows)} photos, {hit / outlined:.3f} of the outlined road found, "
              f"{hit / found:.3f} of the found road is in the outline, "
              f"{(rows[:, 1] < 0.8 * rows[:, 0]).sum()} photos with less than 80% found")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["prepare", "train", "test"])
    p.add_argument("--source", default="data/india_source", help="the unpacked dataset")
    p.add_argument("--data", default="data/india", help="the prepared photos")
    p.add_argument("--comma", default="data/comma10k")
    p.add_argument("--run", default="runs/exposure", help="the model to start from or to test")
    p.add_argument("--train-on", choices=["december", "later"], help="default: all drives")
    p.add_argument("--out", default="runs/india")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    {"prepare": prepare, "train": train, "test": test}[a.step](a, load(Path(a.run) / "last.pt", device), device)


if __name__ == "__main__":
    main()
