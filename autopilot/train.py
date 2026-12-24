"""Train. Run the same command again after a stop: training continues from the last finished epoch."""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data import Comma10k, list_images
from .model import UNet

HARD = Path(__file__).parents[1] / "docs" / "hard_train.csv"


def photo_weights(names):
    """How often to show each photo: dark 2 times, wet 3 times, dark and wet 6 times as often as the others."""
    with open(HARD, newline="") as f:
        hard = {r["name"]: r["condition"].split() for r in csv.DictReader(f)}
    return [(2 if "dark" in hard.get(n, ()) else 1) * (3 if "wet" in hard.get(n, ()) else 1) for n in names]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/comma10k")
    p.add_argument("--out", required=True, help="folder for this run, for example runs/baseline")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="use only the first N photos (quick test)")
    p.add_argument("--exposure-aug", action="store_true", help="also train on photos with a sudden light change")
    p.add_argument("--more-hard", action="store_true", help="show dark and wet photos more often")
    p.add_argument("--seed", type=int, default=0, help="use a new number to see how much the score changes by chance")
    p.add_argument("--weights-file", help="local ImageNet weights, if the download is blocked")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = list_images(a.data, "train")[: a.limit]
    # An epoch keeps the same length, so each model gets the same number of training steps.
    sampler = WeightedRandomSampler(photo_weights(names), len(names)) if a.more_hard else None
    loader = DataLoader(Comma10k(a.data, names, train=True, exposure_aug=a.exposure_aug), a.batch,
                        shuffle=sampler is None, sampler=sampler,
                        num_workers=a.workers, drop_last=True, pin_memory=device == "cuda", persistent_workers=a.workers > 0)
    if not len(loader):
        raise SystemExit(f"{len(names)} photos are too few for one batch of {a.batch}. Use a smaller --batch or a larger --limit.")
    last = out / "last.pt"
    saved = torch.load(last, map_location=device, weights_only=True) if last.exists() else None
    if saved and saved["args"] != run_settings(a):
        raise SystemExit(f"{last} was made with different settings: {saved['args']}. Use a new --out folder.")
    model = UNet(pretrained=saved is None, weights_file=a.weights_file).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, a.lr, total_steps=a.epochs * len(loader))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    start = 0
    if saved:
        for part, key in ((model, "model"), (optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
            part.load_state_dict(saved[key])
        start = saved["epoch"]
    print(f"{len(names)} photos, device {device}, start at epoch {start + 1} of {a.epochs}", flush=True)

    for epoch in range(start, a.epochs):
        torch.manual_seed(a.seed * 1000 + epoch)  # a resumed run gets a new photo order, not the order of epoch 1
        model.train()
        total, began = 0.0, time.time()
        for image, mask, _ in loader:
            image, mask = image.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = F.cross_entropy(model(image), mask)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
        row = {"epoch": epoch + 1, "train_loss": round(total / len(loader), 5), "seconds": round(time.time() - began)}
        print(json.dumps(row), flush=True)
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch + 1, "encoder": "efficientnet_b0", "args": run_settings(a)}
        torch.save(state, out / "last.tmp")
        (out / "last.tmp").replace(last)  # a stop during the save cannot damage the old checkpoint


def run_settings(a):
    return {k: getattr(a, k) for k in ("epochs", "batch", "lr", "limit", "exposure_aug", "more_hard", "seed")}


if __name__ == "__main__":
    main()
