"""Compare two scored models on the same photos: the change in IoU for each condition, with a 95% range."""
import argparse
import json
from pathlib import Path

import numpy as np

from .data import CLASSES, device_of
from .evaluate import condition_groups, iou


def change(before, after, names, rounds=1000):
    """Both models get the same resampled cameras, so a hard camera does not hide a real change."""
    devices = np.array([device_of(n) for n in names])
    pairs = np.stack([[m[devices == d].sum(0) for m in (before, after)] for d in np.unique(devices)])
    rng = np.random.default_rng(0)

    def difference(rows):
        old, new = pairs[rows].sum(0)
        return iou(new) - iou(old)

    draws = np.stack([difference(rng.integers(len(pairs), size=len(pairs))) for _ in range(rounds)])
    low, high = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    score = difference(np.arange(len(pairs)))
    return {"photos": len(names), "cameras": len(pairs),
            "iou_change": {c: [round(float(v), 4) for v in (score[i], low[i], high[i])] for i, c in enumerate(CLASSES)}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("before")
    p.add_argument("after")
    a = p.parse_args()
    old, new = (np.load(Path(r) / "photos.npz") for r in (a.before, a.after))
    names = old["names"]
    if not np.array_equal(names, new["names"]):
        raise SystemExit("The two runs have scores for different photos. Run autopilot.evaluate again for both.")
    before, after = old["matrices"], new["matrices"]
    groups = {"all": np.ones(len(names), bool)} | condition_groups(names)
    text = json.dumps({g: change(before[k], after[k], names[k]) for g, k in groups.items() if k.any()}, indent=1)
    (Path(a.after) / "compare.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
