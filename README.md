# mini-autopilot

A small network looks at a dashcam photo and gives each pixel a class: road, lane line, vehicle or person, not drivable, or the driver's own car. It learns from [comma10k](https://github.com/commaai/comma10k), about 10,000 real dashcam photos with a mask for each one.

This is a learning project. Do not use it to control a car.

## Set up

1. Install Python 3.12 or 3.13 and git.
2. Create an environment: `python -m venv .venv`, then activate it.
3. On Windows with an NVIDIA GPU, install PyTorch first: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
4. Install the other packages: `pip install -r requirements.txt`
5. Get the photos (about 7 GB): `git clone --depth 1 https://github.com/commaai/comma10k data/comma10k`

## Use

| Step | Command |
|---|---|
| Test the code | `python -m pytest -q` |
| Train | `python -m autopilot.train --out runs/baseline` |
| Train with sudden light changes | `python -m autopilot.train --out runs/exposure --exposure-aug` |
| Score | `python -m autopilot.evaluate --run runs/baseline` |
| Paint a video | `python -m autopilot.paint my_drive.mp4 --run runs/baseline --show` |

If training stops, run the same command again. It continues from the last finished epoch.

## Results

IoU (intersection over union) measures how well the painted area matches the correct area. 1.0 is perfect. The numbers in brackets are the 95% range from resampling whole cameras.

Two models use the same settings: a U-Net with an EfficientNet-B0 encoder, 512 x 384 pixels, 20 epochs. `baseline` trains on normal photos. `exposure` also trains on photos with a sudden light change.

| Test | Photos / cameras | Model | Mean IoU | Road | Lane lines | Vehicles and people |
|---|---|---|---|---|---|---|
| Known cameras | 722 / 252 | baseline | 0.884 | 0.93 (0.93 to 0.94) | 0.68 (0.66 to 0.69) | 0.85 (0.83 to 0.87) |
| Known cameras | 722 / 252 | exposure | 0.884 | 0.93 (0.93 to 0.94) | 0.67 (0.65 to 0.69) | 0.85 (0.84 to 0.87) |
| New cameras | 1951 / 170 | baseline | 0.883 | 0.93 (0.93 to 0.94) | 0.68 (0.66 to 0.70) | 0.84 (0.82 to 0.86) |
| New cameras | 1951 / 170 | exposure | 0.880 | 0.93 (0.92 to 0.94) | 0.67 (0.65 to 0.69) | 0.84 (0.81 to 0.85) |
| New cameras, bright photos | 1092 / 148 | baseline | 0.889 | 0.94 (0.93 to 0.94) | 0.68 (0.66 to 0.70) | 0.86 (0.83 to 0.88) |
| New cameras, bright photos | 1092 / 148 | exposure | 0.886 | 0.94 (0.93 to 0.94) | 0.67 (0.65 to 0.69) | 0.86 (0.83 to 0.88) |
| New cameras, dark photos | 344 / 79 | baseline | 0.855 | 0.92 (0.91 to 0.93) | 0.71 (0.68 to 0.73) | 0.71 (0.63 to 0.77) |
| New cameras, dark photos | 344 / 79 | exposure | 0.856 | 0.92 (0.90 to 0.92) | 0.70 (0.67 to 0.72) | 0.72 (0.66 to 0.77) |

**Light-shock test.** This test makes 300 bright photos from new cameras darker or brighter by computer. One stop is two times more or less light. Each cell shows `baseline` → `exposure`.

| Stops | Road | Lane lines | Vehicles and people |
|---|---|---|---|
| -4 | 0.85 → 0.92 | 0.48 → 0.58 | 0.65 → 0.83 |
| -2 | 0.93 → 0.94 | 0.64 → 0.65 | 0.84 → 0.88 |
| 0 | 0.95 → 0.94 | 0.68 → 0.68 | 0.89 → 0.89 |
| 3 | 0.92 → 0.94 | 0.62 → 0.64 | 0.84 → 0.86 |

![Example predictions: original photo, baseline and exposure](docs/results/examples.png)

Blue is road, red is lane line, green is vehicle or person. Rows 1 to 4 are random test photos. Rows 5 and 6 are failures, selected because the baseline scored lowest on vehicles there: both models miss the truck.

**Speed.** `autopilot.paint` runs at about 21.7 frames per second on an RTX 5060 (three runs, 1164 x 874 video, with reading and saving).

What this shows:

- New cameras score almost the same as known cameras.
- Lane lines are the weakest class. Vehicles and people are much harder to find in dark photos.
- Training with light changes helps a lot in simulated sudden darkness. On normal photos, the two models are not clearly different.

Limits:

- Rain and real tunnels are not measured. comma10k has no labels for them.
- "Dark" means a mean brightness below 40 of 255, which is mostly night.
- Each model was trained one time. Small differences can be chance.
- The `exposure` run stopped after epoch 17 and continued later.

The full scores are in [docs/results](docs/results). The background and sources are in [docs/RESEARCH.md](docs/RESEARCH.md).
