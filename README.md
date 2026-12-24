# mini-autopilot

A small network looks at a dashcam photo and gives each pixel a class: road, lane line, vehicle or person, not drivable, or the driver's own car. It learns from [comma10k](https://github.com/commaai/comma10k), about 10,000 real dashcam photos with a mask for each one.

This is a learning project. Do not use it to control a car.

## Set up

1. Install Python 3.12 or 3.13 and git.
2. Download this project: select **Code**, then **Download ZIP**, and unpack it. Open a terminal in its folder.
3. Create an environment: `python -m venv .venv`, then activate it.
4. On Windows with an NVIDIA GPU, install PyTorch first: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
5. Install the other packages: `pip install -r requirements.txt`

The trained models are included. `runs/exposure/last.pt` is the final model, and `runs/india-later/last.pt` is the model for Indian roads.

To train or score a model, also get the photos (about 7 GB): `git clone --depth 1 https://github.com/commaai/comma10k data/comma10k`

## The page

Drop a dashcam photo or video on a page and see it painted. The page runs on your computer, and your files stay on it.

1. On Windows, open `start_page.bat`. On other systems, run `python -m autopilot.web`.
2. Drop a photo or a video on the page.

![The page with a painted photo of rain by day](docs/results/page.png)

- **The line:** drag it across the picture. The left side is the camera picture, and the right side is painted.
- **What it finds:** turn each colour on or off. Stripes show each pixel with a probability below 80% for its class.
- **Can you make it fail?** Add darkness, fog or rain by computer. The model paints the changed picture, and the page shows how many painted pixels keep their class.
- **How it works:** the picture and each class, one at a time.
- **Hardest moment:** bars above the position in a video show where the model was unsure.

The fog uses an estimated distance: a flat road and the lens and height of the comma10k cameras.

A video plays in real time, so the page can skip frames. To paint each frame, use `autopilot.paint`.

## Use

| Step | Command |
|---|---|
| Test the code | `python -m pytest -q` |
| Train | `python -m autopilot.train --out runs/baseline` |
| Train with sudden light changes | `python -m autopilot.train --out runs/my-exposure --exposure-aug` |
| Train with more dark and wet photos | `python -m autopilot.train --out runs/hard --more-hard` |
| Score | `python -m autopilot.evaluate --run runs/baseline` |
| Compare two scored models | `python -m autopilot.compare runs/baseline runs/exposure` |
| Paint a video | `python -m autopilot.paint my_drive.mp4 --show` |
| Paint a video, and miss fewer vehicles | `python -m autopilot.paint my_drive.mp4 --more-vehicles` |
| Write the distance ahead on a video | `python -m autopilot.distance my_drive.mp4 --height 1.2` |
| Draw a suggested path on a video | `python -m autopilot.steer my_drive.mp4 --height 1.2` |
| Test the distance | `python -m autopilot.check_distance` |
| Test the path | `python -m autopilot.check_path` |
| Count missed vehicles | `python -m autopilot.check_vehicles` |
| Prepare the Indian photos | `python -m autopilot.india prepare` |
| Teach the model Indian village roads | `python -m autopilot.india train --train-on later --out runs/my-india` |
| Test a model on Indian roads | `python -m autopilot.india test --run runs/india-later` |
| Open the drag-and-drop page | `python -m autopilot.web` |
| Make a before-and-after video from test photos | `python -m autopilot.demo` |

`paint` and `demo` use the model in `runs/exposure`. `demo` also needs its scores, so score that model first. The video shows random test photos for each condition, and then the photos with the lowest road score. Cover number plates and faces before you share it.

If training stops, run the same command again. It continues from the last finished epoch. The included models cannot continue training with `train`, so give your own run a new folder, as in the table.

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

**Rain, night and tunnels.** We labeled each photo from the new cameras. The table uses the same two models.

| Condition | Photos / cameras | Model | Mean IoU | Road | Lane lines | Vehicles and people |
|---|---|---|---|---|---|---|
| Day, dry | 1326 / 151 | baseline | 0.893 | 0.94 (0.94 to 0.95) | 0.69 (0.66 to 0.70) | 0.87 (0.86 to 0.88) |
| Day, dry | 1326 / 151 | exposure | 0.890 | 0.94 (0.94 to 0.95) | 0.67 (0.65 to 0.69) | 0.87 (0.86 to 0.88) |
| Day, rain or wet road | 86 / 59 | baseline | 0.860 | 0.92 (0.91 to 0.93) | 0.63 (0.57 to 0.68) | 0.81 (0.76 to 0.86) |
| Day, rain or wet road | 86 / 59 | exposure | 0.851 | 0.91 (0.89 to 0.93) | 0.61 (0.56 to 0.66) | 0.79 (0.73 to 0.85) |
| Night, dry | 407 / 93 | baseline | 0.869 | 0.92 (0.91 to 0.93) | 0.70 (0.68 to 0.73) | 0.78 (0.72 to 0.81) |
| Night, dry | 407 / 93 | exposure | 0.866 | 0.92 (0.91 to 0.93) | 0.70 (0.67 to 0.72) | 0.77 (0.72 to 0.80) |
| Night, rain or wet road | 45 / 29 | baseline | 0.830 | 0.88 (0.85 to 0.90) | 0.53 (0.44 to 0.61) | 0.81 (0.72 to 0.87) |
| Night, rain or wet road | 45 / 29 | exposure | 0.834 | 0.88 (0.86 to 0.90) | 0.54 (0.46 to 0.62) | 0.81 (0.73 to 0.86) |
| Tunnel or underpass | 32 / 23 | baseline | 0.875 | 0.90 (0.86 to 0.93) | 0.66 (0.59 to 0.71) | 0.87 (0.80 to 0.90) |
| Tunnel or underpass | 32 / 23 | exposure | 0.881 | 0.91 (0.88 to 0.93) | 0.66 (0.60 to 0.71) | 0.87 (0.81 to 0.90) |

"Day, dry" is every other photo by day, so it also has clouds, fog, snow and dusk. The photos with an unclear condition (37) and in a garage (18) are not in the table.

**Light-shock test.** This test makes 300 bright photos from new cameras darker or brighter by computer. One stop is two times more or less light. Each cell shows `baseline` → `exposure`.

| Stops | Road | Lane lines | Vehicles and people |
|---|---|---|---|
| -4 | 0.85 → 0.92 | 0.48 → 0.58 | 0.65 → 0.83 |
| -2 | 0.93 → 0.94 | 0.64 → 0.65 | 0.84 → 0.88 |
| 0 | 0.95 → 0.94 | 0.68 → 0.68 | 0.89 → 0.89 |
| 3 | 0.92 → 0.94 | 0.62 → 0.64 | 0.84 → 0.86 |

![Example predictions: original photo, baseline and exposure](docs/results/examples.png)

Blue is road, red is lane line, green is vehicle or person. Rows 1 to 4 are random test photos. Rows 5 and 6 are failures, selected because the baseline scored lowest on vehicles there: both models miss the truck.

**Final model.** We use `exposure`. It is slightly worse on lane lines, but it is much more stable when the light changes suddenly.

**A try that did not help.** `hard` shows dark and wet photos more often during training: dark 2 times, wet 3 times, dark and wet 6 times ([docs/hard_train.csv](docs/hard_train.csv)). "Dark" here means a mean brightness below 50 of 255. An AI model found the wet photos, and it can have missed some. We trained the normal recipe and this recipe two times each, with different random numbers. Each cell shows both runs.

| Condition | Photos | Road, normal | Road, `hard` | Lane, normal | Lane, `hard` |
|---|---|---|---|---|---|
| All new cameras | 1951 | 0.932 / 0.932 | 0.932 / 0.932 | 0.683 / 0.680 | 0.676 / 0.674 |
| Day, dry | 1326 | 0.941 / 0.941 | 0.941 / 0.941 | 0.685 / 0.682 | 0.676 / 0.674 |
| Day, rain or wet road | 86 | 0.919 / 0.911 | 0.915 / 0.913 | 0.630 / 0.625 | 0.627 / 0.623 |
| Night, dry | 407 | 0.919 / 0.918 | 0.920 / 0.919 | 0.705 / 0.702 | 0.700 / 0.697 |
| Night, rain or wet road | 45 | 0.879 / 0.875 | 0.881 / 0.881 | 0.530 / 0.541 | 0.532 / 0.551 |
| Tunnel or underpass | 32 | 0.897 / 0.919 | 0.908 / 0.912 | 0.658 / 0.663 | 0.659 / 0.655 |

There is no proven gain at night, in rain or in tunnels. Lane lines on all new cameras became slightly worse in both pairs: -0.007 (-0.011 to -0.003) and -0.006 (-0.008 to -0.004).

**Distance to the vehicle ahead.** `autopilot.distance` finds the lowest edge of the nearest vehicle or person in the path. It calculates the distance from the camera height, for a flat road. `--height` is the distance from the road to the camera, in metres. We compared it with laser-measured distances in 886 photos from 59 [KITTI](https://www.cvlibs.net/datasets/kitti/) drives (Germany, by day). The model did not train on KITTI. To repeat the test, put the KITTI object detection photos, labels, calibration files and mapping files in `data/kitti`.

| True distance | Photos | Vehicle found | Median error |
|---|---|---|---|
| Below 10 m | 30 | 29 | 31% (too far) |
| 10 to 20 m | 70 | 69 | 8% |
| 20 to 30 m | 124 | 121 | 6% |
| 30 to 45 m | 81 | 75 | 18% |
| 45 to 80 m | 40 | 33 | 25% |

- The video shows a number only from 10 to 45 m. At other distances it shows "under 10 m" or "over 45 m".
- In 91 of the 538 photos with a clear path, it gave a distance. In 52 of these, a labeled vehicle or person was close to the path. 37 others were distances of more than 45 m.
- One constant, the 0.2 m bumper height, comes from 47 other KITTI drives.
- KITTI gives the exact camera position. For your video, the horizon comes from the lane lines. On five [comma.ai videos](https://github.com/commaai/calib_challenge) with a known camera direction, it was 1 to 6 pixels wrong in a frame of 874 pixels. A wrong horizon, a hill or a wrong camera height makes the distance less accurate.
- It looks straight ahead. In a curve it can measure a vehicle in a different lane.

**Suggested path.** `autopilot.steer` draws a path that follows the lane lines and road edges, up to 20 m ahead. It is only a drawing. We compared it with the path that a real driver took in 32 [KITTI](https://www.cvlibs.net/datasets/kitti/raw_data.php) drives (GPS, Germany, by day). It drew a path in 981 of 1103 photos. In 855 of these, the driver continued for 30 m, so we could compare them. The constants come from 15 other drives. "Straight on" always points straight ahead. A bend is a place where the driver was 1 m or more to the side after 30 m.

| Place | Photos | Distance | Median error, path | Median error, straight on | More than 1 m wrong, path | More than 1 m wrong, straight on |
|---|---|---|---|---|---|---|
| Bend | 238 | 10 m | 0.16 m | 0.25 m | 8% | 11% |
| Bend | 238 | 20 m | 0.47 m | 0.94 m | 24% | 47% |
| Bend | 238 | 30 m | 1.12 m | 2.30 m | 55% | 100% |
| Straight | 617 | 10 m | 0.08 m | 0.05 m | 0% | 0% |
| Straight | 617 | 20 m | 0.19 m | 0.14 m | 4% | 0% |
| Straight | 617 | 30 m | 0.33 m | 0.26 m | 12% | 0% |

- In bends, the path cuts the error at 20 m and 30 m by about half, but it is slightly worse on straight roads.
- It does not know the route. It is wrong when the driver turns at a junction or changes lanes, and it often draws no path there.
- It does not stop for vehicles, people or traffic lights.
- To repeat the test, put the KITTI raw calibration files and synced drives in `data/kitti_raw/<date>/`.

**Fewer missed vehicles.** By default, a pixel gets its most probable class. `--more-vehicles` also accepts a vehicle when the model is only 20% sure. We set this limit on dark photos from other cameras, then tested it on the new cameras. "Missed" counts connected vehicle or person areas of 50 pixels or more, at 512 x 384.

| Test | Photos | Missed, default | Missed, `--more-vehicles` | False areas per photo |
|---|---|---|---|---|
| Day, dry | 1326 | 608 of 4362 | 323 of 4362 | 0.15 → 0.41 |
| Day, rain or wet road | 86 | 54 of 294 | 24 of 294 | 0.20 → 0.49 |
| Night, dry | 407 | 164 of 894 | 94 of 894 | 0.17 → 0.43 |
| Night, rain or wet road | 45 | 24 of 119 | 9 of 119 | 0.29 → 0.87 |
| Tunnel or underpass | 32 | 12 of 93 | 6 of 93 | 0.12 → 0.22 |

This is an exchange, not a free gain: it misses about half as many vehicles, but it makes about 2 to 3 times as many false areas. A second network, [YOLOX-m](https://github.com/Megvii-BaseDetection/YOLOX), was not a better solution: with it, 172 of 1058 night areas were still missed (198 without it), and false areas went from 0.18 to 0.52 per photo.

**Indian roads.** comma10k has no Indian roads. We used an [open dataset](https://doi.org/10.5281/zenodo.15869374) (Padmasali and Kumar, Manipal Academy of Higher Education, CC BY 4.0) with dashcam photos and road outlines from Karnataka. `exposure` is good on tar roads, but it misses many narrow, dusty village lanes. We trained it for 2000 more steps, and half of each batch was comma10k. We made two models: each one trained on one group of drives, and we tested it on the other group. The two groups are in different places.

| Tested on | Photos | Model | Outlined road found | Photos with less than 80% found |
|---|---|---|---|---|
| Later drives, more village lanes | 700 | exposure | 80.2% | 191 |
| Later drives, more village lanes | 700 | trained on the December drives | 90.3% | 82 |
| December drives, more main roads | 610 | exposure | 93.1% | 45 |
| December drives, more main roads | 610 | trained on the later drives | 95.6% | 21 |

- The new models do not find more road only because they paint more of the picture. In the rows of the outline, the part of the painted road that is in the outline did not decrease: 0.733 to 0.736, and 0.606 to 0.622.
- There is a small loss on the comma10k test with new cameras. Lane lines change by -0.005 and -0.007 IoU, and road by about -0.002. For this reason, `exposure` stays the default model. Use `--run runs/india-later` for Indian roads.
- All photos come from one dashcam in one region, on 7 days. The photos have no lane line or vehicle labels, no rain and almost no night. We do not know how the model does in other parts of India.
- The outlines are rough and often show only a part of the road. Read the scores as a comparison of models, not as an exact score.
- The training, validation and test folders of the dataset contain photos of the same moments. We did not use them. [docs/india.csv](docs/india.csv) has our two groups, without copies.
- To repeat the test, unpack the dataset in `data/india_source`.

**Speed.** `autopilot.paint` runs at about 21.7 frames per second on an RTX 5060 (three runs, 1164 x 874 video, with reading and saving).

What this shows:

- New cameras score almost the same as known cameras.
- Lane lines are the weakest class. Vehicles and people are much harder to find in dark photos.
- Rain at night is the hardest condition, mostly for lane lines: 0.53, against 0.69 by day on a dry road (`baseline`).
- Training with light changes helps a lot in simulated sudden darkness. In real tunnels the gain is not proven: road changes by +0.013, with a range of -0.003 to 0.030.
- On the same photos, the `exposure` model is slightly worse on lane lines: -0.010, with a range of -0.014 to -0.007. The other classes show no clear change.

Limits:

- An AI model labeled the conditions ([docs/labels.csv](docs/labels.csv)). A second look at 96 photos, by the same model, agreed on all but one (wet or dry). No person checked the labels.
- There are only 45 photos of rain at night and 32 of tunnels or underpasses, so those ranges are wide. Most tunnel photos show a short underpass, not a long tunnel.
- "Dark" means a mean brightness below 40 of 255, which is mostly night.
- `exposure` was trained one time. Two runs of the normal recipe differ by up to 0.02 in road score on the tunnel photos, so small differences can be chance.
- The `exposure` run stopped after epoch 17 and the `hard` run after epoch 5. Both continued later.

The full scores are in [docs/results](docs/results). The background and sources are in [docs/RESEARCH.md](docs/RESEARCH.md).

## Licence

The code has the [MIT licence](LICENSE). The trained models are for learning and research: their first weights learned from ImageNet, which is available for non-commercial research only. The photos, the font and the training data keep their own licences. [THIRD_PARTY.md](THIRD_PARTY.md) lists them.
