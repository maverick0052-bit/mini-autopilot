# Research: what exists, what is missing, what we add

Date: 22 December 2026. The search covered arXiv and web sources. It is not a full literature review.

Each gap has a status:

- **Measured**: we counted it in the data ourselves.
- **Supported**: a source that we read states it.
- **Unconfirmed**: we did not find earlier work, but we cannot prove that there is none.

## Words to know

- **Segmentation**: a network gives each pixel a class, for example road or lane line.
- **IoU** (intersection over union): how well the painted area and the correct area overlap. 0 is no overlap, 1 is perfect.
- **Split**: which photos the network learns from, and which photos test it.
- **Data leak**: the test contains things the network saw in training, so the score is too good.
- **Exposure stop**: one stop is two times more or less light.

## What exists

| Topic | Finding | Source |
|---|---|---|
| Data | comma10k has 9,888 road photos with masks, under the MIT license. The suggested test is "images ending with 9.png". A paper, an official split and a benchmark were promised, but the README still says that they will come later. | [comma10k](https://github.com/commaai/comma10k) |
| Baseline | A U-Net with an EfficientNet-B4 encoder gets a validation loss of 0.044 at full size (874 x 1164). The README gives no scores for night, rain or tunnels. | [comma10k-baseline](https://github.com/yassineyousfi/comma10k-baseline) |
| Use in papers | One 2025 report used 5,000 comma10k photos with a random 70/15/15 split and two classes. The parts we read give no separate night or rain score. | [arXiv 2505.12206](https://arxiv.org/abs/2505.12206) |
| Night is hardest | DeepLabv3+ trained on clear-weather photos scores 25.0 mean IoU at night, 50.0 in rain, 45.7 in fog and 42.0 in snow. A model trained on night photos gets 59.2 at night. | [ACDC, arXiv 2104.13395](https://arxiv.org/abs/2104.13395) |
| Bad weather is rare | The ACDC authors found that only 1,346 of 10,000 labeled BDD100K photos show fog, night, rain or snow. | [ACDC](https://arxiv.org/abs/2104.13395) |
| Leaks are real | More than 80% of nuScenes test samples are less than 5 m from a training sample. With a fair split, some map-drawing methods lose more than 45 mAP points. | [arXiv 2312.06420](https://arxiv.org/abs/2312.06420) |
| Leaks, newer | In NAVSIMv1, 89.6% of test scenes are within 4 m of a training scene. | [arXiv 2611.28177](https://arxiv.org/abs/2611.28177) |
| Fake weather misleads | Tests with synthetic noise, blur or fog do not predict how a model behaves in real weather and at night. | [arXiv 2612.05740](https://arxiv.org/abs/2612.05740) |
| Brightness changes help training | Skew and gamma changes made a segmentation model more robust to other light and camera angles. | [arXiv 1809.04730](https://arxiv.org/abs/1809.04730) |
| Knowing when to stop | Methods exist that set a separate limit for each weather type (for object detection) or for each group (for segmentation). | [arXiv 2611.04305](https://arxiv.org/abs/2611.04305), [arXiv 2610.35035](https://arxiv.org/abs/2610.35035) |
| Many cameras, one view | Lift-Splat-Shoot turns photos from any number of cameras into one top view. BEVFormer does it with attention and also uses time. | [arXiv 2008.05711](https://arxiv.org/abs/2008.05711), [arXiv 2203.17270](https://arxiv.org/abs/2203.17270) |
| Tesla | A blog summary of AI Day 2021 says that 8 cameras are corrected to one common virtual camera, then joined with attention into one "vector space". The summary gives no scores.. | [Summary by K. Chen](https://kimbochen.github.io/blog/2021/11/09/tesla-ai-day-vision.html) |

## Gaps

### 1. The usual comma10k test uses cameras that the network already knows. Status: Measured

Each file name contains a device id. With the usual rule ("ends with 9.png"), 977 photos are in the test. For 964 of them (98.7%), the same device also took training photos. 146 of them are even from the same drive as a training photo.

This overlap did not make our scores clearly too high. The baseline has a mean IoU of 0.885 on known cameras (722 photos) and 0.883 on new cameras (1,951 photos). Thus the overlap is real, but its effect is small for this model and data. The split is still useful, because it proves that the score is not from known cameras.

### 2. comma10k has no labels for night, rain or tunnels. Status: Measured

The files contain photos and masks only. Thus nobody can read a rain or tunnel score from them directly. The clock time in the file name does not solve this: among photos with an hour from 9 to 16, 471 of 4,104 have brightness below 60 out of 255, and many of those that we looked at show real night. Some devices probably recorded another time zone.

We labeled the 1,951 photos from the new cameras: `docs/labels.csv` gives the condition of each photo. 131 show rain or a wet road, 467 show night (some show both), and 32 show a tunnel or underpass. An AI model made these labels and no person checked them. The scores are in the README.

### 3. Tunnel mouths are not a test condition in the main bad-weather dataset. Status: Supported for ACDC, Unconfirmed in general

ACDC has fog, night, rain and snow. A tunnel mouth is different: the light changes suddenly, and the camera needs time to adapt. Our searches found many studies of human drivers at tunnel mouths, but no public segmentation benchmark for them.

### 4. Separate trust limits for road paint on a cheap dashcam. Status: Unconfirmed

The method exists (see the table). We did not find it used for "is this pixel safe road?" on comma10k. This is a new use of a known idea, not a new idea.

## What we add

| Element | What it does | State |
|---|---|---|
| **New-camera split** | Keeps all photos from 20% of the devices out of training. We score known and new cameras with the same model. | Built |
| **Light-shock test** | Changes the light of a labeled photo by -4 to +3 stops, as at a tunnel mouth. The road does not move, so the old mask stays correct and no new labels are necessary. | Built |
| **Condition scorecard** | Gives a score for each condition, never only one average. Each score has a 95% range from resampling whole cameras. | Built |
| **Trust light** | Shows green, yellow or red on the video, with a limit set for each condition on separate cameras. | Planned |
| **Two-camera view** | comma10k `imgs2` has normal and fisheye photos of the same moment. They can be a small, free version of Tesla's camera stitching. | Planned |
| **Distance ahead** | Gives metres to the vehicle ahead from one camera, with an error for each distance range. The method is known ([a 2026 study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13417391/) uses the same camera geometry). We use it with this small segmentation model, without more training. | Built |
| **Suggested path** | Draws a path from lane lines and road edges, and compares it with the path of a real driver. | Built |
| **Indian village roads** | Trains with rough, partial road outlines: the outline is road, and all other pixels keep the answer of the old model. Tests on drives in different places. | Built |

## A negative result

Dark and wet photos are only 25% of the training photos (1,608 of 6,403). We showed them more often, but this gave no proven gain in any condition, and lane lines became slightly worse. The README has the scores of both runs.

## Limits

- The light-shock test is synthetic. The paper in the table warns that synthetic tests can miss real failures. On 32 real tunnel photos, training with light changes gives no proven gain: road changes by +0.013, with a 95% range of -0.003 to 0.030.
- "Dark" means brightness below 40 out of 255. It is almost always night, but it also contains a few underpasses.
- Known and new cameras can also differ in scene difficulty. This can hide or create a small difference in score.
