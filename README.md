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

Not measured yet.
