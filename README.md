# Augmented Reality Lane Navigation (Portfolio)

Lightweight AR overlay for driver guidance: detect the road’s vanishing point and project a 3D arrow into the scene. This repo packages a Machine Vision course project for portfolio review.

Highlights

- Lane detection via HSV masks (yellow/white) and Canny edges
- Robust vanishing point from Hough line intersections
- Simple 2D Kalman filter to stabilize the estimate over time
- Perspective projection of an arrow overlay onto the road plane
- Works on images and videos via a small CLI

## Quick start (Windows PowerShell)

1) Create and activate a Python 3.10 environment.

```powershell
pip install pipenv
pipenv install
pipenv shell
```

2) Run on a video:

```powershell
python .\project.py --mode video --input .\highway1.mp4 --output .\out.avi
```

3) Or run on an image:

```powershell
python .\project.py --mode image --input .\frames\highway1_f100.png --output .\out.png
```

Add `--no-display` to disable the preview window when running headless.

## CLI options

- `--mode`  `video|image` (default: `video`)
- `--input` Path to input file
- `--output` Output path (defaults to `out.avi` for video, `out.png` for image)
- `--fov-x` Horizontal field of view in degrees (default: 66.4)
- `--fov-y` Vertical field of view in degrees (default: 52.5)
- `--no-display` Disable the preview window

## How it works (brief)

1) HSV masking for lane colors → edges via Canny → Hough line segments
2) Intersect line pairs in homogeneous coordinates; keep in-frame points and reject outliers
3) Smooth vanishing point with a 2D Kalman filter
4) Use FOV-derived intrinsics to project a 3D arrow polygon onto the image
