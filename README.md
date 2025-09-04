# Augmented Reality Lane Navigation (Portfolio)

Lightweight AR overlay for driver guidance: detect the road’s vanishing point and project a 3D arrow into the scene. This repo packages a Machine Vision course project for portfolio review.


https://github.com/user-attachments/assets/847e50d9-98cd-428c-9e47-58e85212c30c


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

2) Run

```powershell
python .\project.py 
```

## How it works (brief)

1) HSV masking for lane colors → edges via Canny → Hough line segments
2) Intersect line pairs in homogeneous coordinates; keep in-frame points and reject outliers
3) Smooth vanishing point with a 2D Kalman filter
4) Use FOV-derived intrinsics to project a 3D arrow polygon onto the image
