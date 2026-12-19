# Drone Tracking Prototype

2nd-year coursework prototype (Computer Science) for detecting and tracking a drone in pre-recorded video clips, computing frame-center deviation, and plotting trajectory charts.

## Overview

* Threshold-based segmentation and contour shape filtering (area & circularity)
* Kalman filter state prediction for short-term position estimation
* Optional OpenCV CSRT tracker initialization and frame-by-frame overlay
* Moving-average trajectory smoothing and X/Y deviation plots via Matplotlib

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install opencv-contrib-python numpy matplotlib
```

## Usage

Quick run from an IDE (edit `VIDEO_PATH` at the top of the script):

```python
VIDEO_PATH = "Відео 2.mp4"
```

Or via CLI:

```bash
python tracker.py --video "Відео 1.mp4"
python tracker.py --video "Відео 2.mp4" --threshold 180 --no-plot
```

## Limitations

* Academic prototype tested on a small set of local sample videos.
* Fixed brightness/circularity thresholds can degrade under glare, clouds, or heavy occlusion.
* `cv2.TrackerCSRT_create` availability depends on the installed `opencv-contrib-python` build.