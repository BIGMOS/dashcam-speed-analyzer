# Dashcam Speed Analyzer

Estimates the speed of the recording vehicle from dashcam footage using optical flow analysis. Overlays live speed in km/h and mph directly onto the video.

## Requirements

- Python 3.8+
- OpenCV and NumPy

```
pip install opencv-python numpy
```

## Usage

```
python speed.py --video dashcam.mp4 --display
python speed.py --video dashcam.mp4 --display --output-video out.mp4
python speed.py --video dashcam.mp4 --output-csv results.csv
```

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--video` | *(required)* | Path to dashcam video file |
| `--calibration` | `0.05` | Meters per pixel calibration factor |
| `--smooth` | `15` | Rolling average window in frames |
| `--focus` | `0.6` | Fraction of frame height to analyze from bottom |
| `--display` | off | Show live speed overlay window while processing |
| `--display-size` | `960x540` | Max display window size (WxH) |
| `--output-video` | none | Save annotated video with speed overlay |
| `--output-csv` | none | Save per-frame speed data to CSV |

Press **Q** to quit the display window early.

## Calibration

The `--calibration` value (meters per pixel) is the key parameter for accuracy.

1. Pause the video on a frame with a known distance marker (e.g. lane markings are ~10 m long).
2. Count how many pixels that distance spans.
3. Set `--calibration` to `real_length / pixel_count` (e.g. `10 / 200 = 0.05`).

Alternatively, drive at a known GPS speed briefly and adjust the value until the output matches.

## How It Works

1. Extracts frames from the video
2. Detects feature points (corners, edges) in each frame
3. Tracks those points using Lucas-Kanade optical flow
4. Computes average pixel displacement between frames
5. Converts displacement → real-world speed using the calibration factor
6. Smooths the speed signal with a rolling average
