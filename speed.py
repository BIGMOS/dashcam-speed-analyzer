"""
Dashcam Vehicle Speed Analyzer
================================
Estimates the speed of the recording vehicle using optical flow analysis
of a dashcam video.

Requirements:
    pip install opencv-python numpy

Usage:
    python dashcam_speed_analyzer.py --video dashcam.mp4
    python dashcam_speed_analyzer.py --video dashcam.mp4 --calibration 0.05 --output report.csv

How it works:
    1. Extracts frames from the video
    2. Detects feature points (corners, edges) in each frame
    3. Tracks those points to the next frame using Lucas-Kanade optical flow
    4. Computes the average pixel displacement between frames
    5. Converts pixel displacement → real-world speed using a calibration factor
    6. Smooths the speed signal with a rolling average

Calibration:
    The --calibration value (meters per pixel) is the key parameter.
    Default is an estimate; for accuracy, measure a known object in the video
    (e.g., a lane marking is ~10m long) and calculate: real_length / pixel_length.
    You can also use --calibration-mode to interactively set it.

Output:
    - Prints per-second speed to the console
    - Optionally saves a CSV with timestamp, raw speed, and smoothed speed
    - Optionally saves an annotated video with speed overlay
"""

import cv2
import numpy as np
import argparse
import csv
import sys
from pathlib import Path


# ── Optical flow parameters ──────────────────────────────────────────────────
LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)

FEATURE_PARAMS = dict(
    maxCorners=300,
    qualityLevel=0.01,
    minDistance=10,
    blockSize=7,
)

# ── Helpers ───────────────────────────────────────────────────────────────────

def pixel_displacement_to_speed(displacement_px, fps, calibration_mpp):
    """
    Convert mean pixel displacement per frame into speed in km/h.

    Args:
        displacement_px: mean pixel movement between consecutive frames
        fps:             frames per second of the video
        calibration_mpp: meters represented by one pixel (at typical road distance)

    Returns:
        Speed in km/h
    """
    meters_per_frame = displacement_px * calibration_mpp
    meters_per_second = meters_per_frame * fps
    kmh = meters_per_second * 3.6
    return kmh


def rolling_average(values, window=5):
    """Compute a simple rolling (moving) average."""
    if len(values) < window:
        return values[:]
    result = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        result.append(np.mean(values[start:i + 1]))
    return result


def draw_speed_overlay(frame, speed_kmh, smoothed_kmh, timestamp_s):
    """Burn speed and timestamp onto a video frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Semi-transparent black bar at bottom
    cv2.rectangle(overlay, (0, h - 70), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    speed_text = f"Speed: {smoothed_kmh:.1f} km/h  ({smoothed_kmh / 1.60944:.1f} mph)"
    time_text = f"Time: {int(timestamp_s // 60):02d}:{timestamp_s % 60:05.2f}"

    cv2.putText(frame, speed_text, (20, h - 40),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 100), 2, cv2.LINE_AA)
    cv2.putText(frame, time_text, (20, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    return frame


# ── Core analysis ─────────────────────────────────────────────────────────────

def analyze_video(video_path, calibration_mpp, smooth_window, save_csv,
                  save_video, focus_region, display=False, display_size=(960, 540)):
    """
    Main analysis loop.

    Args:
        video_path      : path to input dashcam video
        calibration_mpp : meters per pixel calibration factor
        smooth_window   : number of frames to average for smoothing
        save_csv        : output CSV path or None
        save_video      : output video path or None
        focus_region    : fraction of frame height to use (0.0–1.0),
                          e.g. 0.5 uses only the bottom half (road surface)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s = total_frames / fps

    print(f"\n{'='*55}")
    print(f"  Dashcam Speed Analyzer")
    print(f"{'='*55}")
    print(f"  File      : {video_path}")
    print(f"  FPS       : {fps:.2f}")
    print(f"  Frames    : {total_frames}")
    print(f"  Duration  : {duration_s:.1f}s  ({duration_s/60:.1f} min)")
    print(f"  Resolution: {width}x{height}")
    print(f"  Calibration: {calibration_mpp:.5f} m/px")
    print(f"{'='*55}\n")

    # Optional video writer
    writer = None
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_video), fourcc, fps, (width, height))

    # Focus region: only track features in a horizontal band (avoids sky/hood)
    y_start = int(height * (1.0 - focus_region))
    y_end   = height

    ret, prev_frame = cap.read()
    if not ret:
        sys.exit("[ERROR] Could not read first frame.")

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    prev_roi  = prev_gray[y_start:y_end, :]

    # Detect initial features
    prev_pts = cv2.goodFeaturesToTrack(prev_roi, mask=None, **FEATURE_PARAMS)
    if prev_pts is not None:
        prev_pts[:, 0, 1] += y_start   # offset y back to full-frame coords

    frame_speeds = []   # raw speed per frame (km/h)
    csv_rows     = []   # (timestamp_s, raw_kmh, smooth_kmh)

    frame_idx = 1
    redetect_interval = int(fps * 2)   # re-detect features every 2 seconds

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray     = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        timestamp_s = frame_idx / fps

        speed_kmh = 0.0

        if prev_pts is not None and len(prev_pts) > 5:
            # Track features with Lucas-Kanade optical flow
            curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, prev_pts, None, **LK_PARAMS
            )

            good_prev = prev_pts[status == 1]
            good_curr = curr_pts[status == 1]

            if len(good_prev) > 2:
                # Displacement magnitude for each tracked point
                deltas = np.linalg.norm(good_curr - good_prev, axis=1)

                # Reject outliers (top 10% — blown-out points, reflections)
                threshold = np.percentile(deltas, 90)
                deltas = deltas[deltas <= threshold]

                mean_disp = float(np.mean(deltas)) if len(deltas) else 0.0
                speed_kmh = pixel_displacement_to_speed(mean_disp, fps, calibration_mpp)

            prev_pts = good_curr.reshape(-1, 1, 2)
        else:
            prev_pts = None

        frame_speeds.append(speed_kmh)
        smoothed = rolling_average(frame_speeds, smooth_window)
        smooth_kmh = smoothed[-1]

        # Periodically re-detect features so we don't lose track
        if frame_idx % redetect_interval == 0 or prev_pts is None or len(prev_pts) < 20:
            roi = gray[y_start:y_end, :]
            new_pts = cv2.goodFeaturesToTrack(roi, mask=None, **FEATURE_PARAMS)
            if new_pts is not None:
                new_pts[:, 0, 1] += y_start
                prev_pts = new_pts

        # Per-second console output
        if frame_idx % int(fps) == 0:
            sec = int(timestamp_s)
            print(f"  [{int(sec//60):02d}:{sec%60:02d}]  "
                  f"Speed: {smooth_kmh:6.1f} km/h  "
                  f"({smooth_kmh/1.60944:5.1f} mph)")

        # CSV row
        csv_rows.append((round(timestamp_s, 3), round(speed_kmh, 2), round(smooth_kmh, 2)))

        # Annotated video frame
        if writer or display:
            frame = draw_speed_overlay(frame, speed_kmh, smooth_kmh, timestamp_s)
            if writer:
                writer.write(frame)
            if display:
                screen_w, screen_h = display_size
                scale = min(screen_w / frame.shape[1], screen_h / frame.shape[0], 1.0)
                if scale < 1.0:
                    disp = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
                else:
                    disp = frame
                cv2.imshow("Speed Analyzer", disp)
                if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF == ord("q"):
                    break

        prev_gray = gray
        frame_idx += 1

    cap.release()
    if writer:
        writer.release()
    if display:
        cv2.destroyAllWindows()

    # ── Summary ──────────────────────────────────────────────────────────────
    all_smoothed = [r[2] for r in csv_rows]
    valid = [s for s in all_smoothed if s > 1.0]   # filter near-zero (stopped)

    print(f"\n{'='*55}")
    print(f"  RESULTS")
    print(f"{'='*55}")
    if valid:
        print(f"  Average speed  : {np.mean(valid):.1f} km/h  ({np.mean(valid)/1.60944:.1f} mph)")
        print(f"  Max speed      : {max(valid):.1f} km/h  ({max(valid)/1.60944:.1f} mph)")
        print(f"  Min speed (moving): {min(valid):.1f} km/h  ({min(valid)/1.60944:.1f} mph)")
    else:
        print("  No significant motion detected — check calibration value.")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    if save_csv:
        with open(save_csv, "w", newline="") as f:
            writer_csv = csv.writer(f)
            writer_csv.writerow(["timestamp_s", "speed_kmh_raw", "speed_kmh_smoothed",
                                  "speed_mph_smoothed"])
            for ts, raw, sm in csv_rows:
                writer_csv.writerow([ts, raw, sm, round(sm / 1.60944, 2)])
        print(f"\n  CSV saved  → {save_csv}")

    if save_video:
        print(f"  Video saved → {save_video}")

    print(f"{'='*55}\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Estimate dashcam vehicle speed via optical flow.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Calibration guide:
  The default calibration (0.05 m/px) suits a typical 1080p forward-facing
  dashcam filming at ~10–15 m ahead. For better accuracy:

  1. Pause the video on a frame with a known distance marker
     (e.g. lane lines are ~10 m long in many countries).
  2. Count pixels: how many pixels does that 10 m span?
  3. Set --calibration to  10 / <pixel_count>
     e.g.  10m / 200px = 0.05 m/px

  Alternatively, drive at a known GPS speed briefly, check the output,
  and scale the calibration factor until the numbers match.
        """,
    )
    p.add_argument("--video",        required=True,       help="Path to dashcam video file")
    p.add_argument("--calibration",  type=float, default=0.05,
                   help="Meters per pixel (default: 0.05). See calibration guide below.")
    p.add_argument("--smooth",       type=int,   default=15,
                   help="Rolling average window in frames (default: 15)")
    p.add_argument("--focus",        type=float, default=0.6,
                   help="Fraction of frame height to analyze from bottom (default: 0.6)")
    p.add_argument("--output-csv",   default=None,        help="Save results to CSV file")
    p.add_argument("--output-video", default=None,        help="Save annotated video file")
    p.add_argument("--display",      action="store_true", help="Show live speed overlay window while processing")
    p.add_argument("--display-size", default="960x540",   help="Max display window size WxH (default: 960x540)")
    return p.parse_args()


def main():
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        sys.exit(f"[ERROR] Video file not found: {video_path}")

    analyze_video(
        video_path      = video_path,
        calibration_mpp = args.calibration,
        smooth_window   = args.smooth,
        save_csv        = args.output_csv,
        save_video      = args.output_video,
        focus_region    = args.focus,
        display         = args.display,
        display_size    = tuple(int(x) for x in args.display_size.lower().split("x")),
    )


if __name__ == "__main__":
    main()