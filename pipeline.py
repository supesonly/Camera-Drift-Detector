"""
Registration pipeline: feature matching, homography estimation, drift detection.

Strategy: sliding-window homography.
- Re-estimate homography every frame using ORB features + RANSAC.
- Maintain a rolling window of the last N good homographies.
- Use the median homography from the window as the "current" estimate.
- This smooths jitter from noisy frames while still tracking real drift.
- Bad frames (too few matches or too high inlier ratio) are detected and
  excluded from the window — the last good estimate carries forward.

The tolerance is a single reprojection-error threshold in pixels, applied
uniformly across all three camera pairs and all frames.
"""

import os
import json
import glob
import argparse

import numpy as np
import cv2


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MIN_MATCHES = 15          # below this, frame is "bad" for this pair
RANSAC_THRESH = 5.0       # RANSAC reprojection threshold
INLIER_FLOOR = 0.25       # min inlier ratio to accept a homography
WINDOW_SIZE = 30           # rolling window for homography smoothing
DRIFT_TOLERANCE = 8.0      # reprojection error threshold in pixels
ORB_FEATURES = 2000        # ORB keypoints to detect

CAMERA_PAIRS = [(0, 1), (0, 2), (1, 2)]


# ---------------------------------------------------------------------------
# Feature matching
# ---------------------------------------------------------------------------
def match_features(img1, img2):
    """
    Detect ORB features, match with BFMatcher + ratio test.
    Returns matched keypoint coordinates in both images.
    """
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)

    # convert to grey for detection
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if len(img1.shape) == 3 else img1
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if len(img2.shape) == 3 else img2

    # CLAHE: adaptive equalization helps with drift but can't fully
    # compensate spatially varying illumination or contrast loss
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g1 = clahe.apply(g1)
    g2 = clahe.apply(g2)

    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)

    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return None, None, None, None

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(des1, des2, k=2)

    # ratio test
    good = []
    for m_pair in raw_matches:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

    if len(good) < MIN_MATCHES:
        return None, None, None, None

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

    return pts1, pts2, kp1, kp2


# ---------------------------------------------------------------------------
# Homography estimation
# ---------------------------------------------------------------------------
def estimate_homography(pts1, pts2):
    """Estimate homography with RANSAC. Returns H and inlier mask, or None."""
    if pts1 is None or len(pts1) < 4:
        return None, None, 0.0

    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, RANSAC_THRESH)
    if H is None or mask is None:
        return None, None, 0.0

    inlier_ratio = mask.sum() / len(mask)
    return H, mask, inlier_ratio


def compute_reprojection_error(pts1, pts2, H, mask=None):
    """Mean reprojection error for inlier points."""
    if H is None or pts1 is None:
        return float('inf')

    if mask is not None:
        inliers = mask.ravel().astype(bool)
        pts1 = pts1[inliers]
        pts2 = pts2[inliers]

    if len(pts1) == 0:
        return float('inf')

    # project pts1 through H
    ones = np.ones((len(pts1), 1), dtype=np.float32)
    pts1_h = np.hstack([pts1, ones])
    projected = (H @ pts1_h.T).T
    projected = projected[:, :2] / (projected[:, 2:3] + 1e-10)

    errors = np.sqrt(np.sum((projected - pts2) ** 2, axis=1))
    return float(np.mean(errors))


def compute_gt_reprojection_error(H_estimated, H_gt, frame_w, frame_h):
    """
    Measure how far the estimated homography is from ground truth
    by projecting corner + center points and measuring displacement.
    """
    test_pts = np.float32([
        [frame_w * 0.25, frame_h * 0.25],
        [frame_w * 0.75, frame_h * 0.25],
        [frame_w * 0.75, frame_h * 0.75],
        [frame_w * 0.25, frame_h * 0.75],
        [frame_w * 0.5, frame_h * 0.5],
    ])

    ones = np.ones((len(test_pts), 1), dtype=np.float32)
    pts_h = np.hstack([test_pts, ones])

    proj_est = (H_estimated @ pts_h.T).T
    proj_est = proj_est[:, :2] / (proj_est[:, 2:3] + 1e-10)

    proj_gt = (H_gt @ pts_h.T).T
    proj_gt = proj_gt[:, :2] / (proj_gt[:, 2:3] + 1e-10)

    errors = np.sqrt(np.sum((proj_est - proj_gt) ** 2, axis=1))
    return float(np.mean(errors))


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class SlidingWindowHomography:
    """Maintains a rolling window of good homographies for one camera pair."""

    def __init__(self, window_size=WINDOW_SIZE):
        self.window_size = window_size
        self.window = []
        self.last_good = None

    def update(self, H, inlier_ratio):
        """Add a homography if it passes quality checks. Returns current best."""
        if H is not None and inlier_ratio >= INLIER_FLOOR:
            self.window.append(H.copy())
            if len(self.window) > self.window_size:
                self.window.pop(0)
            self.last_good = H.copy()

        if not self.window:
            return None

        # median of the window elements
        stacked = np.array(self.window)
        return np.median(stacked, axis=0)


def run_pipeline(data_dir, output_path="results.json"):
    """Run the full pipeline on generated data."""

    # load ground truth
    with open(os.path.join(data_dir, "ground_truth.json")) as f:
        gt = json.load(f)

    H_gt = {
        (0, 1): np.array(gt["H_01"]),
        (0, 2): np.array(gt["H_02"]),
        (1, 2): np.array(gt["H_12"]),
    }

    frame_w, frame_h = gt["frame_size"]
    num_frames = gt["num_frames"]

    # init sliding windows
    windows = {pair: SlidingWindowHomography() for pair in CAMERA_PAIRS}

    results = {
        "num_frames": num_frames,
        "tolerance": DRIFT_TOLERANCE,
        "frame_size": [frame_w, frame_h],
        "frames": [],
    }

    for i in range(num_frames):
        frame_result = {"frame": i, "pairs": {}}

        # load frames
        imgs = {}
        for cam in range(3):
            path = os.path.join(data_dir, f"cam{cam}", f"frame_{i:05d}.png")
            imgs[cam] = cv2.imread(path)

        for pair in CAMERA_PAIRS:
            c1, c2 = pair
            pair_key = f"{c1}_{c2}"

            # match features
            pts1, pts2, kp1, kp2 = match_features(imgs[c1], imgs[c2])

            # estimate homography
            H, mask, inlier_ratio = estimate_homography(pts1, pts2)

            # update sliding window
            current_H = windows[pair].update(H, inlier_ratio)

            # compute errors
            if current_H is not None:
                reproj_error = compute_reprojection_error(pts1, pts2, current_H, mask)
                gt_error = compute_gt_reprojection_error(current_H, H_gt[pair], frame_w, frame_h)
            else:
                reproj_error = float('inf')
                gt_error = float('inf')

            is_bad_frame = bool(pts1 is None or inlier_ratio < INLIER_FLOOR)
            is_flagged = bool(reproj_error > DRIFT_TOLERANCE)

            frame_result["pairs"][pair_key] = {
                "num_matches": 0 if pts1 is None else len(pts1),
                "inlier_ratio": round(inlier_ratio, 3),
                "reproj_error": round(reproj_error, 3) if reproj_error != float('inf') else None,
                "gt_error": round(gt_error, 3) if gt_error != float('inf') else None,
                "bad_frame": is_bad_frame,
                "flagged": is_flagged,
            }

            # save match visualization for sampled frames
            if i % 100 == 0 and pts1 is not None and mask is not None:
                match_pts = {
                    "pts1": pts1.tolist(),
                    "pts2": pts2.tolist(),
                    "inliers": [int(x) for x in mask.ravel()],
                }
                frame_result["pairs"][pair_key]["match_points"] = match_pts

        results["frames"].append(frame_result)

        if (i + 1) % 500 == 0:
            # count flags so far
            flagged = sum(1 for fr in results["frames"]
                         for p in fr["pairs"].values() if p["flagged"])
            print(f"  Processed {i+1}/{num_frames} frames ({flagged} flags so far)")

    # save results
    with open(output_path, "w") as f:
        json.dump(results, f)

    # summary
    total_flags = sum(1 for fr in results["frames"]
                      for p in fr["pairs"].values() if p["flagged"])
    total_bad = sum(1 for fr in results["frames"]
                    for p in fr["pairs"].values() if p["bad_frame"])
    print(f"\nDone. {num_frames} frames processed.")
    print(f"  Flagged: {total_flags} pair-frames")
    print(f"  Bad frames detected: {total_bad} pair-frames")
    print(f"  Results saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run registration pipeline")
    parser.add_argument("--data", default="data", help="Data directory")
    parser.add_argument("--output", default="results.json", help="Output JSON path")
    args = parser.parse_args()
    run_pipeline(args.data, args.output)
