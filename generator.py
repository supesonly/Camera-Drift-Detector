"""
Synthetic three-camera belt scanner frame generator.

Produces ~3000 frames per camera simulating an 8-hour shift.
Each frame: a textured belt surface warped through 3 fixed homographies,
with independent per-camera colour/exposure drift, sensor noise, and
occasional bad frames (blur, partial crop, dropout).

Ground-truth homographies are saved alongside the frames so the pipeline
can be validated.
"""

import os
import json
import math
import random
import argparse

import numpy as np
import cv2


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
FRAME_W, FRAME_H = 640, 480
NUM_FRAMES = 3000  # ~1 frame every ~9.6s of simulated time over 8h
NUM_CAMERAS = 3
BAD_FRAME_RATE = 0.03  # ~3% of frames are bad (~1.5/min at our rate)
NOISE_SIGMA = 12  # sensor noise std dev (0-255 scale)

# Ground-truth homographies: cam0 is "reference", cam1 and cam2 see the
# same scene through these transforms.  Moderate perspective + translation
# so features overlap well but views are clearly different.
H_01 = np.array([
    [0.95, 0.04, 30],
    [-0.03, 0.97, 20],
    [0.0001, 0.00005, 1.0]
], dtype=np.float64)

H_02 = np.array([
    [0.93, -0.05, -25],
    [0.04, 0.96, 15],
    [-0.00008, 0.0001, 1.0]
], dtype=np.float64)

# H_12 = H_02 @ inv(H_01) — derived, not independent
GROUND_TRUTH = {
    "H_01": H_01.tolist(),
    "H_02": H_02.tolist(),
}


# ---------------------------------------------------------------------------
# Scene: a textured belt surface with scattered shapes
# ---------------------------------------------------------------------------
def make_base_scene(w, h, rng):
    """Create a richly textured scene that feature detectors can latch onto."""
    img = np.full((h, w, 3), 180, dtype=np.uint8)  # grey belt

    # checkerboard underlay for structure
    sq = 40
    for r in range(0, h, sq):
        for c in range(0, w, sq):
            if (r // sq + c // sq) % 2 == 0:
                shade = rng.integers(140, 170)
                img[r:r+sq, c:c+sq] = shade

    # scatter random textured shapes (circles, rectangles, polygons)
    for _ in range(60):
        cx, cy = rng.integers(50, w-50), rng.integers(50, h-50)
        color = tuple(int(x) for x in rng.integers(30, 230, size=3))
        shape = rng.integers(0, 3)
        if shape == 0:
            radius = int(rng.integers(10, 40))
            cv2.circle(img, (cx, cy), radius, color, -1)
            cv2.circle(img, (cx, cy), radius, (0, 0, 0), 1)
        elif shape == 1:
            half_w, half_h = int(rng.integers(10, 50)), int(rng.integers(10, 50))
            cv2.rectangle(img, (cx-half_w, cy-half_h), (cx+half_w, cy+half_h), color, -1)
            cv2.rectangle(img, (cx-half_w, cy-half_h), (cx+half_w, cy+half_h), (0, 0, 0), 1)
        else:
            n_pts = int(rng.integers(3, 7))
            pts = np.array([(cx + int(rng.integers(-35, 35)),
                             cy + int(rng.integers(-35, 35))) for _ in range(n_pts)])
            cv2.fillPoly(img, [pts], color)
            cv2.polylines(img, [pts], True, (0, 0, 0), 1)

    # add small text-like marks for fine features
    for _ in range(20):
        x, y = int(rng.integers(20, w-20)), int(rng.integers(20, h-20))
        char = chr(rng.integers(65, 91))  # A-Z
        cv2.putText(img, char, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 + rng.random() * 0.5,
                    tuple(int(x) for x in rng.integers(0, 200, size=3)), 1)

    return img


# ---------------------------------------------------------------------------
# Per-camera colour/exposure drift
# ---------------------------------------------------------------------------
def apply_drift(img, frame_idx, num_frames, camera_id):
    """
    Apply realistic sensor drift that histogram equalization can't fully fix.

    Three effects that degrade feature matching over time:
    1. Spatially varying brightness (vignetting shift) — equalization handles
       uniform shifts but not gradients across the frame.
    2. Contrast reduction — sensor warming compresses dynamic range, making
       descriptors less distinctive even after equalization.
    3. Colour channel crosstalk — R bleeds into G/B differently per camera,
       changing which edges are visible in greyscale conversion.

    Camera 2 drifts ~2x harder. Drift is monotonic (sensors warm up, they
    don't cool back down during a shift).
    """
    t = frame_idx / num_frames  # 0..1 over the shift
    drift_scale = [1.0, 1.3, 2.4][camera_id]  # cam2 drifts hardest
    h, w = img.shape[:2]
    result = img.astype(np.float32)

    # --- 1. Spatially varying brightness (shifting vignette) ---
    # Center of vignette drifts per camera over the shift
    cx_offset = drift_scale * 0.15 * t  # fraction of width
    cy_offset = drift_scale * 0.1 * t * [1, -1, 0.5][camera_id]
    cx = 0.5 + cx_offset
    cy = 0.5 + cy_offset

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = xx / w - cx
    yy = yy / h - cy
    dist = np.sqrt(xx**2 + yy**2)

    # vignette strength grows with time
    vignette_strength = drift_scale * 0.6 * t
    vignette = 1.0 - vignette_strength * dist
    vignette = np.clip(vignette, 0.3, 1.0)
    result *= vignette[:, :, np.newaxis]

    # --- 2. Contrast reduction (dynamic range compression) ---
    # Push everything toward mid-grey as sensor warms
    contrast_loss = drift_scale * 0.35 * t  # 0 at start, up to 0.84 for cam2
    mid = 128.0
    result = mid + (result - mid) * (1.0 - contrast_loss)

    # --- 3. Colour shift (non-uniform across channels) ---
    # Different per camera so greyscale conversion sees different edges
    r_gain = 1.0 + drift_scale * 0.25 * t * [1.0, 0.5, -0.3][camera_id]
    g_gain = 1.0 + drift_scale * 0.15 * t * [-0.5, 1.0, 0.8][camera_id]
    b_gain = 1.0 + drift_scale * 0.20 * t * [0.3, -0.8, 1.0][camera_id]
    result[:, :, 2] *= r_gain  # R
    result[:, :, 1] *= g_gain  # G
    result[:, :, 0] *= b_gain  # B

    # --- 4. Slight blur from thermal focus drift ---
    blur_sigma = drift_scale * 1.5 * t
    if blur_sigma > 0.3:
        ksize = int(blur_sigma * 3) | 1  # must be odd
        ksize = max(ksize, 3)
        result = cv2.GaussianBlur(result, (ksize, ksize), blur_sigma)

    return np.clip(result, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Bad frames + noise
# ---------------------------------------------------------------------------
def make_bad_frame(img, rng):
    """Corrupt a frame: motion blur, partial crop, or dropout."""
    choice = rng.integers(0, 3)
    if choice == 0:
        # motion blur
        ksize = int(rng.integers(15, 35))
        kernel = np.zeros((ksize, ksize))
        kernel[ksize // 2, :] = 1.0 / ksize
        angle = float(rng.integers(-30, 30))
        M = cv2.getRotationMatrix2D((ksize/2, ksize/2), angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (ksize, ksize))
        kernel = kernel / (kernel.sum() + 1e-8)
        return cv2.filter2D(img, -1, kernel)
    elif choice == 1:
        # partial crop: black out a large region
        result = img.copy()
        side = rng.integers(0, 4)  # top/bottom/left/right
        amt = int(rng.integers(img.shape[0]//3, img.shape[0]*2//3))
        if side == 0:
            result[:amt, :] = 0
        elif side == 1:
            result[-amt:, :] = 0
        elif side == 2:
            result[:, :amt] = 0
        else:
            result[:, -amt:] = 0
        return result
    else:
        # dropout: mostly black with some noise
        return rng.integers(0, 30, size=img.shape, dtype=np.uint8)


def add_noise(img, sigma, rng):
    """Add Gaussian sensor noise."""
    noise = rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------
def generate(output_dir, num_frames=NUM_FRAMES, seed=42):
    rng = np.random.default_rng(seed)
    random.seed(seed)

    os.makedirs(output_dir, exist_ok=True)
    for cam in range(NUM_CAMERAS):
        os.makedirs(os.path.join(output_dir, f"cam{cam}"), exist_ok=True)

    # create base scene
    scene = make_base_scene(FRAME_W * 2, FRAME_H * 2, rng)

    # homographies: cam0 = identity crop, cam1 = H_01, cam2 = H_02
    # We warp the scene to each camera's viewpoint
    homographies = [np.eye(3, dtype=np.float64), H_01, H_02]

    # save ground truth
    gt = {
        "H_01": H_01.tolist(),
        "H_02": H_02.tolist(),
        "H_12": (H_02 @ np.linalg.inv(H_01)).tolist(),
        "num_frames": num_frames,
        "frame_size": [FRAME_W, FRAME_H],
        "bad_frame_rate": BAD_FRAME_RATE,
        "noise_sigma": NOISE_SIGMA,
    }
    with open(os.path.join(output_dir, "ground_truth.json"), "w") as f:
        json.dump(gt, f, indent=2)

    # save base scene for reference
    cv2.imwrite(os.path.join(output_dir, "base_scene.png"), scene)

    bad_frame_log = []

    for i in range(num_frames):
        # slight scene variation per frame (object moves a bit on belt)
        offset_x = int(20 * math.sin(2 * math.pi * i / 200))
        offset_y = int(10 * math.sin(2 * math.pi * i / 300))
        M_shift = np.float32([[1, 0, offset_x], [0, 1, offset_y]])
        shifted_scene = cv2.warpAffine(scene, M_shift,
                                        (scene.shape[1], scene.shape[0]))

        is_bad = [False, False, False]

        for cam in range(NUM_CAMERAS):
            # warp through this camera's homography
            frame = cv2.warpPerspective(shifted_scene, homographies[cam],
                                         (FRAME_W, FRAME_H),
                                         borderMode=cv2.BORDER_REPLICATE)

            # apply colour/exposure drift
            frame = apply_drift(frame, i, num_frames, cam)

            # bad frame?
            if rng.random() < BAD_FRAME_RATE:
                frame = make_bad_frame(frame, rng)
                is_bad[cam] = True

            # sensor noise (always)
            frame = add_noise(frame, NOISE_SIGMA, rng)

            # save
            fname = os.path.join(output_dir, f"cam{cam}", f"frame_{i:05d}.png")
            cv2.imwrite(fname, frame)

        if any(is_bad):
            bad_frame_log.append({"frame": i, "bad_cameras": [c for c, b in enumerate(is_bad) if b]})

        if (i + 1) % 500 == 0:
            print(f"  Generated {i+1}/{num_frames} frames")

    # save bad frame log
    with open(os.path.join(output_dir, "bad_frames.json"), "w") as f:
        json.dump(bad_frame_log, f, indent=2)

    print(f"Done. {num_frames} frames per camera in {output_dir}/")
    print(f"  Bad frames: {len(bad_frame_log)} frames affected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic camera streams")
    parser.add_argument("--output", default="data", help="Output directory")
    parser.add_argument("--frames", type=int, default=NUM_FRAMES, help="Number of frames")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    generate(args.output, args.frames, args.seed)
