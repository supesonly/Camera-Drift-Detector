# DECISIONS

## Mapping maintenance strategy

**Choice: Sliding-window homography (re-estimate every frame, smooth with a rolling median).**

This sits between the two extremes. Pure per-frame re-estimation is jittery — a noisy match set can swing the homography by several pixels between consecutive frames. A single fixed homography estimated at startup goes silently stale as colour drift degrades feature matching over the shift.

The sliding window (last 30 good frames) gives both: it tracks real geometric drift while averaging out per-frame noise. Bad frames are excluded before they enter the window (too few matches or too low an inlier ratio), so a run of blurred or partial frames doesn't corrupt the estimate — the window just stops updating until good frames return.

**Cost of this choice:** The window introduces lag. If the cameras actually moved (they don't, by spec), the estimate would trail the true position by up to 30 frames. It also adds a tuning parameter (window size) that interacts with the bad-frame rate. Too small and you get jitter; too large and you smooth out real drift you should be catching.

**What the alternative costs:** A fixed homography would work perfectly for the first hour or two, then silently fail as colour drift pushes feature matching past its limit. By mid-shift, the operator would see flags everywhere with no recourse. Pure per-frame re-estimation would fire false flags on any frame where noise or a bad match set happens to push the estimate.

## Feature detector

**Choice: ORB (Oriented FAST and Rotated BRIEF).**

SIFT would give higher-quality matches that are more robust to lighting change, but it's patented in some jurisdictions and significantly slower. For synthetic frames with strong texture, ORB is plenty — the texture is rich enough to find hundreds of matches per frame. The real robustness to colour drift comes from histogram-equalising the greyscale images before detection, which largely removes brightness and white-balance differences before the descriptor sees them.

**Rejected: SIFT** — slower, unnecessary for this texture level. Would consider it if ORB matching degraded badly under heavier drift.

**Rejected: AKAZE** — solid detector, but ORB is faster and adequate here.

## Tolerance

**Choice: Single fixed tolerance of 8 pixels reprojection error, applied uniformly to all three camera pairs across the full shift.**

This is deliberately tight. The ground-truth homographies are known, so any reprojection error above a few pixels indicates either drift or a bad frame. The histogram equalisation on the matching side keeps the baseline error low (~1-3px for clean frames), so 8px catches genuine drift without flooding the reviewer with noise.

The tolerance does not adapt per camera. Camera 2 drifts harder than the others by design — the tolerance should catch it, not accommodate it. If the tolerance auto-adjusted per camera, it would mask exactly the asymmetric drift the system is built to detect.

## What I would do next

- **Adaptive tolerance based on baseline statistics:** Compute a per-pair baseline error over the first N frames and set tolerance at baseline + k*sigma. This would self-calibrate to the specific camera setup without manual tuning.
- **Temporal smoothing of the error signal:** Apply a small moving average to the reprojection error before flagging, to reduce single-frame spikes from noisy matches.
- **Ground-truth validation overlay:** Show the pipeline's estimated homography vs. the known ground truth on the review page, so a reviewer can see exactly where the estimate diverges.
- **Alert aggregation:** Instead of flagging individual frames, detect sustained drift (N consecutive frames above threshold) to reduce noise for the operator.
