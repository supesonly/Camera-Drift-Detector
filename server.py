"""
Flask server: browser review page for the belt scanner pipeline.

Shows:
- Three camera input frames side by side
- Matched feature points between a selected pair
- Reprojection error over time plot with flagged frames marked
- Scrubbing to any frame
"""

import os
import json
import base64

import numpy as np
import cv2
from flask import Flask, render_template_string, jsonify, request

app = Flask(__name__)

DATA_DIR = os.environ.get("DATA_DIR", "data")
RESULTS_PATH = os.environ.get("RESULTS_PATH", "results.json")

_results_cache = None


def load_results():
    global _results_cache
    if _results_cache is None:
        with open(RESULTS_PATH) as f:
            _results_cache = json.load(f)
    return _results_cache


HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<title>Belt Scanner Registration Review</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: monospace; background: #111; color: #ddd; padding: 10px; }
h1 { font-size: 16px; margin-bottom: 10px; }
.controls { margin: 10px 0; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.controls label { font-size: 13px; }
.controls input[type=range] { width: 400px; }
.controls select, .controls button { font-family: monospace; padding: 2px 6px; }
.cameras { display: flex; gap: 5px; margin: 10px 0; }
.cameras img { max-width: 32%; height: auto; border: 1px solid #333; }
.cameras .flagged-border { border: 2px solid #f44; }
.match-view { margin: 10px 0; }
.match-view img { max-width: 66%; border: 1px solid #333; }
#chart { width: 100%; height: 200px; background: #1a1a1a; border: 1px solid #333; }
.info { font-size: 12px; margin: 5px 0; color: #aaa; }
.flag { color: #f44; font-weight: bold; }
.ok { color: #4a4; }
canvas { display: block; }
</style>
</head>
<body>
<h1>Belt Scanner — Registration Drift Review</h1>

<div class="controls">
  <label>Frame: <span id="frame-num">0</span> / <span id="total-frames">0</span></label>
  <input type="range" id="frame-slider" min="0" max="0" value="0">
  <label>Pair:
    <select id="pair-select">
      <option value="0_1">Cam 0 ↔ 1</option>
      <option value="0_2">Cam 0 ↔ 2</option>
      <option value="1_2">Cam 1 ↔ 2</option>
    </select>
  </label>
  <button onclick="prevFlagged()">← Prev Flag</button>
  <button onclick="nextFlagged()">Next Flag →</button>
</div>

<div class="info" id="frame-info">Loading...</div>

<div class="cameras" id="camera-views">
  <img id="cam0" alt="cam0"><img id="cam1" alt="cam1"><img id="cam2" alt="cam2">
</div>

<h3 style="font-size:13px; margin:10px 0 5px;">Feature Matches (<span id="match-pair">0↔1</span>)</h3>
<div class="match-view"><img id="match-img" alt="matches"></div>

<h3 style="font-size:13px; margin:15px 0 5px;">Reprojection Error Over Shift</h3>
<canvas id="chart"></canvas>
<div class="info">Red dots = flagged frames. Dashed line = tolerance threshold.</div>

<script>
let results = null;
let currentFrame = 0;
let currentPair = "0_1";
let flaggedFrames = [];

async function init() {
  const resp = await fetch("/api/results");
  results = await resp.json();
  document.getElementById("total-frames").textContent = results.num_frames - 1;
  document.getElementById("frame-slider").max = results.num_frames - 1;
  updateFlaggedList();
  drawChart();
  loadFrame(0);
}

function updateFlaggedList() {
  flaggedFrames = [];
  results.frames.forEach((f, i) => {
    if (f.pairs[currentPair] && f.pairs[currentPair].flagged) {
      flaggedFrames.push(i);
    }
  });
}

function loadFrame(idx) {
  currentFrame = idx;
  document.getElementById("frame-num").textContent = idx;
  document.getElementById("frame-slider").value = idx;

  // load camera images
  for (let c = 0; c < 3; c++) {
    const img = document.getElementById("cam" + c);
    img.src = "/api/frame/" + idx + "/" + c;
    img.className = "";
  }

  // frame info
  const fdata = results.frames[idx];
  const pdata = fdata.pairs[currentPair];
  let info = "Frame " + idx;
  if (pdata) {
    info += " | Matches: " + pdata.num_matches;
    info += " | Inlier ratio: " + pdata.inlier_ratio;
    info += " | Reproj error: " + (pdata.reproj_error !== null ? pdata.reproj_error.toFixed(2) + "px" : "N/A");
    info += " | GT error: " + (pdata.gt_error !== null ? pdata.gt_error.toFixed(2) + "px" : "N/A");
    if (pdata.bad_frame) info += ' | <span class="flag">BAD FRAME</span>';
    if (pdata.flagged) info += ' | <span class="flag">FLAGGED</span>';
    else if (!pdata.bad_frame) info += ' | <span class="ok">OK</span>';

    // highlight cameras in flagged pair
    if (pdata.flagged) {
      let [c1, c2] = currentPair.split("_");
      document.getElementById("cam" + c1).className = "flagged-border";
      document.getElementById("cam" + c2).className = "flagged-border";
    }
  }
  document.getElementById("frame-info").innerHTML = info;

  // load match visualization
  document.getElementById("match-img").src = "/api/matches/" + idx + "/" + currentPair;
  document.getElementById("match-pair").textContent = currentPair.replace("_", "↔");

  highlightChartFrame(idx);
}

function prevFlagged() {
  for (let i = flaggedFrames.length - 1; i >= 0; i--) {
    if (flaggedFrames[i] < currentFrame) { loadFrame(flaggedFrames[i]); return; }
  }
}

function nextFlagged() {
  for (let i = 0; i < flaggedFrames.length; i++) {
    if (flaggedFrames[i] > currentFrame) { loadFrame(flaggedFrames[i]); return; }
  }
}

// chart
function drawChart() {
  const canvas = document.getElementById("chart");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;

  ctx.fillStyle = "#1a1a1a";
  ctx.fillRect(0, 0, W, H);

  const frames = results.frames;
  const n = frames.length;
  const tolerance = results.tolerance;

  // collect errors per pair
  const pairs = ["0_1", "0_2", "1_2"];
  const colors = ["#4af", "#fa4", "#4f4"];

  // find max error for scaling
  let maxErr = tolerance * 2;
  frames.forEach(f => {
    pairs.forEach(p => {
      if (f.pairs[p] && f.pairs[p].reproj_error !== null) {
        maxErr = Math.max(maxErr, f.pairs[p].reproj_error);
      }
    });
  });
  maxErr = Math.min(maxErr, tolerance * 5); // cap for readability

  const margin = { left: 50, right: 20, top: 10, bottom: 25 };
  const plotW = W - margin.left - margin.right;
  const plotH = H - margin.top - margin.bottom;

  // tolerance line
  const tolY = margin.top + plotH * (1 - tolerance / maxErr);
  ctx.strokeStyle = "#f44";
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  ctx.moveTo(margin.left, tolY);
  ctx.lineTo(margin.left + plotW, tolY);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#f44";
  ctx.font = "10px monospace";
  ctx.fillText("tol=" + tolerance, margin.left + 2, tolY - 3);

  // axes
  ctx.strokeStyle = "#444";
  ctx.beginPath();
  ctx.moveTo(margin.left, margin.top);
  ctx.lineTo(margin.left, margin.top + plotH);
  ctx.lineTo(margin.left + plotW, margin.top + plotH);
  ctx.stroke();
  ctx.fillStyle = "#888";
  ctx.fillText("0", margin.left - 12, margin.top + plotH + 3);
  ctx.fillText(n.toString(), margin.left + plotW - 10, margin.top + plotH + 15);
  ctx.fillText("0", margin.left - 12, margin.top + plotH);
  ctx.fillText(maxErr.toFixed(0) + "px", margin.left - 45, margin.top + 10);

  // plot each pair
  pairs.forEach((p, pi) => {
    ctx.strokeStyle = colors[pi];
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.7;
    ctx.beginPath();
    let started = false;
    frames.forEach((f, i) => {
      if (f.pairs[p] && f.pairs[p].reproj_error !== null) {
        const x = margin.left + (i / n) * plotW;
        const y = margin.top + plotH * (1 - Math.min(f.pairs[p].reproj_error, maxErr) / maxErr);
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
      }
    });
    ctx.stroke();

    // flagged dots
    ctx.globalAlpha = 1;
    frames.forEach((f, i) => {
      if (f.pairs[p] && f.pairs[p].flagged) {
        const x = margin.left + (i / n) * plotW;
        const y = margin.top + plotH * (1 - Math.min(f.pairs[p].reproj_error || 0, maxErr) / maxErr);
        ctx.fillStyle = "#f44";
        ctx.beginPath();
        ctx.arc(x, y, 2, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  });

  ctx.globalAlpha = 1;

  // legend
  pairs.forEach((p, pi) => {
    ctx.fillStyle = colors[pi];
    ctx.fillRect(margin.left + plotW - 120, margin.top + 5 + pi * 15, 10, 10);
    ctx.fillStyle = "#ddd";
    ctx.fillText("Cam " + p.replace("_", "↔"), margin.left + plotW - 105, margin.top + 14 + pi * 15);
  });

  window._chartState = { margin, plotW, plotH, n };
}

function highlightChartFrame(idx) {
  drawChart();
  const { margin, plotW, plotH, n } = window._chartState;
  const canvas = document.getElementById("chart");
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const x = (margin.left + (idx / n) * plotW) * dpr;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x, margin.top * dpr);
  ctx.lineTo(x, (margin.top + plotH) * dpr);
  ctx.stroke();
  ctx.restore();
}

// event listeners
document.getElementById("frame-slider").addEventListener("input", e => loadFrame(parseInt(e.target.value)));
document.getElementById("pair-select").addEventListener("change", e => {
  currentPair = e.target.value;
  updateFlaggedList();
  drawChart();
  loadFrame(currentFrame);
});

// click on chart to jump to frame
document.getElementById("chart").addEventListener("click", e => {
  if (!window._chartState) return;
  const rect = e.target.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const { margin, plotW, n } = window._chartState;
  const frac = (x - margin.left) / plotW;
  if (frac >= 0 && frac <= 1) {
    loadFrame(Math.round(frac * (n - 1)));
  }
});

init();
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/api/results")
def api_results():
    r = load_results()
    # strip match_points from bulk response (too large), keep the rest
    light = {
        "num_frames": r["num_frames"],
        "tolerance": r["tolerance"],
        "frames": [],
    }
    for fr in r["frames"]:
        slim_pairs = {}
        for pk, pv in fr["pairs"].items():
            slim = {k: v for k, v in pv.items() if k != "match_points"}
            slim_pairs[pk] = slim
        light["frames"].append({"frame": fr["frame"], "pairs": slim_pairs})
    return jsonify(light)


@app.route("/api/frame/<int:idx>/<int:cam>")
def api_frame(idx, cam):
    path = os.path.join(DATA_DIR, f"cam{cam}", f"frame_{idx:05d}.png")
    if not os.path.exists(path):
        return "not found", 404
    with open(path, "rb") as f:
        data = f.read()
    from flask import Response
    return Response(data, mimetype="image/png")


@app.route("/api/matches/<int:idx>/<pair>")
def api_matches(idx, pair):
    """Generate a match visualization on the fly for the requested frame+pair."""
    parts = pair.split("_")
    if len(parts) != 2:
        return "bad pair", 400
    c1, c2 = int(parts[0]), int(parts[1])

    img1_path = os.path.join(DATA_DIR, f"cam{c1}", f"frame_{idx:05d}.png")
    img2_path = os.path.join(DATA_DIR, f"cam{c2}", f"frame_{idx:05d}.png")

    if not os.path.exists(img1_path) or not os.path.exists(img2_path):
        return "not found", 404

    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    # do matching
    from pipeline import match_features, estimate_homography
    pts1, pts2, kp1, kp2 = match_features(img1, img2)

    # draw side-by-side with matches
    h, w = img1.shape[:2]
    vis = np.zeros((h, w * 2, 3), dtype=np.uint8)
    vis[:, :w] = img1
    vis[:, w:] = img2

    if pts1 is not None:
        H, mask, _ = estimate_homography(pts1, pts2)
        for j in range(len(pts1)):
            x1, y1 = int(pts1[j][0]), int(pts1[j][1])
            x2, y2 = int(pts2[j][0]) + w, int(pts2[j][1])
            if mask is not None and mask[j]:
                color = (0, 255, 0)  # inlier
            else:
                color = (0, 0, 255)  # outlier
            cv2.circle(vis, (x1, y1), 3, color, -1)
            cv2.circle(vis, (x2, y2), 3, color, -1)
            cv2.line(vis, (x1, y1), (x2, y2), color, 1)

    _, buf = cv2.imencode(".png", vis)
    from flask import Response
    return Response(buf.tobytes(), mimetype="image/png")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
