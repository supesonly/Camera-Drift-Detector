# Belt Scanner — Three-Camera Registration Drift Detector

## Quick Start (one command)

```
pip install -r requirements.txt
python run.py
```

This will:
1. Generate 3000 synthetic frames per camera (~2 min)
2. Run the registration pipeline on all frames (~5-10 min)
3. Start the review server at http://localhost:5000

## Options

```
python run.py --frames 500          # fewer frames for quick test
python run.py --skip-generate       # reuse existing data
python run.py --skip-pipeline       # reuse existing results
python run.py --port 8080           # different port
```

## Run steps individually

```
python generator.py --output data --frames 3000
python pipeline.py --data data --output results.json
python server.py
```

## What it does

Three synthetic cameras film a textured conveyor belt. Each camera's colour and
brightness drift independently over a simulated 8-hour shift. The pipeline detects
ORB features, matches between camera pairs, estimates homographies via RANSAC with
a sliding-window smoother, and flags frames where reprojection error exceeds the
tolerance.

The browser page at localhost:5000 shows:
- Three camera views side by side
- Feature matches between any camera pair
- Reprojection error plotted over the full shift with flagged frames marked
- Scrubbing to any frame, jumping between flagged frames
