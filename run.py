"""
One-command entry point: generates data, runs pipeline, starts review server.

Usage:
    python run.py
    python run.py --frames 1000       # fewer frames for quick test
    python run.py --skip-generate      # reuse existing data
    python run.py --skip-pipeline      # reuse existing results
"""

import argparse
import os
import sys
import time


def main():
    parser = argparse.ArgumentParser(description="Belt Scanner: generate, analyse, review")
    parser.add_argument("--frames", type=int, default=3000, help="Frames per camera")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    parser.add_argument("--results", default="results.json", help="Results file")
    parser.add_argument("--port", type=int, default=5000, help="Server port")
    parser.add_argument("--skip-generate", action="store_true", help="Skip generation")
    parser.add_argument("--skip-pipeline", action="store_true", help="Skip pipeline")
    args = parser.parse_args()

    # Step 1: Generate
    if not args.skip_generate:
        print("=" * 60)
        print("STEP 1: Generating synthetic camera streams")
        print("=" * 60)
        from generator import generate
        generate(args.data_dir, args.frames, args.seed)
    else:
        print("Skipping generation (--skip-generate)")

    # Step 2: Pipeline
    if not args.skip_pipeline:
        print()
        print("=" * 60)
        print("STEP 2: Running registration pipeline")
        print("=" * 60)
        from pipeline import run_pipeline
        run_pipeline(args.data_dir, args.results)
    else:
        print("Skipping pipeline (--skip-pipeline)")

    # Step 3: Server
    print()
    print("=" * 60)
    print(f"STEP 3: Starting review server on http://localhost:{args.port}")
    print("=" * 60)
    os.environ["DATA_DIR"] = args.data_dir
    os.environ["RESULTS_PATH"] = args.results
    from server import app
    app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
