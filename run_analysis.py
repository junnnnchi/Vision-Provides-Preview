"""Replay the bundled example or reconstruct a new walking video."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DEMO_DISTANCE_M = 47.64876881529244
DEMO_SHA256 = "c95680277a5cfbe39dbc4771fcba74ddafe203ad6faf835301a15519a4da1653"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--depth-only", action="store_true",
                       help="Recompute DA3 on the bundled clip and reuse its saved SAM 3 scores.")
    modes.add_argument("--infer", action="store_true", help="Run DA3 and SAM 3 on a CUDA GPU.")
    parser.add_argument("--video", type=Path, help="Custom constant-frame-rate clip for --infer.")
    parser.add_argument("--endpoint-m", type=float, help="Straight-line endpoint distance in metres.")
    parser.add_argument("--chunk-size", type=int, default=100, help="DA3 images per window (overlap 10).")
    parser.add_argument("--resolution", type=int, default=280, help="DA3 processing resolution.")
    parser.add_argument("--out", "--output", type=Path, help="New output directory.")
    args = parser.parse_args()
    if not args.infer and (args.video or args.endpoint_m is not None):
        parser.error("Use --infer to process a new video or supply a new calibration.")
    if args.video and args.endpoint_m is None:
        parser.error("Custom clips require --endpoint-m.")
    if args.endpoint_m is not None and not (math.isfinite(args.endpoint_m) and args.endpoint_m > 0):
        parser.error("--endpoint-m must be positive and finite.")
    if args.chunk_size <= 10:
        parser.error("--chunk-size must exceed the 10-frame overlap.")

    if args.resolution < 14:
        parser.error("Choose a positive DA3 resolution of at least 14 pixels.")
    mode = "inference" if args.infer else ("depth_only" if args.depth_only else "replay")
    out = args.out or Path(mode)
    if out.exists():
        parser.error(f"{out} already exists. Choose a new directory with --out.")
    distance = args.endpoint_m if args.endpoint_m is not None else DEMO_DISTANCE_M
    duration = 60.0
    report = {"mode": mode}
    if args.infer or args.depth_only:
        from depth import bounded_attention, run_depth
        if args.infer:
            from huggingface_hub import hf_hub_download
            from sidewalk import SAM_ID, run_sidewalk
            hf_hub_download(SAM_ID, "config.json")  # Check access before the long DA3 run.

        video = args.video or ROOT / "sample.mp4"
        if args.endpoint_m is None and hashlib.sha256(video.read_bytes()).hexdigest() != DEMO_SHA256:
            parser.error("The demonstration video has changed. Supply --endpoint-m.")
        if args.video or args.endpoint_m is not None:
            import cv2

            cap = cv2.VideoCapture(str(video))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                if not cap.isOpened() or not (frames > 0 and fps >= 4):
                    parser.error("Expected a readable video with at least 4 frames per second.")
                duration = frames / fps
            finally:
                cap.release()
        out.mkdir(parents=True)
        with bounded_attention():
            report["depth"] = run_depth(video, out, chunk_size=args.chunk_size, overlap=10, process_res=args.resolution)
        if args.infer:
            report["sidewalk"] = run_sidewalk(video, out)
        else:
            with ZipFile(ROOT / "results.zip") as archive:
                for name in ("sidewalk.csv", "segmentation.png"):
                    (out / name).write_bytes(archive.read(name))
                report["sidewalk"] = json.loads(archive.read("sidewalk_run.json"))
    else:
        with ZipFile(ROOT / "results.zip") as archive:
            out.mkdir(parents=True)
            for step in ("depth", "sidewalk"):
                report[step] = json.loads(archive.read(step + "_run.json"))
            for name in ("trajectory.npy", "sidewalk.csv", "pose_frames.csv", "depth.png", "segmentation.png"):
                if name in ("trajectory.npy", "sidewalk.csv") or name in archive.namelist():
                    (out / name).write_bytes(archive.read(name))

    from metrics import run_metrics
    import plots

    if args.endpoint_m is not None:
        plots.CALIBRATION = f"Distances and speeds use the supplied endpoint distance of {distance:g} m."
    report["metrics"] = run_metrics(out, distance, duration)
    plots.render_plots(out)
    summary = json.dumps(report, indent=2, allow_nan=False)
    for step in ("depth", "sidewalk"):
        (out / (step + "_run.json")).write_text(json.dumps(report[step], indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(report["metrics"], indent=2), encoding="utf-8")
    (out / "mode.txt").write_text(mode + "\n", encoding="utf-8")
    print(summary)
    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
