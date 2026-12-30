# The Microstructure of Mobility

**A Step-by-Step Analysis of Real-World Walking in People With and Without Vision Impairment**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/junnnnchi/Vision-Provides-Preview/blob/main/Walking_Analysis.ipynb)
[View the executed notebook](Walking_Analysis.ipynb) · [Sample video](sample.mp4) · [Download the results](https://github.com/junnnnchi/Vision-Provides-Preview/raw/refs/heads/main/results.zip)

Explore one minute of wearable video. The [notebook](Walking_Analysis.ipynb) follows the clip from camera poses to a calibrated walking trajectory, interval speeds, visible sidewalk and speed changes around clutter transitions. To try it without a GPU or a model account, open it in Colab and select **Runtime → Run all**.

![Walking trajectory, walking speed and environmental clutter across the sample minute. Markers show increases and decreases in clutter.](summary.png)

## What the example contains

| Stage | Input and method | Source of the bundled results |
|---|---|---|
| Video | A 60 s study excerpt at 30 fps, with additional blurring and no audio | [sample.mp4](sample.mp4) |
| Camera motion | DA3-Giant, 4 Hz, overlapping windows | Computed on the supplied video in Google Colab with a Tesla T4 |
| Sidewalk clutter | SAM 3, about 5 Hz, fixed lower half of the cropped frame | 300 archived scores for this minute, computed before additional video redaction |
| Analysis | Endpoint calibration, smoothing, speed, time alignment and event responses | Computed in Colab from the two series above |

The Colab session used for the bundled results did not have access to the gated SAM 3 weights. The example uses the archived scores directly. No reconstructed masks are presented as original detections. To obtain new masks and scores from the supplied video, use **full** mode with [approved model access](https://huggingface.co/facebook/sam3).

## Choose a run

| Colab mode | Local command | What runs |
|---|---|---|
| `replay` | `python run_analysis.py` | CPU analysis and plots from saved poses and sidewalk scores |
| `depth` | `python run_analysis.py --depth-only` | DA3 on the video, then analysis with the archived scores |
| `full` | `python run_analysis.py --infer` | DA3 and SAM 3 on the video, then analysis and plots |

In Colab, set `MODE` in the first cell. Both inference modes need a GPU. For full inference, enable a read token for an approved account using Colab Secrets under the name `HF_TOKEN`. Do not put credentials in notebook cells or commits. Failed model requests stop inference instead of silently switching to saved outputs.

### Local setup

Use an isolated Python environment. For CPU replay, run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python run_analysis.py
```

The default output directory is `replay/`. Use `--out` to choose a new location for subsequent runs. To run inference locally, start with Python 3.11 or 3.12 and a matching CUDA build of PyTorch and torchvision. Then install the extra dependencies and the pinned [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) source.

```bash
python -m pip install -r requirements-models.txt
python -m pip install --no-deps git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
python run_analysis.py --depth-only
```

For full inference, authenticate locally with `hf auth login` first. A new constant-frame-rate clip also requires its own straight-line distance between the first and last sampled positions, in metres. Replace the illustrative value below with your measurement.

```bash
python run_analysis.py --infer --video my_walk.mp4 --endpoint-m 31.2 --out my_results
```

## Interpreting the measurements

- **Scale.** Monocular poses have arbitrary scale. For this excerpt, we estimated the endpoint distance (47.65 m) by taking the ratio of the excerpt and full-segment endpoint displacements in the archived reconstruction and multiplying by the known full-segment length. The excerpt distance was not independently surveyed. Errors in that estimate scale the distances and speeds together.
- **Motion.** [depth.py](depth.py) inverts camera extrinsics and aligns the windows using shared camera centers. The example uses the original 100-image windows with 10 images of overlap. To fit a T4 we reduced the processing resolution from 504 to 280 and evaluated attention in 512-row query blocks, each using all keys and values. The attention helper temporarily replaces the PyTorch attention function within the process. Run it in a dedicated process. Redaction, trimming the input, resolution and model versions can alter the path. Use `--resolution 504` only with sufficient GPU memory.
- **Speed.** [metrics.py](metrics.py) smooths both scaled coordinates with a nine-point quadratic Savitzky–Golay filter. The speed trace uses the distance between successive smoothed poses. The summary mean uses the estimated endpoint distance divided by the clip duration.
- **Clutter.** [sidewalk.py](sidewalk.py) detects sidewalk with the prompt `sidewalk pavement footpath concrete path` and threshold 0.25. It merges detections and applies a 15 × 15 pixel morphological closing. Clutter is the percentage of the lower half outside that mask. Camera turns and segmentation errors can change apparent sidewalk availability. Archived timestamps retain the original sampling indices, which can differ by one frame from the integer stride used here.
- **Transitions.** Adjacent two-second medians must differ by at least 20 percentage points, with the larger median above 30%. Same-direction candidates up to two seconds apart are grouped. For an eligible event, the post-event window spans seconds 1–6 and the baseline covers the previous five seconds. The corrected change subtracts the mean speed change at 1,000 reference times sampled with replacement from the same tenth of the clip.

**How closely does the demo match the archived trajectory?** We extracted the same 240 pose times from the original full-segment reconstruction and applied the same clip calibration and smoothing to both tracks. Path lengths were 48.01 m in the T4 run and 47.92 m in the archived track. Interval speeds differed by 0.16 m/s on average in absolute terms across 239 intervals. Both tracks use the same endpoint calibration, so similar total lengths alone cannot establish accuracy. The archived track is itself a model estimate.

This example is limited to a single clip. Trimming a route changes the smoothing near the boundaries and the reference windows available for each event. The example does not reproduce participant-level or group-level statistical tests.

## Files in the results archive

| Files | Contents |
|---|---|
| `trajectory.npy`, `pose_frames.csv`, `depth.png` | Raw camera centers in model units, source-frame timing and a relative depth preview |
| `sidewalk.csv` | Frame numbers, local timestamps and clutter percentages |
| `trajectory.csv`, `walking_speed.csv` | Calibrated coordinates and speed intervals with interpolated clutter |
| `events.csv`, `summary.json` | Event eligibility, signed speed changes and clip summaries |
| `trajectory.png`, `walking_speed.png`, `clutter.png`, `summary.png` | Individual and combined [plots](plots.py) |
| `environment.json`, `depth_run.json`, `sidewalk_run.json` | Software versions, sample checksum, inference settings and data provenance |

The example includes no participant identifiers, group labels, audio or model weights. The street environment remains visible. The model providers' respective terms apply to their checkpoints.
