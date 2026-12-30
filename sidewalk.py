"""Measure the sidewalk fraction in a fixed region of wearable video (Section 2.6)."""

import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SAM_ID = "facebook/sam3"
SIDEWALK_PROMPT = "sidewalk pavement footpath concrete path"
DETECTION_THRESHOLD = 0.25
MASK_KERNEL = np.ones((15, 15), dtype=np.uint8)


def _resize_frame(frame_bgr):
    rgb = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    return rgb.resize((640, int(rgb.height * (640 / rgb.width))), Image.Resampling.BILINEAR)


def content_box(first):
    """Fix a crop once, on the resized first frame. Bounds are right/bottom exclusive."""
    gray = cv2.cvtColor(np.asarray(first), cv2.COLOR_RGB2GRAY)
    content = gray > 10
    cols = np.flatnonzero(content.mean(axis=0) > 0.05)
    rows = np.flatnonzero(content.mean(axis=1) > 0.05)
    h, w = gray.shape
    if not (cols.size and rows.size):
        return 0, 0, w, h
    x0, x1 = max(0, int(cols[0]) - 5), min(w, int(cols[-1]) + 6)
    y0, y1 = max(0, int(rows[0]) - 5), min(h, int(rows[-1]) + 6)
    if x1 - x0 <= 10 or y1 - y0 <= 10:
        return 0, 0, w, h
    return x0, y0, x1, y1


def fixed_region(union):
    """Return the closed sidewalk mask and the percent missing from its lower half."""
    if union.ndim != 2 or not union.size:
        raise ValueError("Expected a nonempty 2D binary sidewalk mask")
    mask = cv2.morphologyEx(union.astype(np.uint8), cv2.MORPH_CLOSE, MASK_KERNEL)
    roi = mask[mask.shape[0] // 2:]
    score = 100.0 * (1.0 - np.count_nonzero(roi) / roi.size)
    return mask.astype(bool), score


def _preview(image, union, mask, time_s, score, path):
    """Show the input, original SAM 3 detections and final fixed-region score."""
    rgb = np.array(image)
    h, w = mask.shape
    top = h // 2
    blue, red = np.array([0, 121, 255]), np.array([250, 58, 23])
    raw = rgb.copy()
    raw[union] = 0.45 * rgb[union] + 0.55 * blue
    scored = rgb.copy()
    scored[top:] = 0.38 * rgb[top:] + 0.62 * np.where(mask[top:, :, None], blue, red)
    cv2.rectangle(scored, (0, top), (w - 1, h - 1), (38, 234, 111), 3)

    # Pillow 10.1+ ships a scalable default font. No external fonts are needed.
    pad = 18
    tile_w = 380
    tile_h = round(h * tile_w / w)
    sheet = Image.new("RGB", (3 * tile_w + 4 * pad, 110 + tile_h), "#FFFFFF")
    draw = ImageDraw.Draw(sheet)
    heading = ImageFont.load_default(size=21)
    detail = ImageFont.load_default(size=17)
    captions = [f"Input at {time_s:.1f} s", "SAM 3 sidewalk mask", f"Clutter   {score:.1f}%"]
    for col, (frame, label) in enumerate(zip((rgb, raw, scored), captions)):
        x = pad + col * (tile_w + pad)
        tile = Image.fromarray(frame).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x, 53))
        draw.text((x, 15), label, fill="#13253C", font=heading)
    for col, (color, caption) in enumerate([
        ("#0079FF", "Detected sidewalk"),
        ("#169558", "Fixed region (bottom half)"),
        ("#FA3A17", "Region outside the sidewalk mask"),
    ]):
        x = pad + col * (tile_w + pad)
        y = 73 + tile_h
        draw.rectangle((x, y, x + 15, y + 15), fill=color)
        draw.text((x + 24, y - 2), caption, fill="#13253C", font=detail)
    sheet.save(path)


def run_sidewalk(video_path, out_dir, device="cuda"):
    """Run the gated SAM 3 checkpoint with Hugging Face's existing authentication.

    For a 30 fps video, process every sixth frame starting at frame zero. Each CSV
    row records the actual frame index and timestamp. A successful prediction with
    no sidewalk detections scores 100%. Inference failures stop the run.
    """
    import torch
    from transformers import Sam3Model, Sam3Processor

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU runtime before running SAM 3.")
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0 or count < 1:
            raise ValueError("Expected a readable constant-frame-rate video with a frame count.")
        stride = max(1, round(fps * 0.2))
        processor = Sam3Processor.from_pretrained(SAM_ID)
        model = Sam3Model.from_pretrained(SAM_ID).to(device).eval()
        samples, empty = [], 0
        middle = (count // 2) // stride * stride
        for index in range(count):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Video ended before frame {index} of {count}.")
            if index % stride:
                continue
            image = _resize_frame(frame)
            if index == 0:
                box = content_box(image)
            image = image.crop(box)
            size = image.height, image.width
            with torch.inference_mode():
                inputs = processor(
                    images=image, text=[SIDEWALK_PROMPT], return_tensors="pt"
                ).to(device)
                outputs = model(**inputs)
                detections = processor.post_process_instance_segmentation(
                    outputs, target_sizes=[size], threshold=DETECTION_THRESHOLD
                )[0]["masks"]
                if detections.numel():
                    union = detections.any(dim=0).cpu().numpy().astype(bool)
                else:
                    union = np.zeros(size, dtype=bool)
                del inputs, outputs, detections
            if union.shape != size:
                raise ValueError(f"Mask dimensions {union.shape} differ from input {size}.")
            empty += int(not union.any())
            mask, score = fixed_region(union)
            samples.append((index, index / fps, score))
            if index == middle:
                example = image, union, mask, index / fps, score
            if len(samples) % 50 == 0:
                print(f"SAM 3: {len(samples)} of {len(range(0, count, stride))} frames", flush=True)
    finally:
        cap.release()

    _preview(*example, out / "segmentation.png")
    with (out / "sidewalk.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_index", "time_s", "clutter_pct"])
        writer.writerows(samples)
    return {
        "model": SAM_ID, "prompt": SIDEWALK_PROMPT, "threshold": DETECTION_THRESHOLD,
        "crop_xyxy": list(box), "resize_width": 640, "closing_kernel_px": 15,
        "region": "lower half of cropped frame", "fps": fps, "frame_stride": stride,
        "sample_hz": fps / stride, "samples": len(samples), "empty_detections": empty,
        "preview_frame": middle, "mean_clutter_pct": float(np.mean([x[2] for x in samples])),
    }
