"""Stage 3B: Calligraphic & biometric stroke metrology on native 1:1 512x512 text crops."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from scipy.ndimage import distance_transform_edt
from skimage.filters import threshold_sauvola
from skimage.morphology import skeletonize
from tqdm import tqdm

from codex_lab.config import CROP_BOXES_PARQUET, FEATURES_DIR, ensure_data_dirs


def measure_stroke_width(bin_ink: np.ndarray) -> tuple[float, float, float]:
    """Measure median stroke width (px), IQR, and thick-to-thin ratio via EDT on medial skeleton."""
    if int(bin_ink.sum()) < 200:
        return float("nan"), float("nan"), float("nan")
    dist = distance_transform_edt(bin_ink)
    skel = skeletonize(bin_ink)
    radii = dist[skel]
    # Exact discrete width from EDT (radius=1 -> 1px line, radius=2 -> 3px, radius=3 -> 5px)
    widths = np.maximum(1.0, 2.0 * radii - 1.0)
    widths = widths[radii >= 0.7]
    if widths.size < 40:
        return float("nan"), float("nan"), float("nan")
    q10, q25, q50, q75, q90 = np.percentile(widths, [10, 25, 50, 75, 90])
    thick_thin = float(q90 / max(q10, 0.5))
    return float(q50), float(q75 - q25), thick_thin


def measure_nib_slant(gray: np.ndarray, bin_ink: np.ndarray) -> tuple[float, float]:
    """Estimate dominant stroke edge orientation angle (deg) and circular concentration (R)."""
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    edge_mask = (cv2.dilate(bin_ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (mag > 25.0)
    if int(edge_mask.sum()) < 100:
        return float("nan"), float("nan")

    # Undirected stroke tangent angle = gradient + 90°, mapped to [0, pi)
    ang = (np.arctan2(gy[edge_mask], gx[edge_mask]) + np.pi / 2.0) % np.pi
    w = mag[edge_mask]
    # Double-angle circular mean for axial orientation
    c = float(np.sum(w * np.cos(2.0 * ang)) / np.sum(w))
    s = float(np.sum(w * np.sin(2.0 * ang)) / np.sum(w))
    r_conc = float(np.hypot(c, s))
    mean_deg = float(np.degrees(0.5 * np.arctan2(s, c)) % 180.0)
    return mean_deg, r_conc


def measure_baseline_wobble(bin_ink: np.ndarray) -> tuple[float, float]:
    """Estimate text-line baseline wobble (std of vertical residual in px) and line regularity."""
    h, w = bin_ink.shape
    row_sum = bin_ink.mean(axis=1)
    # Identify active text bands
    active = row_sum > max(0.06, 0.35 * float(row_sum.max()))
    bands: list[tuple[int, int]] = []
    in_b = False
    start = 0
    for y, val in enumerate(active):
        if val and not in_b:
            start = y
            in_b = True
        elif not val and in_b:
            if y - start >= 6:
                bands.append((start, y))
            in_b = False
    if in_b and h - start >= 6:
        bands.append((start, h))

    if len(bands) < 2:
        return float("nan"), float("nan")

    jitters: list[float] = []
    x_strips = np.linspace(0, w, 9, dtype=int)
    for y0, y1 in bands:
        strip_cy = []
        strip_cx = []
        for i in range(len(x_strips) - 1):
            sub = bin_ink[y0:y1, x_strips[i] : x_strips[i + 1]]
            ys, _ = np.where(sub)
            if ys.size >= 12:
                # 75th percentile approximates baseline position better than mean (fewer ascenders)
                strip_cy.append(float(np.percentile(ys, 75)))
                strip_cx.append(0.5 * (x_strips[i] + x_strips[i + 1]))
        if len(strip_cy) >= 4:
            # Remove linear slope (page tilt) and measure residual vertical wobble
            coeffs = np.polyfit(strip_cx, strip_cy, 1)
            resid = np.array(strip_cy) - np.polyval(coeffs, strip_cx)
            jitters.append(float(np.std(resid)))

    if not jitters:
        return float("nan"), float("nan")
    return float(np.median(jitters)), float(len(bands))


def measure_micro_tremor(bin_ink: np.ndarray) -> float:
    """High-frequency stroke contour curvature / jitter energy (motor steadiness proxy)."""
    contours, _ = cv2.findContours(bin_ink.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    energies: list[float] = []
    for cnt in contours:
        if len(cnt) < 28:
            continue
        pts = cnt[:, 0, :].astype(np.float32)
        # 2nd finite difference over step k=2 measures fine local wobble relative to smooth curve
        d2 = pts[4:] - 2.0 * pts[2:-2] + pts[:-4]
        e = np.mean(np.hypot(d2[:, 0], d2[:, 1]))
        energies.append(float(e))
    if not energies:
        return float("nan")
    return float(np.median(energies))


def measure_ink_cadence_and_erasures(gray: np.ndarray, bin_ink: np.ndarray) -> tuple[float, float, float]:
    """Measure median ink darkness, horizontal ink-dip variance, and scraped-erasure score."""
    ink_vals = gray[bin_ink].astype(np.float32)
    bg_vals = gray[~bin_ink].astype(np.float32)
    if ink_vals.size < 100 or bg_vals.size < 100:
        return float("nan"), float("nan"), float("nan")

    bg_med = float(np.median(bg_vals))
    ink_contrast = float(bg_med - np.median(ink_vals))

    # Horizontal ink-dip variance across 64px vertical strips inside active ink pixels
    strip_means = []
    for x in range(0, gray.shape[1] - 64 + 1, 32):
        sub_mask = bin_ink[:, x : x + 64]
        if int(sub_mask.sum()) >= 100:
            strip_means.append(float(np.median(gray[:, x : x + 64][sub_mask])))
    dip_var = float(np.std(strip_means)) if len(strip_means) >= 4 else float("nan")

    # Scraped-erasure proxy: bright localized patches inside otherwise dense background with rough texture
    blur_bg = cv2.GaussianBlur(gray.astype(np.float32), (31, 31), 0)
    local_diff = gray.astype(np.float32) - blur_bg
    lap = np.abs(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F))
    erasure_mask = (~bin_ink) & (local_diff > 18.0) & (lap > float(np.percentile(lap, 75)))
    erasure_score = float(erasure_mask.mean())

    return ink_contrast, dip_var, erasure_score


def extract_crop_metrics(img_bgr: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    thresh = threshold_sauvola(gray, window_size=35, k=0.22)
    bin_ink = gray < thresh
    # Remove tiny 1-2px parchment specks
    bin_ink_u8 = cv2.morphologyEx(bin_ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    bin_ink = bin_ink_u8 > 0

    sw_med, sw_iqr, sw_ratio = measure_stroke_width(bin_ink)
    slant_deg, slant_r = measure_nib_slant(gray, bin_ink)
    wobble_px, band_n = measure_baseline_wobble(bin_ink)
    tremor = measure_micro_tremor(bin_ink)
    ink_contrast, dip_var, erasure_score = measure_ink_cadence_and_erasures(gray, bin_ink)

    return {
        "crop_ink_density": float(bin_ink.mean()),
        "stroke_width_med_px": sw_med,
        "stroke_width_iqr_px": sw_iqr,
        "thick_thin_ratio": sw_ratio,
        "nib_slant_deg": slant_deg,
        "nib_slant_concentration": slant_r,
        "baseline_wobble_px": wobble_px,
        "crop_line_bands": band_n,
        "micro_tremor_index": tremor,
        "ink_contrast": ink_contrast,
        "ink_dip_variance": dip_var,
        "erasure_candidate_score": erasure_score,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()

    ensure_data_dirs()
    boxes_path = CROP_BOXES_PARQUET.with_name("crop_boxes_pilot.parquet") if args.pilot else CROP_BOXES_PARQUET
    crops_df = pl.read_parquet(boxes_path).filter(pl.col("kind") == "text")

    crop_rows: list[dict] = []
    for r in tqdm(crops_df.to_dicts(), desc="Stroke metrology"):
        path = Path(r["crop_path"])
        if not path.exists():
            continue
        img_bgr = cv2.imread(str(path))
        if img_bgr is None:
            continue
        m = extract_crop_metrics(img_bgr)
        crop_rows.append(
            {
                "canvas_idx": r["canvas_idx"],
                "canvas_id": r["canvas_id"],
                "label": r["label"],
                "section": r["section"],
                "slot": r["slot"],
                **m,
            }
        )

    per_crop_df = pl.DataFrame(crop_rows)
    crop_out = FEATURES_DIR / ("stroke_metrology_crops_pilot.parquet" if args.pilot else "stroke_metrology_crops.parquet")
    per_crop_df.write_parquet(crop_out)

    metric_cols = [
        "crop_ink_density",
        "stroke_width_med_px",
        "stroke_width_iqr_px",
        "thick_thin_ratio",
        "nib_slant_deg",
        "nib_slant_concentration",
        "baseline_wobble_px",
        "crop_line_bands",
        "micro_tremor_index",
        "ink_contrast",
        "ink_dip_variance",
        "erasure_candidate_score",
    ]
    agg_exprs = [pl.col(c).median().alias(c) for c in metric_cols]
    agg_exprs.append(pl.col("stroke_width_med_px").std().alias("within_folio_stroke_std"))
    agg_exprs.append(pl.col("micro_tremor_index").std().alias("within_folio_tremor_std"))
    agg_exprs.append(pl.len().alias("n_text_crops"))

    folio_df = (
        per_crop_df.group_by(["canvas_idx", "canvas_id", "label", "section"])
        .agg(agg_exprs)
        .sort("canvas_idx")
    )
    folio_out = FEATURES_DIR / ("stroke_metrology_pilot.parquet" if args.pilot else "stroke_metrology.parquet")
    folio_df.write_parquet(folio_out)
    print(f"Saved {folio_out} ({len(folio_df)} folios, {len(per_crop_df)} text crops)")


if __name__ == "__main__":
    main()
