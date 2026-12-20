"""Stage 3A: Extract whole-folio parchment darkening, corner grime, pigment, and layout metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from scipy.signal import find_peaks
from tqdm import tqdm

from codex_lab.config import (
    FEATURES_DIR,
    FOLIOS_PARQUET,
    IIIF_SOURCES,
    ensure_data_dirs,
)
from codex_lab.layout import compute_ink_and_color_masks, detect_parchment_bbox, detect_two_columns


def _lab_stats(lab: np.ndarray, mask: np.ndarray) -> tuple[float, float, float, float, float]:
    """Return median L*, IQR L*, median a*, median b*, IQR b* (standard CIELAB scale)."""
    pts = lab[mask]
    if pts.shape[0] < 50:
        return (float("nan"),) * 5
    # OpenCV 8-bit Lab scaling -> standard CIELAB (L: 0..100, a/b: -128..127)
    L = pts[:, 0].astype(np.float32) * (100.0 / 255.0)
    a = pts[:, 1].astype(np.float32) - 128.0
    b = pts[:, 2].astype(np.float32) - 128.0
    l_q25, l_q50, l_q75 = np.percentile(L, [25, 50, 75])
    b_q25, b_q50, b_q75 = np.percentile(b, [25, 50, 75])
    return float(l_q50), float(l_q75 - l_q25), float(np.median(a)), float(b_q50), float(b_q75 - b_q25)


def _column_line_metrics(ink_sub: np.ndarray) -> tuple[int, float, float, float]:
    """Estimate line count, mean line pitch (px), pitch CV, and skew angle (deg)."""
    h, w = ink_sub.shape[:2]
    if h < 100 or w < 50:
        return 0, float("nan"), float("nan"), 0.0

    # Slight skew estimation via projection variance sweep (-2.5°..+2.5°)
    best_deg = 0.0
    best_var = -1.0
    cx, cy = w / 2.0, h / 2.0
    small = cv2.resize(ink_sub.astype(np.float32), (w // 2, h // 2))
    scx, scy = small.shape[1] / 2.0, small.shape[0] / 2.0
    for deg in np.linspace(-2.0, 2.0, 17):
        M = cv2.getRotationMatrix2D((scx, scy), float(deg), 1.0)
        rot = cv2.warpAffine(small, M, (small.shape[1], small.shape[0]))
        v = float(np.var(rot.mean(axis=1)))
        if v > best_var:
            best_var = v
            best_deg = float(deg)

    M_full = cv2.getRotationMatrix2D((cx, cy), best_deg, 1.0)
    deskew = cv2.warpAffine(ink_sub.astype(np.float32), M_full, (w, h))
    row_proj = deskew.mean(axis=1)
    row_smooth = cv2.GaussianBlur(row_proj.reshape(-1, 1), (1, 9), 0).ravel()
    if row_smooth.max() < 0.05:
        return 0, float("nan"), float("nan"), best_deg

    peaks, _ = find_peaks(
        row_smooth,
        distance=max(10, h // 100),
        prominence=max(0.02, 0.14 * float(row_smooth.max())),
    )
    if len(peaks) < 3:
        return int(len(peaks)), float("nan"), float("nan"), best_deg

    diffs = np.diff(peaks).astype(np.float32)
    # Trim extreme spacing outliers caused by rubric headers / blank paragraphs
    med = float(np.median(diffs))
    inliers = diffs[(diffs > 0.55 * med) & (diffs < 1.55 * med)]
    if len(inliers) < 2:
        inliers = diffs
    mean_pitch = float(np.mean(inliers))
    pitch_cv = float(np.std(inliers) / mean_pitch) if mean_pitch > 0 else float("nan")
    return int(len(peaks)), mean_pitch, pitch_cv, best_deg


def analyze_folio(img_bgr: np.ndarray, side: str | None) -> dict[str, object]:
    h, w = img_bgr.shape[:2]
    pbox = detect_parchment_bbox(img_bgr)
    px0, py0, px1, py1 = pbox
    pw, ph = px1 - px0, py1 - py0

    ink_mask, _ = compute_ink_and_color_masks(img_bgr)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    is_red = ((hue < 14) | (hue > 165)) & (sat > 90) & (val > 40)
    is_blue_green = (hue >= 70) & (hue <= 145) & (sat > 55) & (val > 30)
    is_ochre_gold = (hue >= 16) & (hue <= 36) & (sat > 110) & (val > 80)

    leaf_mask = np.zeros((h, w), dtype=bool)
    leaf_mask[py0:py1, px0:px1] = True
    leaf_area = max(1, int(leaf_mask.sum()))

    # Un-inked parchment pixels inside leaf
    parch_mask = leaf_mask & (~ink_mask) & (~is_red) & (~is_blue_green) & (val > 60)

    l_med, l_iqr, a_med, b_med, b_iqr = _lab_stats(lab, parch_mask)

    # Outer-thumb-corner grime gradient vs. clean upper-inner margin
    cw_box = max(30, int(0.14 * pw))
    ch_box = max(30, int(0.14 * ph))
    if side == "v":
        # Verso: outer thumb corner is bottom-left; inner upper is top-right
        outer_m = np.zeros((h, w), dtype=bool)
        outer_m[py1 - ch_box : py1, px0 : px0 + cw_box] = True
        inner_m = np.zeros((h, w), dtype=bool)
        inner_m[py0 : py0 + ch_box, px1 - cw_box : px1] = True
    else:
        # Recto: outer thumb corner is bottom-right; inner upper is top-left
        outer_m = np.zeros((h, w), dtype=bool)
        outer_m[py1 - ch_box : py1, px1 - cw_box : px1] = True
        inner_m = np.zeros((h, w), dtype=bool)
        inner_m[py0 : py0 + ch_box, px0 : px0 + cw_box] = True

    ol, _, _, ob, _ = _lab_stats(lab, outer_m & parch_mask)
    il, _, _, ib, _ = _lab_stats(lab, inner_m & parch_mask)
    # Positive corner_grime_dL means outer bottom corner is DARKER than upper inner margin
    corner_grime_dL = (il - ol) if (np.isfinite(il) and np.isfinite(ol)) else float("nan")
    corner_yellow_db = (ob - ib) if (np.isfinite(ib) and np.isfinite(ob)) else float("nan")

    # Column geometry & line density
    left_col, right_col, is_two = detect_two_columns(ink_mask, pbox)
    lines_l, pitch_l, cv_l, skew_l = (0, float("nan"), float("nan"), 0.0)
    lines_r, pitch_r, cv_r, skew_r = (0, float("nan"), float("nan"), 0.0)
    if left_col:
        lx0, ly0, lx1, ly1 = left_col
        lines_l, pitch_l, cv_l, skew_l = _column_line_metrics(ink_mask[ly0:ly1, lx0:lx1])
    if right_col:
        rx0, ry0, rx1, ry1 = right_col
        lines_r, pitch_r, cv_r, skew_r = _column_line_metrics(ink_mask[ry0:ry1, rx0:rx1])

    pitches = [p for p in (pitch_l, pitch_r) if np.isfinite(p)]
    cvs = [c for c in (cv_l, cv_r) if np.isfinite(c)]
    skews = [s for s in (skew_l, skew_r) if np.isfinite(s)]
    total_lines = lines_l + lines_r

    return {
        "parch_L_median": l_med,
        "parch_L_iqr": l_iqr,
        "parch_a_median": a_med,
        "parch_b_median": b_med,
        "parch_b_iqr": b_iqr,
        "corner_grime_dL": corner_grime_dL,
        "corner_yellow_db": corner_yellow_db,
        "ink_area_ratio": float((ink_mask & leaf_mask).sum() / leaf_area),
        "red_rubric_ratio": float((is_red & leaf_mask).sum() / leaf_area),
        "blue_green_ratio": float((is_blue_green & leaf_mask).sum() / leaf_area),
        "ochre_gold_ratio": float((is_ochre_gold & leaf_mask).sum() / leaf_area),
        "is_two_column": is_two,
        "lines_left": lines_l,
        "lines_right": lines_r,
        "lines_total": total_lines,
        "line_pitch_mean_px": float(np.mean(pitches)) if pitches else float("nan"),
        "line_pitch_cv": float(np.mean(cvs)) if cvs else float("nan"),
        "column_skew_deg": float(np.mean(skews)) if skews else float("nan"),
        "parch_width_px": pw,
        "parch_height_px": ph,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["loc", "kb"], default="loc")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()

    ensure_data_dirs()
    profile = IIIF_SOURCES[args.source]
    df = pl.read_parquet(FOLIOS_PARQUET).sort("canvas_idx")
    if args.pilot:
        df = df.filter(pl.col("is_pilot"))
    else:
        df = df.filter(pl.col("is_text_folio"))

    out_rows: list[dict] = []
    for r in tqdm(df.to_dicts(), desc="Parchment & layout"):
        img_path = profile.raw_dir / f"{r['canvas_id']}.jpg"
        if not img_path.exists():
            continue
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        feats = analyze_folio(img_bgr, side=r["side"])
        out_rows.append(
            {
                "canvas_idx": r["canvas_idx"],
                "canvas_id": r["canvas_id"],
                "label": r["label"],
                "folio_num": r["folio_num"],
                "side": r["side"],
                "folio_sort": r["folio_sort"],
                "section": r["section"],
                "is_illustration": r["is_illustration"],
                **feats,
            }
        )

    out_df = pl.DataFrame(out_rows)
    out_path = FEATURES_DIR / ("parchment_layout_pilot.parquet" if args.pilot else "parchment_layout.parquet")
    out_df.write_parquet(out_path)
    print(f"Saved {out_path} ({len(out_df)} folios)")

    if len(out_df) > 0:
        print("\nTop 5 darkest folios (lowest parchment L*):")
        print(
            out_df.sort("parch_L_median")
            .select("label", "section", "parch_L_median", "parch_b_median", "corner_grime_dL")
            .head(5)
        )


if __name__ == "__main__":
    main()
