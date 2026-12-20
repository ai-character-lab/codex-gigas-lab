"""Automated parchment, two-column text block, and blank-margin crop detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


@dataclass(frozen=True)
class CropBox:
    slot: str  # text_ul, text_ll, text_ur, text_lr, margin_outer, margin_bottom
    kind: Literal["text", "margin"]
    x: int
    y: int
    w: int
    h: int
    ink_ratio: float
    sat_ratio: float


@dataclass(frozen=True)
class PageLayout:
    parchment_bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) in tier1 pixels
    left_col: tuple[int, int, int, int] | None
    right_col: tuple[int, int, int, int] | None
    is_two_column: bool
    crops_tier1: list[CropBox]


def detect_parchment_bbox(img_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """Segment the parchment leaf from the dark studio backdrop."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    # Studio backdrop is dark; Otsu separates leaf cleanly.
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return (int(0.05 * w), int(0.03 * h), int(0.95 * w), int(0.97 * h))

    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    # Guard against degenerate detections
    if bw < 0.35 * w or bh < 0.45 * h:
        return (int(0.05 * w), int(0.03 * h), int(0.95 * w), int(0.97 * h))

    # Inward inset: generous margin on left/right so the thick stacked fore-edge of the 75kg book
    # never contaminates blank-margin skin forensics.
    pad_x = int(0.065 * bw)
    pad_y = int(0.025 * bh)
    return (
        max(0, x + pad_x),
        max(0, y + pad_y),
        min(w, x + bw - pad_x),
        min(h, y + bh - pad_y),
    )


def compute_ink_and_color_masks(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (dark_ink_mask, high_sat_pigment_mask)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Local adaptive threshold captures iron-gall ink even across darkened parchment
    ink = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        51,
        14,
    )
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Red/vermilion/blue/green saturated illuminations (avoiding beige parchment saturation)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    hue = hsv[:, :, 0]
    is_red = ((hue < 14) | (hue > 165)) & (sat > 95) & (val > 45)
    is_cool = (hue > 75) & (hue < 145) & (sat > 65) & (val > 35)
    color_mask = is_red | is_cool
    return (ink > 0), color_mask


def detect_two_columns(
    ink_mask: np.ndarray,
    parchment_bbox: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None, bool]:
    """Locate the two primary text columns using smoothed vertical ink projection."""
    x0, y0, x1, y1 = parchment_bbox
    pw, ph = x1 - x0, y1 - y0
    if pw < 100 or ph < 100:
        return None, None, False

    sub = ink_mask[y0:y1, x0:x1].astype(np.float32)
    # Focus on central vertical band (avoid running titles & catchwords)
    ry0, ry1 = int(0.08 * ph), int(0.92 * ph)
    col_proj = sub[ry0:ry1, :].mean(axis=0)
    k = max(9, (pw // 45) | 1)
    col_smooth = cv2.GaussianBlur(col_proj.reshape(1, -1), (k, 1), 0).ravel()

    # Check for central gutter valley between 38% and 62% of parchment width
    mid_lo, mid_hi = int(0.38 * pw), int(0.62 * pw)
    mid_slice = col_smooth[mid_lo:mid_hi]
    gutter_rel = mid_lo + int(np.argmin(mid_slice))
    gutter_val = float(col_smooth[gutter_rel])

    left_peak = float(np.max(col_smooth[int(0.08 * pw) : gutter_rel])) if gutter_rel > int(0.1 * pw) else 0.0
    right_peak = float(np.max(col_smooth[gutter_rel : int(0.92 * pw)])) if gutter_rel < int(0.9 * pw) else 0.0

    is_two = (
        left_peak > 0.06
        and right_peak > 0.06
        and gutter_val < 0.55 * min(left_peak, right_peak)
    )

    def _col_bounds(c_lo: int, c_hi: int) -> tuple[int, int, int, int]:
        seg = col_smooth[c_lo:c_hi]
        thresh = max(0.035, 0.28 * float(np.max(seg))) if seg.size else 0.05
        active = np.where(seg >= thresh)[0]
        if active.size < 10:
            ax0, ax1 = c_lo, c_hi
        else:
            ax0, ax1 = c_lo + int(active[0]), c_lo + int(active[-1])
        # Vertical bounds inside column
        row_proj = sub[:, ax0:ax1].mean(axis=1)
        row_smooth = cv2.GaussianBlur(row_proj.reshape(-1, 1), (1, 15), 0).ravel()
        rthresh = max(0.03, 0.22 * float(np.max(row_smooth))) if row_smooth.size else 0.05
        ractive = np.where(row_smooth >= rthresh)[0]
        if ractive.size < 20:
            ay0, ay1 = ry0, ry1
        else:
            ay0, ay1 = int(ractive[0]), int(ractive[-1])
        return (x0 + ax0, y0 + ay0, x0 + ax1, y0 + ay1)

    if is_two:
        left_col = _col_bounds(int(0.03 * pw), gutter_rel)
        right_col = _col_bounds(gutter_rel, int(0.97 * pw))
        return left_col, right_col, True

    single = _col_bounds(int(0.05 * pw), int(0.95 * pw))
    return single, None, False


def _window_line_peaks(ink_patch: np.ndarray) -> int:
    """Count horizontal text-line peaks inside a candidate window (body text ~6-14; display caps ~1-3)."""
    proj = ink_patch.astype(np.float32).mean(axis=1)
    if proj.size < 32 or float(proj.max()) < 0.08:
        return 0
    smooth = cv2.GaussianBlur(proj.reshape(-1, 1), (1, 5), 0).ravel()
    # Simple local-max peak count above 38% of max
    thresh = max(0.06, 0.38 * float(smooth.max()))
    mid = (smooth[1:-1] > smooth[:-2]) & (smooth[1:-1] >= smooth[2:]) & (smooth[1:-1] >= thresh)
    # Enforce minimum spacing by counting threshold crossings of smoothed signal
    above = smooth >= thresh
    crossings = int(np.sum(above[1:] & (~above[:-1])))
    return max(int(mid.sum()) // 2, crossings)


def _pick_best_window(
    ink_mask: np.ndarray,
    color_mask: np.ndarray,
    search_box: tuple[int, int, int, int],
    win_size: int,
    prefer_mode: Literal["text", "margin"],
    step: int = 24,
) -> CropBox:
    """Slide a square window inside search_box to choose the cleanest text or blank-margin patch."""
    h_img, w_img = ink_mask.shape[:2]
    sx0, sy0, sx1, sy1 = search_box
    sx0 = max(0, min(sx0, w_img - win_size))
    sy0 = max(0, min(sy0, h_img - win_size))
    sx1 = max(sx0 + win_size, min(sx1, w_img))
    sy1 = max(sy0 + win_size, min(sy1, h_img))

    best_score = -1e9
    best_x, best_y = sx0, sy0
    best_ink, best_sat = 0.0, 0.0

    for y in range(sy0, sy1 - win_size + 1, step):
        for x in range(sx0, sx1 - win_size + 1, step):
            patch_ink = ink_mask[y : y + win_size, x : x + win_size]
            patch_sat = color_mask[y : y + win_size, x : x + win_size]
            ink_r = float(patch_ink.mean())
            sat_r = float(patch_sat.mean())
            if prefer_mode == "text":
                # Ideal body text crop: solid iron-gall density (~0.14–0.24), near-zero colored initials,
                # AND strong horizontal line rhythm (rejects giant display caps & vertical fore-edge stripes).
                density_penalty = abs(ink_r - 0.19) * 3.5
                if ink_r < 0.07:
                    density_penalty += 2.5
                line_n = _window_line_peaks(patch_ink)
                # Body text inside a 256px tier-1 window normally has 6–15 horizontal lines
                line_bonus = 0.25 * min(line_n, 14) if line_n >= 4 else -1.8
                # Penalize strong vertical-only stripes (stacked book edges / binding gutters)
                v_std = float(patch_ink.mean(axis=0).std())
                h_std = float(patch_ink.mean(axis=1).std())
                vert_penalty = max(0.0, v_std - h_std * 1.4) * 8.0
                score = -density_penalty - sat_r * 16.0 + line_bonus - vert_penalty
            else:
                # Ideal blank parchment margin: minimal ink, minimal pigment, and low vertical stripe energy
                v_std = float(patch_ink.mean(axis=0).std())
                score = -ink_r * 22.0 - sat_r * 25.0 - v_std * 14.0
            if score > best_score:
                best_score = score
                best_x, best_y = x, y
                best_ink, best_sat = ink_r, sat_r

    return CropBox(
        slot="",
        kind=prefer_mode,
        x=best_x,
        y=best_y,
        w=win_size,
        h=win_size,
        ink_ratio=round(best_ink, 4),
        sat_ratio=round(best_sat, 4),
    )


def scale_box_to_native(
    box: CropBox,
    tier1_w: int,
    tier1_h: int,
    native_w: int,
    native_h: int,
    native_crop_px: int = 512,
) -> tuple[int, int, int, int]:
    """Map a tier-1 crop center to a safely clamped native-resolution IIIF pixel region."""
    cx = (box.x + box.w / 2.0) * (native_w / tier1_w)
    cy = (box.y + box.h / 2.0) * (native_h / tier1_h)
    size = min(native_crop_px, native_w, native_h)
    x = int(round(cx - size / 2.0))
    y = int(round(cy - size / 2.0))
    x = max(0, min(x, native_w - size))
    y = max(0, min(y, native_h - size))
    return (x, y, size, size)


def analyze_page_layout(
    img_bgr: np.ndarray,
    side: str | None = "r",
    tier1_crop_px: int = 256,
) -> PageLayout:
    """Detect parchment bounds, columns, 4 clean body-text patches, and 2 clean margin patches."""
    h, w = img_bgr.shape[:2]
    pbox = detect_parchment_bbox(img_bgr)
    px0, py0, px1, py1 = pbox
    ink_mask, color_mask = compute_ink_and_color_masks(img_bgr)
    left_col, right_col, is_two = detect_two_columns(ink_mask, pbox)

    win = min(tier1_crop_px, max(96, (px1 - px0) // 4), max(96, (py1 - py0) // 6))
    crops: list[CropBox] = []

    if is_two and left_col and right_col:
        for col_tag, col_box in (("l", left_col), ("r", right_col)):
            cx0, cy0, cx1, cy1 = col_box
            ch = cy1 - cy0
            ymid = cy0 + ch // 2
            upper_box = (cx0, cy0 + int(0.05 * ch), cx1, min(cy1, ymid + int(0.08 * ch)))
            lower_box = (cx0, max(cy0, ymid - int(0.08 * ch)), cx1, cy1 - int(0.04 * ch))
            cu = _pick_best_window(ink_mask, color_mask, upper_box, win, "text")
            cl = _pick_best_window(ink_mask, color_mask, lower_box, win, "text")
            crops.append(CropBox(f"text_u{col_tag}", "text", cu.x, cu.y, cu.w, cu.h, cu.ink_ratio, cu.sat_ratio))
            crops.append(CropBox(f"text_l{col_tag}", "text", cl.x, cl.y, cl.w, cl.h, cl.ink_ratio, cl.sat_ratio))
        text_x0 = min(left_col[0], right_col[0])
        text_x1 = max(left_col[2], right_col[2])
        text_y1 = max(left_col[3], right_col[3])
    elif left_col:
        cx0, cy0, cx1, cy1 = left_col
        ch, cw = cy1 - cy0, cx1 - cx0
        xmid, ymid = cx0 + cw // 2, cy0 + ch // 2
        quads = [
            ("text_ul", (cx0, cy0, xmid, ymid)),
            ("text_ur", (xmid, cy0, cx1, ymid)),
            ("text_ll", (cx0, ymid, xmid, cy1)),
            ("text_lr", (xmid, ymid, cx1, cy1)),
        ]
        for slot, qb in quads:
            c = _pick_best_window(ink_mask, color_mask, qb, win, "text")
            crops.append(CropBox(slot, "text", c.x, c.y, c.w, c.h, c.ink_ratio, c.sat_ratio))
        text_x0, text_x1, text_y1 = cx0, cx1, cy1
    else:
        text_x0 = px0 + int(0.1 * (px1 - px0))
        text_x1 = px1 - int(0.1 * (px1 - px0))
        text_y1 = py1 - int(0.1 * (py1 - py0))

    # Margin patches: evaluate BOTH left and right outer margins plus central inter-column gutter,
    # and pick whichever actually has the cleanest blank un-inked parchment (never trusting a hardcoded side).
    m_win = min(tier1_crop_px, max(64, int(0.11 * (px1 - px0))), max(64, int(0.10 * (py1 - py0))))
    side_candidates = []
    if (text_x0 - px0) >= m_win:
        side_candidates.append((px0, py0 + int(0.12 * (py1 - py0)), text_x0, py1 - int(0.10 * (py1 - py0))))
    if (px1 - text_x1) >= m_win:
        side_candidates.append((text_x1, py0 + int(0.12 * (py1 - py0)), px1, py1 - int(0.10 * (py1 - py0))))
    if not side_candidates:
        side_candidates.append((px0, py0 + int(0.12 * (py1 - py0)), px0 + m_win + 16, py1 - int(0.10 * (py1 - py0))))

    best_mo = None
    for cand in side_candidates:
        m = _pick_best_window(ink_mask, color_mask, cand, m_win, "margin", step=14)
        if best_mo is None or (m.ink_ratio + m.sat_ratio) < (best_mo.ink_ratio + best_mo.sat_ratio):
            best_mo = m
    mo = best_mo

    # Bottom margin: strictly below text_y1 when room exists, avoiding running footers
    b_top = max(py0, min(text_y1 + 6, py1 - m_win - 4))
    bottom_candidates = (
        px0 + int(0.14 * (px1 - px0)),
        b_top,
        px1 - int(0.14 * (px1 - px0)),
        py1,
    )
    mb = _pick_best_window(ink_mask, color_mask, bottom_candidates, m_win, "margin", step=14)
    # If chosen side margin still had >3% ink (e.g., wide margin gloss or thick edge stack),
    # fall back to a second non-overlapping patch along the spotless bottom margin.
    if mo.ink_ratio > 0.03 and (bottom_candidates[2] - bottom_candidates[0]) > m_win * 2.2:
        alt_x0 = bottom_candidates[0] if mb.x > (bottom_candidates[0] + bottom_candidates[2]) // 2 else mb.x + m_win + 16
        alt_box = (alt_x0, b_top, min(bottom_candidates[2], alt_x0 + m_win * 2), py1)
        if alt_box[2] - alt_box[0] >= m_win:
            mo = _pick_best_window(ink_mask, color_mask, alt_box, m_win, "margin", step=14)

    crops.append(CropBox("margin_outer", "margin", mo.x, mo.y, mo.w, mo.h, mo.ink_ratio, mo.sat_ratio))
    crops.append(CropBox("margin_bottom", "margin", mb.x, mb.y, mb.w, mb.h, mb.ink_ratio, mb.sat_ratio))

    return PageLayout(
        parchment_bbox=pbox,
        left_col=left_col,
        right_col=right_col,
        is_two_column=is_two,
        crops_tier1=crops,
    )
