"""Stage 10: Scientific hardening audit — binding-curvature stress test, rubric-masked
all-codex one-scribe test, and 3-mode external 12th/13th-century second-scribe calibration."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import cv2
import httpx
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import find_peaks
from scipy.stats import spearmanr
from skimage.filters import threshold_sauvola
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import torch
from tqdm import tqdm

from codex_lab.config import (
    CONTACT_SHEETS_DIR,
    CROP_BOXES_PARQUET,
    DATA_ROOT,
    DINOV2_MODEL_NAME,
    FEATURES_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    SEED,
    USER_AGENT,
    configure_model_caches,
    ensure_data_dirs,
    get_device,
)
from codex_lab.layout import analyze_page_layout
from codex_lab.theme import PALETTE, add_editorial_footer, apply_matplotlib_theme, save_figure

CONTROL_DIR = DATA_ROOT / "control_manuscripts"
CONTROL_MANIFESTS: dict[str, dict[str, str]] = {
    "engelberg_bke0003": {
        "label": "Engelberg Cod. 3 (Richene, 12th c.)",
        "short": "Engelberg",
        "manifest_url": "https://www.e-codices.unifr.ch/metadata/iiif/bke-0003/manifest.json",
        "color": "#A62C2B",
    },
    "stgallen_csg0076": {
        "label": "St. Gallen Cod. Sang. 76 (12th c.)",
        "short": "St. Gallen",
        "manifest_url": "https://www.e-codices.unifr.ch/metadata/iiif/csg-0076/manifest.json",
        "color": "#B8862D",
    },
    "bodmer_28": {
        "label": "Cod. Bodmer 28 (13th c. Gothic)",
        "short": "Bodmer 28",
        "manifest_url": "https://www.e-codices.unifr.ch/metadata/iiif/fmb-cb-0028/manifest.json",
        "color": "#2E6F5E",
    },
}


def _load_font(size: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def mask_rubric_pixels(img_bgr: np.ndarray) -> np.ndarray:
    """Replace saturated red/vermilion/blue/green rubric & initials with local parchment median."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    is_red = ((h < 15) | (h > 163)) & (s > 80) & (v > 40)
    is_cool = (h >= 70) & (h <= 148) & (s > 55) & (v > 30)
    rubric_mask = is_red | is_cool
    if not rubric_mask.any():
        return img_bgr

    out = img_bgr.copy()
    # Slight dilation catches anti-aliased red fringe halos
    rubric_mask = cv2.dilate(rubric_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    bg_mask = ~rubric_mask
    if int(bg_mask.sum()) < 50:
        return img_bgr
    # Replace rubric with bright (75th-pct) parchment tone so it vanishes into background
    for ch in range(3):
        val = int(np.percentile(img_bgr[:, :, ch][bg_mask], 75))
        out[:, :, ch][rubric_mask] = val
    return out


def make_ink_only_crop(
    img_bgr: np.ndarray,
    scale_factor: float = 1.0,
    target_size: int = 256,
    mask_rubric: bool = True,
) -> np.ndarray:
    """Create a parchment-color, lighting, contrast, and rubric-invariant FULL-BLEED grayscale ink crop.

    Uses background division + percentile contrast normalization (rather than brittle binary Sauvola),
    preserving every delicate sepia pen stroke at identical ink contrast across all archives.
    """
    work = mask_rubric_pixels(img_bgr) if mask_rubric else img_bgr
    if abs(scale_factor - 1.0) > 0.03:
        new_w = max(target_size, int(round(work.shape[1] * scale_factor)))
        new_h = max(target_size, int(round(work.shape[0] * scale_factor)))
        interp = cv2.INTER_CUBIC if scale_factor > 1.0 else cv2.INTER_AREA
        work = cv2.resize(work, (new_w, new_h), interpolation=interp)

    # Strict full-bleed center crop (never pad with white borders that DINOv2 could cheat on!)
    h, w = work.shape[:2]
    y0 = max(0, (h - target_size) // 2)
    x0 = max(0, (w - target_size) // 2)
    work = work[y0 : y0 + target_size, x0 : x0 + target_size]
    if work.shape[0] != target_size or work.shape[1] != target_size:
        work = cv2.resize(work, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Divide out slow illumination / staining gradient (local parchment background -> 1.0)
    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    bg = np.maximum(bg, 20.0)
    norm = gray / bg
    # Map darkest 2% of pixels (ink strokes) -> 20, background median (p75) -> 255 uniformly
    lo = float(np.percentile(norm, 2.0))
    hi = float(np.percentile(norm, 75.0))
    if hi - lo < 0.04:
        # Blank parchment patch with near-zero ink: keep clean uniform white
        out_gray = np.full((target_size, target_size), 250, dtype=np.uint8)
    else:
        scaled = (norm - lo) / max(hi - lo, 1e-4)
        out_gray = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_gray, cv2.COLOR_GRAY2RGB)


def estimate_crop_line_pitch(img_bgr: np.ndarray) -> float:
    """Estimate vertical text-line pitch (px) inside a 256x256 body-text crop via projection peaks."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)
    # Remove tiny deskew jitter by testing -3..+3 degrees
    h, w = ink.shape
    best_proj = ink.mean(axis=1).astype(np.float32)
    best_var = float(np.var(best_proj))
    for deg in (-2.0, -1.0, 1.0, 2.0):
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
        rot = cv2.warpAffine(ink.astype(np.float32), M, (w, h))
        p = rot.mean(axis=1)
        v = float(np.var(p))
        if v > best_var:
            best_var = v
            best_proj = p

    smooth = cv2.GaussianBlur(best_proj.reshape(-1, 1), (1, 5), 0).ravel()
    if smooth.max() < 8.0:
        return float("nan")
    peaks, _ = find_peaks(smooth, distance=10, prominence=max(5.0, 0.16 * float(smooth.max())))
    if len(peaks) < 3:
        return float("nan")
    gaps = np.diff(peaks).astype(np.float32)
    med = float(np.median(gaps))
    inliers = gaps[(gaps > 0.55 * med) & (gaps < 1.55 * med)]
    return float(np.median(inliers)) if len(inliers) >= 2 else med


def run_test_a_binding_curvature() -> dict:
    """Test A: Separate real calligraphic drift from thick-codex binding curvature."""
    crops = pl.read_parquet(FEATURES_DIR / "stroke_metrology_crops.parquet")
    scores = pl.read_parquet(RESULTS_DIR / "folio_scores.parquet")

    # Join metadata onto crop level; exclude illustrations, blank leaves & dark-stained hinge
    meta = scores.select(
        "canvas_id", "folio_sort", "side", "parch_L_median",
        "column_skew_deg", "glcm_contrast", "is_illustration", "ink_area_ratio",
    )
    df = (
        crops.join(meta, on="canvas_id", how="inner")
        .filter(
            (~pl.col("is_illustration"))
            & (pl.col("parch_L_median") >= 52.0)
            & (pl.col("ink_area_ratio") >= 0.10)
        )
        .with_columns(
            pl.when(pl.col("slot").is_in(["text_ul", "text_ll"]))
            .then(pl.lit("left"))
            .otherwise(pl.lit("right"))
            .alias("col_side")
        )
    )

    col_agg = (
        df.group_by(["canvas_id", "label", "folio_sort", "side", "col_side"])
        .agg(
            pl.col("nib_slant_deg").median().alias("nib_slant_deg"),
            pl.col("baseline_wobble_px").median().alias("baseline_wobble_px"),
            pl.col("column_skew_deg").first().alias("column_skew_deg"),
            pl.col("parch_L_median").first().alias("parch_L_median"),
            pl.col("glcm_contrast").first().alias("glcm_contrast"),
        )
        .sort("folio_sort")
    )

    left_df = col_agg.filter(pl.col("col_side") == "left")
    right_df = col_agg.filter(pl.col("col_side") == "right")

    # Paired intra-page asymmetry (right - left)
    paired = (
        left_df.select("canvas_id", "label", "folio_sort", "side", "column_skew_deg", "parch_L_median", "glcm_contrast",
                       pl.col("nib_slant_deg").alias("slant_L"),
                       pl.col("baseline_wobble_px").alias("wobble_L"))
        .join(
            right_df.select("canvas_id", pl.col("nib_slant_deg").alias("slant_R"),
                            pl.col("baseline_wobble_px").alias("wobble_R")),
            on="canvas_id",
            how="inner",
        )
        .with_columns(
            (pl.col("slant_R") - pl.col("slant_L")).alias("slant_diff_RL"),
            (0.5 * (pl.col("slant_R") + pl.col("slant_L"))).alias("slant_mean"),
            (pl.col("wobble_R") - pl.col("wobble_L")).alias("wobble_diff_RL"),
            (0.5 * (pl.col("wobble_R") + pl.col("wobble_L"))).alias("wobble_mean"),
        )
        .sort("folio_sort")
    )

    def _sp(sub: pl.DataFrame, xcol: str, ycol: str) -> dict:
        d = sub.select(xcol, ycol).drop_nulls()
        xv = d[xcol].to_numpy().astype(np.float64)
        yv = d[ycol].to_numpy().astype(np.float64)
        ok = np.isfinite(xv) & np.isfinite(yv)
        if int(ok.sum()) < 10:
            return {"rho": float("nan"), "p": float("nan"), "n": int(ok.sum())}
        rho, p = spearmanr(xv[ok], yv[ok])
        return {"rho": round(float(rho), 4), "p": float(p), "n": int(ok.sum())}

    def _resid_sp(sub: pl.DataFrame, ycol: str) -> tuple[np.ndarray, np.ndarray, dict]:
        d = sub.select("folio_sort", "side", "column_skew_deg", "parch_L_median", "glcm_contrast", ycol).drop_nulls()
        x_ord = d["folio_sort"].to_numpy().astype(np.float64)
        y = d[ycol].to_numpy().astype(np.float64)
        is_v = (d["side"] == "v").cast(pl.Float64).to_numpy()
        X_conf = np.column_stack([
            is_v,
            d["column_skew_deg"].to_numpy().astype(np.float64),
            d["parch_L_median"].to_numpy().astype(np.float64),
            d["glcm_contrast"].to_numpy().astype(np.float64),
        ])
        ok = np.isfinite(x_ord) & np.isfinite(y) & np.all(np.isfinite(X_conf), axis=1)
        x_ord, y, X_conf = x_ord[ok], y[ok], X_conf[ok]
        Xs = StandardScaler().fit_transform(X_conf)
        reg = Ridge(alpha=1.0).fit(Xs, y)
        y_adj = y - reg.predict(Xs) + np.mean(y)
        rho, p = spearmanr(x_ord, y_adj)
        return x_ord, y_adj, {"rho": round(float(rho), 4), "p": float(p), "n": int(ok.sum())}

    # Quadratic mid-codex check (centered at f. 155, where a 22 cm thick codex lies flattest)
    f_all = paired["folio_sort"].to_numpy()
    s_mean = paired["slant_mean"].to_numpy()
    valid_s = np.isfinite(s_mean)
    fc = (f_all[valid_s] - 155.0) / 155.0
    ys = s_mean[valid_s]
    lin_r2 = float(np.corrcoef(fc, ys)[0, 1] ** 2)
    poly_coef = np.polyfit(fc, ys, 2)
    yhat_q = np.polyval(poly_coef, fc)
    quad_r2 = float(1.0 - np.var(ys - yhat_q) / max(np.var(ys), 1e-8))

    recto_p = paired.filter(pl.col("side") == "r")
    verso_p = paired.filter(pl.col("side") == "v")

    x_s_adj, y_s_adj, slant_adj_stat = _resid_sp(paired, "slant_mean")
    x_w_adj, y_w_adj, wobble_adj_stat = _resid_sp(paired, "wobble_mean")

    res = {
        "n_paired_folios": int(len(paired)),
        "nib_slant_left_col": _sp(left_df, "folio_sort", "nib_slant_deg"),
        "nib_slant_right_col": _sp(right_df, "folio_sort", "nib_slant_deg"),
        "nib_slant_recto": _sp(recto_p, "folio_sort", "slant_mean"),
        "nib_slant_verso": _sp(verso_p, "folio_sort", "slant_mean"),
        "nib_slant_asymmetry_RL": _sp(paired, "folio_sort", "slant_diff_RL"),
        "nib_slant_asymmetry_RL_recto": _sp(recto_p, "folio_sort", "slant_diff_RL"),
        "nib_slant_asymmetry_RL_verso": _sp(verso_p, "folio_sort", "slant_diff_RL"),
        "nib_slant_skew_adjusted": slant_adj_stat,
        "baseline_wobble_left_col": _sp(left_df, "folio_sort", "baseline_wobble_px"),
        "baseline_wobble_right_col": _sp(right_df, "folio_sort", "baseline_wobble_px"),
        "baseline_wobble_recto": _sp(recto_p, "folio_sort", "wobble_mean"),
        "baseline_wobble_verso": _sp(verso_p, "folio_sort", "wobble_mean"),
        "baseline_wobble_skew_adjusted": wobble_adj_stat,
        "mid_codex_quadratic_check": {
            "linear_r2": round(lin_r2, 4),
            "quadratic_r2": round(quad_r2, 4),
            "delta_r2_from_curve": round(quad_r2 - lin_r2, 4),
        },
    }

    # Diagnostic classification
    lr_agree = (
        res["nib_slant_left_col"]["rho"] * res["nib_slant_right_col"]["rho"] > 0
        and res["nib_slant_recto"]["rho"] * res["nib_slant_verso"]["rho"] > 0
    )
    asym_strong = abs(res["nib_slant_asymmetry_RL"]["rho"]) > 0.15 and res["nib_slant_asymmetry_RL"]["p"] < 0.01
    slant_survives = abs(slant_adj_stat["rho"]) > 0.12 and slant_adj_stat["p"] < 0.001
    if lr_agree and slant_survives and not asym_strong:
        verdict = "CONFIRMED_BIOLOGICAL_OR_SESSION_DRIFT"
    elif lr_agree and slant_survives and asym_strong:
        verdict = "MIXED_CURVATURE_AND_REAL_DRIFT"
    elif not slant_survives:
        verdict = "BINDING_CURVATURE_OR_SKEW_ARTIFACT"
    else:
        verdict = "INCONCLUSIVE_MIXED_SIGNAL"
    res["verdict"] = verdict

    # Figure 07: Binding curvature vs aging
    apply_matplotlib_theme()
    fig, axes = plt.subplots(3, 1, figsize=(14.5, 10.5), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.89, bottom=0.07, hspace=0.28)

    def _rmed(x: np.ndarray, y: np.ndarray, win: int = 17) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(x)
        xs, ys = x[order], y[order]
        out = np.full_like(ys, np.nan, dtype=np.float64)
        h = win // 2
        for i in range(len(ys)):
            seg = ys[max(0, i - h) : min(len(ys), i + h + 1)]
            ok = seg[np.isfinite(seg)]
            if len(ok):
                out[i] = float(np.median(ok))
        return xs, out

    ax = axes[0]
    lx, ly = _rmed(left_df["folio_sort"].to_numpy(), left_df["nib_slant_deg"].to_numpy())
    rx, ry = _rmed(right_df["folio_sort"].to_numpy(), right_df["nib_slant_deg"].to_numpy())
    ax.plot(lx, ly, color=PALETTE["ultramarine"], lw=2.0, label=f"Left column (rho={res['nib_slant_left_col']['rho']:+.3f}, p={res['nib_slant_left_col']['p']:.1e})")
    ax.plot(rx, ry, color=PALETTE["vermilion"], lw=2.0, label=f"Right column (rho={res['nib_slant_right_col']['rho']:+.3f}, p={res['nib_slant_right_col']['p']:.1e})")
    ax.axvline(155, color=PALETTE["umber"], ls=":", lw=1.0, alpha=0.6)
    ax.set_ylabel("Nib Slant (deg)", fontweight="bold")
    ax.set_title("A. Intra-Page Column Consistency: Left vs. Right Column Nib Slant (17-folio median)", fontsize=11.5)
    ax.legend(loc="best")

    ax = axes[1]
    rd_x, rd_y = _rmed(recto_p["folio_sort"].to_numpy(), recto_p["slant_diff_RL"].to_numpy())
    vd_x, vd_y = _rmed(verso_p["folio_sort"].to_numpy(), verso_p["slant_diff_RL"].to_numpy())
    ax.axhline(0, color=PALETTE["ink"], lw=0.8, alpha=0.5)
    ax.plot(rd_x, rd_y, color=PALETTE["ochre"], lw=1.9, label=f"Recto (R - L)  rho={res['nib_slant_asymmetry_RL_recto']['rho']:+.3f}")
    ax.plot(vd_x, vd_y, color=PALETTE["verdigris"], lw=1.9, label=f"Verso (R - L)  rho={res['nib_slant_asymmetry_RL_verso']['rho']:+.3f}")
    ax.axvline(155, color=PALETTE["umber"], ls=":", lw=1.0, alpha=0.6)
    ax.set_ylabel("R - L Slant\nAsymmetry (deg)", fontweight="bold")
    ax.set_title(f"B. Binding-Curvature Diagnostic: Intra-Page (Right - Left) Asymmetry (Overall rho={res['nib_slant_asymmetry_RL']['rho']:+.3f}, p={res['nib_slant_asymmetry_RL']['p']:.1e})", fontsize=11.5)
    ax.legend(loc="best")

    ax = axes[2]
    sx_s, sy_s = _rmed(x_s_adj, y_s_adj)
    ax.scatter(x_s_adj, y_s_adj, s=10, color=PALETTE["ultramarine"], alpha=0.25)
    ax.plot(sx_s, sy_s, color=PALETTE["ultramarine"], lw=2.2, label=f"Skew/side-adjusted nib slant (rho={slant_adj_stat['rho']:+.3f}, p={slant_adj_stat['p']:.1e})")
    ax.set_ylabel("Adjusted Nib\nSlant (deg)", fontweight="bold", color=PALETTE["ultramarine"])
    ax2 = ax.twinx()
    wx_s, wy_s = _rmed(x_w_adj, y_w_adj)
    ax2.plot(wx_s, wy_s, color=PALETTE["vermilion"], lw=2.0, ls="--", label=f"Skew/side-adjusted wobble (rho={wobble_adj_stat['rho']:+.3f}, p={wobble_adj_stat['p']:.1e})")
    ax2.set_ylabel("Adjusted Wobble (px)", fontweight="bold", color=PALETTE["vermilion"])
    ax.set_xlabel("Codex Gigas Folio Position (f. 1r - f. 312v)  |  Dotted line = f. 155 mid-codex", fontsize=10, fontweight="bold")
    ax.set_title(f"C. Residual Drift After Regressing Out Column Skew, Recto/Verso & Parchment Confounders (Quad dR2={res['mid_codex_quadratic_check']['delta_r2_from_curve']:+.3f})", fontsize=11.2)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.3)

    fig.suptitle(f"Binding-Curvature vs. Real Drift Stress Test - Verdict: {verdict.replace('_', ' ')}", fontsize=13.5, fontweight="bold", y=0.96)
    add_editorial_footer(fig, note=f"n={len(paired)} paired clean body-text folios (excluding blanks, illustrations, and dark-stained hinge).")
    save_figure(fig, FIGURES_DIR, "07_binding_curvature_vs_aging")

    print("\n=== TEST A: BINDING CURVATURE VS. REAL DRIFT ===")
    print(f"Verdict: {verdict}")
    print(json.dumps(res, indent=2))
    return res


async def fetch_control_manuscripts(n_per_ms: int = 10) -> list[dict]:
    """Download 10 evenly spaced interior body-text folios from each of 3 e-codices Benedictine/Gothic Bibles."""
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT, "Connection": "close"}
    limits = httpx.Limits(max_keepalive_connections=0, max_connections=6)
    records: list[dict] = []

    async with httpx.AsyncClient(timeout=25.0, limits=limits, follow_redirects=True, headers=headers) as client:
        for ms_id, meta in CONTROL_MANIFESTS.items():
            ms_dir = CONTROL_DIR / ms_id
            ms_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = ms_dir / "manifest.json"
            if manifest_path.exists():
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
            else:
                r = await client.get(meta["manifest_url"])
                r.raise_for_status()
                m = r.json()
                manifest_path.write_text(json.dumps(m), encoding="utf-8")

            canvases = m["sequences"][0]["canvases"]
            lo = int(0.18 * len(canvases))
            hi = int(0.82 * len(canvases))
            idxs = np.linspace(lo, hi, n_per_ms, dtype=int)

            for k, ci in enumerate(idxs):
                c = canvases[int(ci)]
                lbl = str(c.get("label", f"c{ci}"))
                svc = c["images"][0]["resource"]["service"]
                sid = (svc.get("@id") or svc.get("id")).rstrip("/")
                url = f"{sid}/full/1400,/0/default.jpg"
                dest = ms_dir / f"p{k:02d}_c{int(ci):04d}.jpg"
                if not dest.exists() or dest.stat().st_size < 10_000:
                    resp = await client.get(url)
                    if resp.status_code == 200 and len(resp.content) > 10_000:
                        dest.write_bytes(resp.content)
                    else:
                        print(f"  WARN {ms_id} {lbl}: HTTP {resp.status_code}")
                        continue
                records.append({
                    "ms_id": ms_id,
                    "ms_label": meta["label"],
                    "ms_short": meta["short"],
                    "color": meta["color"],
                    "canvas_idx": int(ci),
                    "label": lbl,
                    "image_path": str(dest),
                })
    print(f"Control manuscripts ready: {len(records)} pages across {len(CONTROL_MANIFESTS)} manuscripts")
    return records


def load_dinov2(device: str):
    import timm

    model = timm.create_model(DINOV2_MODEL_NAME, pretrained=True, num_classes=0)
    model.eval().to(device)
    cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**cfg, is_training=False)
    return model, transform


@torch.inference_mode()
def embed_rgb_arrays(
    arrays: list[np.ndarray],
    model,
    transform,
    device: str,
    batch_size: int = 32,
    desc: str = "DINOv2 MPS",
) -> np.ndarray:
    vecs: list[np.ndarray] = []
    for i in tqdm(range(0, len(arrays), batch_size), desc=desc):
        imgs = [transform(Image.fromarray(a)) for a in arrays[i : i + batch_size]]
        x = torch.stack(imgs, dim=0).to(device)
        out = model(x)
        out = torch.nn.functional.normalize(out, dim=-1)
        vecs.append(out.cpu().numpy().astype(np.float32))
    return np.vstack(vecs) if vecs else np.zeros((0, 384), dtype=np.float32)


def cross_validated_centroid_distances(X_herman: np.ndarray, X_ext: np.ndarray, n_splits: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Zero-leakage 5-fold CV cosine distance to Herman centroid."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    herman_dist = np.zeros(len(X_herman), dtype=np.float32)
    ext_fold_dists = []
    for tr_idx, va_idx in kf.split(X_herman):
        c = X_herman[tr_idx].mean(axis=0)
        c /= max(np.linalg.norm(c), 1e-8)
        herman_dist[va_idx] = 1.0 - (X_herman[va_idx] @ c)
        ext_fold_dists.append(1.0 - (X_ext @ c))
    ext_dist = np.mean(np.vstack(ext_fold_dists), axis=0)
    return herman_dist, ext_dist


def run_test_bc_calibration(control_records: list[dict]) -> dict:
    """Tests B & C: 3-mode (RGB / Ink-Only Binary / Scale-Matched Binary) second-scribe calibration
    plus rubric-neutralized full-codex one-scribe test (~550+ folios)."""
    # 1. Load Codex Gigas crops, filtering ONLY true blanks, illustrations, and dark-stained hinge
    #    (KEEPING rubricated Gospels/NT/OT pages!)
    crops_df = pl.read_parquet(CROP_BOXES_PARQUET).filter(pl.col("kind") == "text")
    scores_df = pl.read_parquet(RESULTS_DIR / "folio_scores.parquet").select(
        "canvas_id", "is_illustration", "parch_L_median", "ink_area_ratio", "section", "folio_sort",
    )
    herman_crops_df = (
        crops_df.join(scores_df, on="canvas_id", how="inner")
        .filter(
            (~pl.col("is_illustration"))
            & (pl.col("parch_L_median") >= 52.0)
            & (pl.col("ink_ratio") >= 0.08)
            & (pl.col("ink_area_ratio") >= 0.08)
        )
        .sort(["canvas_idx", "slot"])
    )

    # Slice external control manuscript body-text crops at LARGE context (512x512 around detected center)
    # so scale-matching DOWN to Herman's 16px line pitch produces 100% FULL-BLEED 256x256 text with ZERO borders!
    ext_crops_meta: list[dict] = []
    ext_raw_bgr: list[np.ndarray] = []
    ext_large_bgr: list[np.ndarray] = []
    ext_pitches: dict[str, list[float]] = {k: [] for k in CONTROL_MANIFESTS}
    for rec in tqdm(control_records, desc="Control layout + crop slice"):
        im = cv2.imread(rec["image_path"])
        if im is None:
            continue
        ih, iw = im.shape[:2]
        side = "v" if "v" in rec["label"].lower() else "r"
        lay = analyze_page_layout(im, side=side, tier1_crop_px=256)
        for c in lay.crops_tier1:
            if c.kind != "text" or c.ink_ratio < 0.08:
                continue
            crop = im[c.y : c.y + c.h, c.x : c.x + c.w]
            if crop.shape[0] < 128 or crop.shape[1] < 128:
                continue
            if crop.shape[0] != 256 or crop.shape[1] != 256:
                crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
            # Expanded 512x512 window centered on same coordinate (clamped to page bounds)
            cx = c.x + c.w // 2
            cy = c.y + c.h // 2
            lw = min(512, iw)
            lh = min(512, ih)
            lx0 = max(0, min(cx - lw // 2, iw - lw))
            ly0 = max(0, min(cy - lh // 2, ih - lh))
            large_crop = im[ly0 : ly0 + lh, lx0 : lx0 + lw]
            pitch = estimate_crop_line_pitch(crop)
            if np.isfinite(pitch):
                ext_pitches[rec["ms_id"]].append(pitch)
            ext_raw_bgr.append(crop)
            ext_large_bgr.append(large_crop)
            ext_crops_meta.append({
                "ms_id": rec["ms_id"],
                "ms_label": rec["ms_label"],
                "ms_short": rec["ms_short"],
                "color": rec["color"],
                "page_key": f"{rec['ms_id']}__{rec['label']}",
                "label": rec["label"],
                "slot": c.slot,
                "pitch": pitch,
            })

    # Estimate Herman median line pitch from a stratified sample of 120 body-text crops
    h_rows = herman_crops_df.to_dicts()
    sample_idx = np.linspace(0, len(h_rows) - 1, min(120, len(h_rows)), dtype=int)
    h_pitches = []
    for si in sample_idx:
        im = cv2.imread(h_rows[int(si)]["crop_path"])
        if im is not None:
            pt = estimate_crop_line_pitch(im)
            if np.isfinite(pt):
                h_pitches.append(pt)
    herman_med_pitch = float(np.median(h_pitches)) if h_pitches else 17.0
    ms_scale_factors = {}
    print(f"\nMedian text-line pitch (px): Herman={herman_med_pitch:.2f}")
    for ms_id, pts in ext_pitches.items():
        mp = float(np.median(pts)) if pts else herman_med_pitch
        sf = float(np.clip(herman_med_pitch / max(mp, 5.0), 0.5, 2.0))
        ms_scale_factors[ms_id] = {"median_pitch_px": round(mp, 2), "scale_to_herman": round(sf, 3)}
        print(f"  {ms_id:20s}: pitch={mp:.2f}px -> scale_to_herman={sf:.3f}")

    # Load all Herman crops (grouped by folio)
    h_meta_kept: list[dict] = []
    h_m1: list[np.ndarray] = []
    h_m2: list[np.ndarray] = []
    for r in tqdm(h_rows, desc="Preprocess Codex Gigas crops"):
        bgr = cv2.imread(r["crop_path"])
        if bgr is None:
            continue
        if bgr.shape[0] != 256 or bgr.shape[1] != 256:
            bgr = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
        h_m1.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h_m2.append(make_ink_only_crop(bgr, scale_factor=1.0, target_size=256, mask_rubric=True))
        h_meta_kept.append(r)

    # Preprocess external control crops for all 3 modes (Mode 3 uses large_crop so zero borders!)
    e_m1: list[np.ndarray] = []
    e_m2: list[np.ndarray] = []
    e_m3: list[np.ndarray] = []
    for bgr, large_bgr, meta in zip(ext_raw_bgr, ext_large_bgr, ext_crops_meta):
        sf = ms_scale_factors[meta["ms_id"]]["scale_to_herman"]
        e_m1.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        e_m2.append(make_ink_only_crop(bgr, scale_factor=1.0, target_size=256, mask_rubric=True))
        e_m3.append(make_ink_only_crop(large_bgr, scale_factor=sf, target_size=256, mask_rubric=True))

    device = get_device()
    model, transform = load_dinov2(device)

    def _agg_folio(vecs: np.ndarray, meta_list: list[dict], key_field: str) -> tuple[np.ndarray, list[dict]]:
        by_k: dict[str, list[np.ndarray]] = {}
        first_m: dict[str, dict] = {}
        for v, m in zip(vecs, meta_list):
            k = m[key_field]
            by_k.setdefault(k, []).append(v)
            first_m[k] = m
        out_v, out_m = [], []
        for k in sorted(by_k.keys()):
            mat = np.vstack(by_k[k])
            mv = mat.mean(axis=0)
            mv /= max(np.linalg.norm(mv), 1e-8)
            out_v.append(mv)
            out_m.append(first_m[k])
        return np.vstack(out_v), out_m

    results_modes = {}
    cal_rows: list[dict] = []
    roc_curves = {}
    mode_specs = [
        ("mode1_rgb", "Mode 1: Raw RGB", h_m1, e_m1),
        ("mode2_norm_gray", "Mode 2: Rubric-Masked Norm Gray", h_m2, e_m2),
        ("mode3_scale_matched_gray", "Mode 3: Scale-Matched Norm Gray", h_m2, e_m3),
    ]

    h_emb_cache = {}
    for mkey, mtitle, h_imgs, e_imgs in mode_specs:
        # Mode 2 and Mode 3 share the exact same Herman rubric-masked normalized grayscale crops!
        if mkey == "mode3_scale_matched_gray" and "mode2_norm_gray" in h_emb_cache:
            h_femb, h_fmeta = h_emb_cache["mode2_norm_gray"]
        else:
            h_cemb = embed_rgb_arrays(h_imgs, model, transform, device, batch_size=32, desc=f"Herman {mkey}")
            h_femb, h_fmeta = _agg_folio(h_cemb, h_meta_kept, "canvas_id")
            h_emb_cache[mkey] = (h_femb, h_fmeta)

        e_cemb = embed_rgb_arrays(e_imgs, model, transform, device, batch_size=32, desc=f"Ext {mkey}")
        e_femb, e_fmeta = _agg_folio(e_cemb, ext_crops_meta, "page_key")

        h_dist, e_dist = cross_validated_centroid_distances(h_femb, e_femb, n_splits=5)
        y_true = np.concatenate([np.zeros(len(h_dist)), np.ones(len(e_dist))])
        y_score = np.concatenate([h_dist, e_dist])
        overall_auc = float(roc_auc_score(y_true, y_score))
        fpr, tpr, thr = roc_curve(y_true, y_score)
        roc_curves[mkey] = (fpr, tpr, overall_auc, mtitle)

        # Threshold achieving >=95% sensitivity on external 12th/13th-century scribes
        idx_95 = int(np.searchsorted(tpr, 0.95, side="left"))
        idx_95 = min(idx_95, len(thr) - 1)
        thr_95 = float(thr[idx_95])
        h_flagged = [
            {"label": hm["label"], "section": hm["section"], "dist": round(float(d), 4)}
            for hm, d in sorted(zip(h_fmeta, h_dist), key=lambda x: -x[1])
            if d >= thr_95
        ]

        # Per-manuscript AUC
        per_ms = {}
        for ms_id in CONTROL_MANIFESTS:
            mask = np.array([em["ms_id"] == ms_id for em in e_fmeta])
            if mask.sum() >= 2:
                ym = np.concatenate([np.zeros(len(h_dist)), np.ones(int(mask.sum()))])
                sm = np.concatenate([h_dist, e_dist[mask]])
                per_ms[ms_id] = round(float(roc_auc_score(ym, sm)), 4)

        results_modes[mkey] = {
            "n_herman_folios": int(len(h_fmeta)),
            "n_external_folios": int(len(e_fmeta)),
            "overall_roc_auc": round(overall_auc, 4),
            "per_manuscript_roc_auc": per_ms,
            "herman_dist_median": round(float(np.median(h_dist)), 4),
            "herman_dist_p95": round(float(np.percentile(h_dist, 95)), 4),
            "ext_dist_median": round(float(np.median(e_dist)), 4),
            "threshold_95pct_sensitivity": round(thr_95, 4),
            "n_herman_flagged_at_95sens": len(h_flagged),
            "pct_herman_flagged_at_95sens": round(100.0 * len(h_flagged) / max(len(h_fmeta), 1), 2),
            "top10_herman_mode_outliers": [
                {"label": hm["label"], "canvas_id": hm["canvas_id"], "section": hm["section"], "dist": round(float(d), 4)}
                for hm, d in sorted(zip(h_fmeta, h_dist), key=lambda x: -x[1])[:10]
            ],
        }

        if mkey == "mode3_scale_matched_gray":
            for hm, d in zip(h_fmeta, h_dist):
                cal_rows.append({"group": "codex_gigas", "ms_id": "codex_gigas", "label": hm["label"], "section": hm["section"], "canvas_id": hm["canvas_id"], "mode3_dist": float(d)})
            for em, d in zip(e_fmeta, e_dist):
                cal_rows.append({"group": "external_control", "ms_id": em["ms_id"], "label": em["label"], "section": em["ms_short"], "canvas_id": em["page_key"], "mode3_dist": float(d)})

    pl.DataFrame(cal_rows).write_parquet(RESULTS_DIR / "hardening_calibration.parquet")

    # Figure 08: Second-scribe calibration benchmark
    apply_matplotlib_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.12, wspace=0.24)

    mode_colors = {
        "mode1_rgb": PALETTE["umber"],
        "mode2_norm_gray": PALETTE["ultramarine"],
        "mode3_scale_matched_gray": PALETTE["vermilion"],
    }
    for mkey in ("mode1_rgb", "mode2_norm_gray", "mode3_scale_matched_gray"):
        fpr, tpr, auc, mtitle = roc_curves[mkey]
        ax1.plot(fpr, tpr, lw=2.2, color=mode_colors[mkey], label=f"{mtitle} (AUC={auc:.3f})")
    ax1.plot([0, 1], [0, 1], ls=":", color=PALETTE["ink"], lw=1.0, alpha=0.5)
    ax1.set_title("A. 5-Fold CV ROC: Herman vs. 3 External Scribes", fontsize=11.5)
    ax1.set_xlabel("False Positive Rate (Codex Gigas Folios Flagged)")
    ax1.set_ylabel("True Positive Rate (External Scribes Caught)")
    ax1.legend(loc="lower right", fontsize=8.4)

    m3_df = pl.DataFrame(cal_rows)
    h_vals = m3_df.filter(pl.col("group") == "codex_gigas")["mode3_dist"].to_numpy()
    ax2.hist(h_vals, bins=36, density=True, color=PALETTE["ultramarine"], alpha=0.65, edgecolor=PALETTE["ink"], linewidth=0.3, label=f"Codex Gigas (n={len(h_vals)})")
    for ms_id, meta in CONTROL_MANIFESTS.items():
        ev = m3_df.filter(pl.col("ms_id") == ms_id)["mode3_dist"].to_numpy()
        if len(ev) > 0:
            ax2.scatter(ev, np.full_like(ev, 0.45 + 0.35 * list(CONTROL_MANIFESTS.keys()).index(ms_id)), color=meta["color"], s=45, zorder=5, edgecolors=PALETTE["ink"], linewidths=0.4, label=f"{meta['short']} (n={len(ev)})")
    thr95 = results_modes["mode3_scale_matched_gray"]["threshold_95pct_sensitivity"]
    nf = results_modes["mode3_scale_matched_gray"]["n_herman_flagged_at_95sens"]
    pf = results_modes["mode3_scale_matched_gray"]["pct_herman_flagged_at_95sens"]
    ax2.axvline(thr95, color=PALETTE["vermilion"], ls="--", lw=1.8, label=f"95% sens. threshold ({thr95:.3f})")
    ax2.set_title(f"B. Mode 3 Scale-Matched Norm Gray ({nf}/{len(h_vals)} = {pf:.1f}% CG flagged)", fontsize=11.0)
    ax2.set_xlabel("Cosine Distance to Cross-Validated Herman Centroid")
    ax2.set_ylabel("Density")
    ax2.legend(loc="upper right", fontsize=7.6)

    fig.suptitle("Second-Scribe Calibration Benchmark - Testing DINOv2 Against 3 Contemporaneous Latin Bibles", fontsize=13.2, fontweight="bold", y=0.955)
    add_editorial_footer(fig, note="Controls: Engelberg Cod. 3 (Richene), St. Gallen Cod. Sang. 76, Cod. Bodmer 28 (e-codices IIIF). Full-bleed normalized grayscale.")
    save_figure(fig, FIGURES_DIR, "08_second_scribe_calibration_benchmark")

    # Contact sheet: Raw RGB + Mode-3 Scale-Matched Norm Gray for Herman + 3 external scribes + Top-3 flagged CG folios
    _render_control_contact_sheet(h_meta_kept, h_m1, h_m2, ext_crops_meta, e_m1, e_m3, results_modes["mode3_scale_matched_gray"]["top10_herman_mode_outliers"][:3])

    return {
        "herman_median_pitch_px": round(herman_med_pitch, 2),
        "external_scale_factors": ms_scale_factors,
        "modes": results_modes,
    }


def _render_control_contact_sheet(
    h_meta: list[dict],
    h_rgb: list[np.ndarray],
    h_bin: list[np.ndarray],
    e_meta: list[dict],
    e_rgb: list[np.ndarray],
    e_bin: list[np.ndarray],
    top_cg: list[dict],
) -> None:
    f_title = _load_font(17)
    f_label = _load_font(13)
    f_small = _load_font(11)

    rows_to_draw: list[tuple[str, str, list[np.ndarray], list[np.ndarray], str]] = []

    # 1. Prototypical Herman (first cleanly matching f. 145r or middle)
    def _pick_h(target_label: str | None = None, cid: str | None = None):
        idxs = [i for i, m in enumerate(h_meta) if (cid and m["canvas_id"] == cid) or (target_label and m["label"] == target_label)]
        if not idxs:
            idxs = [len(h_meta) // 2]
        return [h_rgb[i] for i in idxs[:2]], [h_bin[i] for i in idxs[:2]]

    hr, hb = _pick_h(target_label="f. 145r")
    rows_to_draw.append(("Codex Gigas - Typical Herman (f. 145r)", "Reference body hand", hr, hb, PALETTE["verdigris"]))

    for tc in top_cg:
        tr, tb = _pick_h(cid=tc["canvas_id"])
        rows_to_draw.append((f"CG Top Mode-3 Outlier: {tc['label']}", f"{tc['section']} | dist={tc['dist']:.3f}", tr, tb, PALETTE["ochre"]))

    for ms_id, meta in CONTROL_MANIFESTS.items():
        idxs = [i for i, m in enumerate(e_meta) if m["ms_id"] == ms_id][:2]
        if idxs:
            rows_to_draw.append((meta["label"], "External 12th/13th-c. scribe", [e_rgb[i] for i in idxs], [e_bin[i] for i in idxs], meta["color"]))

    cell = 156
    pad = 12
    sheet_w = 320 + 4 * (cell + 8) + 30
    sheet_h = 84 + len(rows_to_draw) * (cell + pad)
    sheet = Image.new("RGB", (sheet_w, sheet_h), PALETTE["parchment"])
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 18), "SECOND-SCRIBE BENCHMARK - RAW RGB (LEFT 2) VS. FULL-BLEED NORMALIZED GRAYSCALE (RIGHT 2)", fill=PALETTE["ink"], font=f_title)
    draw.text((20, 44), "Parchment color, lighting, red rubrics, contrast, and pixel font scale are all neutralized in the right two columns.", fill=PALETTE["umber"], font=f_small)

    for i, (title, sub, rgbs, bins, accent) in enumerate(rows_to_draw):
        y = 74 + i * (cell + pad)
        draw.text((20, y + 48), title, fill=accent, font=f_label)
        draw.text((20, y + 72), sub, fill=PALETTE["umber"], font=f_small)
        imgs = (rgbs + bins)[:4]
        for j, arr in enumerate(imgs):
            cx = 320 + j * (cell + 8)
            im = Image.fromarray(arr).resize((cell, cell), Image.Resampling.LANCZOS)
            sheet.paste(im, (cx, y))
            draw.rectangle([cx, y, cx + cell, y + cell], outline=accent, width=2)

    out_path = CONTACT_SHEETS_DIR / "control_manuscripts_vs_herman_qa.png"
    sheet.save(out_path, quality=92)
    print(f"Saved control QA contact sheet: {out_path}")


def main() -> None:
    configure_model_caches()
    ensure_data_dirs()

    test_a = run_test_a_binding_curvature()
    control_records = asyncio.run(fetch_control_manuscripts(n_per_ms=10))
    test_bc = run_test_bc_calibration(control_records)

    summary = {"test_a_binding_curvature": test_a, "test_bc_second_scribe_calibration": test_bc}
    out_json = RESULTS_DIR / "hardening_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}")
    print("\n=== TEST B/C: 3-MODE SECOND-SCRIBE CALIBRATION ===")
    for mk, mv in test_bc["modes"].items():
        print(f"  {mk:28s}: AUC={mv['overall_roc_auc']:.4f} | per_ms={mv['per_manuscript_roc_auc']} | CG flagged @95%sens={mv['n_herman_flagged_at_95sens']}/{mv['n_herman_folios']} ({mv['pct_herman_flagged_at_95sens']:.1f}%)")


if __name__ == "__main__":
    main()
