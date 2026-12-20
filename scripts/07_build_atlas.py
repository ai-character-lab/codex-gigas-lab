"""Stage 7: Build editorial-ready SVG/PNG figures, visual contact sheets, JSON export, and interactive HTML Atlas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import polars as pl
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_curve

from codex_lab.config import (
    CONTACT_SHEETS_DIR,
    CROPS_DIR,
    FEATURES_DIR,
    FIGURES_DIR,
    IIIF_SOURCES,
    OUTPUTS_DIR,
    RESULTS_DIR,
    ensure_data_dirs,
)
from codex_lab.sections import LANDMARKS
from codex_lab.theme import (
    PALETTE,
    SECTION_COLORS,
    SECTION_LABELS,
    add_editorial_footer,
    apply_matplotlib_theme,
    save_figure,
)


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


def _rolling_median(y: np.ndarray, win: int = 9) -> np.ndarray:
    if len(y) < win:
        return y
    out = np.full_like(y, np.nan, dtype=np.float64)
    half = win // 2
    for i in range(len(y)):
        sl = y[max(0, i - half) : min(len(y), i + half + 1)]
        valid = sl[np.isfinite(sl)]
        if len(valid) > 0:
            out[i] = float(np.median(valid))
    return out


def plot_timeline(df: pl.DataFrame, summary: dict, out_dir: Path, suf: str) -> None:
    apply_matplotlib_theme()
    tracks = [
        ("darkening_z", "Parchment\nDarkening (z)", PALETTE["vermilion"], False),
        ("corner_grime_dL", "Thumb-Corner\nGrime (ΔL*)", PALETTE["ochre"], False),
        ("stroke_width_med_px", "Nib Stroke\nWidth (px)", PALETTE["ultramarine"], True),
        ("nib_slant_deg", "Pen Slant\nAngle (°)", PALETTE["verdigris"], True),
        ("micro_tremor_index", "Contour\nMicro-Tremor", "#6E4A5A", True),
        ("anomaly_score", "Scribe Style\nAnomaly (z)", PALETTE["highlight"], True),
    ]
    fig, axes = plt.subplots(len(tracks), 1, figsize=(15, 13.5), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.91, bottom=0.06, hspace=0.22)

    xs = df["folio_sort"].to_numpy()
    cps = [c["folio_sort"] for c in summary.get("changepoints", [])]

    for ax, (col, label, color, text_only) in zip(axes, tracks):
        sub = df.filter(~pl.col("is_illustration")) if text_only else df
        tx = sub["folio_sort"].to_numpy()
        ty = sub[col].to_numpy().astype(np.float64)
        mask = np.isfinite(ty)
        ax.scatter(tx[mask], ty[mask], s=11, alpha=0.35, color=color, edgecolors="none")
        win = 3 if suf else 11
        ax.plot(tx[mask], _rolling_median(ty[mask], win=win), color=color, lw=2.0, label=f"{win}-folio median")
        ax.set_ylabel(label, fontsize=9, fontweight="bold")
        for cp_x in cps:
            ax.axvline(cp_x, color=PALETTE["ink"], ls=":", lw=1.0, alpha=0.55)
        for lm_x, lm_name, lm_sec in LANDMARKS:
            if lm_x in (289.5, 290.0):
                ax.axvline(lm_x, color=PALETTE["vermilion"], ls="--", lw=1.1, alpha=0.55)
            else:
                ax.axvline(lm_x, color=PALETTE["umber"], ls="-", lw=0.5, alpha=0.25)

    # Staggered top landmark labels on first panel (prevents bunching around f. 289v-294r)
    ax0 = axes[0]
    y_lo, y_hi = ax0.get_ylim()
    span = max(y_hi - y_lo, 1.0)
    stagger = [
        (2.0, "Genesis", 0, 0.08),
        (118.5, "Josephus", 0, 0.08),
        (201.0, "Isidore", 0, 0.08),
        (240.0, "Medical", -2, 0.08),
        (253.0, "Gospels", 1, 0.22),
        (269.5, "Acts (VL)", -3, 0.08),
        (276.0, "Rev (VL)", -2, 0.24),
        (289.5, "H.City/Devil (289v-290r)", -6, 0.36),
        (294.0, "Cosmas", 2, 0.08),
        (305.0, "Calendar", 4, 0.22),
    ]
    for lm_x, lm_name, dx, dy_frac in stagger:
        if xs.min() <= lm_x <= xs.max():
            ax0.annotate(
                lm_name,
                xy=(lm_x, y_hi),
                xytext=(lm_x + dx, y_hi + span * dy_frac),
                fontsize=7.3,
                ha="center",
                va="bottom",
                color=PALETTE["vermilion"] if "Devil" in lm_name else PALETTE["ink"],
                fontweight="bold" if "Devil" in lm_name else "normal",
                arrowprops={"arrowstyle": "-", "color": PALETTE["umber"], "lw": 0.55, "alpha": 0.65},
                annotation_clip=False,
            )

    axes[-1].set_xlabel("Codex Gigas Folio Position (f. 1r - f. 312v)", fontsize=10, fontweight="bold")
    n_lbl = f"{len(df)} Folios" if not suf else f"{len(df)} Pilot Folios"
    fig.suptitle(
        f"Codex Gigas Forensic Timeline - {n_lbl} Across Parchment Staining, Calligraphic Drift & Style Anomaly",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.06, hspace=0.22)
    add_editorial_footer(fig, note="Track 3 quantized at pct:50. Dashed red lines mark f. 289v-290r (Heavenly City / Devil).")
    save_figure(fig, out_dir, f"01_codex_timeline_multitrack{suf}")


def plot_umap_scribe_space(df: pl.DataFrame, summary: dict, out_dir: Path, suf: str) -> None:
    apply_matplotlib_theme()
    sub = df.filter(pl.col("umap_x").is_not_null())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.8))
    fig.subplots_adjust(left=0.06, right=0.96, top=0.86, bottom=0.11, wspace=0.20)

    ux = sub["umap_x"].to_numpy()
    uy = sub["umap_y"].to_numpy()
    fo = sub["folio_sort"].to_numpy()

    sc = ax1.scatter(ux, uy, c=fo, cmap="viridis", s=34, alpha=0.85, edgecolors=PALETTE["ink"], linewidths=0.25)
    cb = fig.colorbar(sc, ax=ax1, pad=0.02)
    cb.set_label("Folio Number (1 - 312)", fontsize=9)
    ax1.set_title("A. Colored by Folio Order (Chronological Drift)", fontsize=11.5)
    ax1.set_xlabel("UMAP 1 (Confounder-Adjusted DINOv2)")
    ax1.set_ylabel("UMAP 2")

    # Annotate top 8 outliers
    top_ids = {o["canvas_id"] for o in summary.get("top_outliers", [])[:8]}
    for r in sub.to_dicts():
        if r["canvas_id"] in top_ids:
            ax1.annotate(
                r["label"],
                (r["umap_x"], r["umap_y"]),
                fontsize=7.2,
                xytext=(4, 4),
                textcoords="offset points",
                color=PALETTE["vermilion"],
                fontweight="bold",
            )

    # Panel B: Colored by section
    present_secs = sorted(set(sub["section"].to_list()))
    for sec in present_secs:
        sdf = sub.filter(pl.col("section") == sec)
        ax2.scatter(
            sdf["umap_x"].to_numpy(),
            sdf["umap_y"].to_numpy(),
            color=SECTION_COLORS.get(sec, PALETTE["umber"]),
            label=SECTION_LABELS.get(sec, sec),
            s=36,
            alpha=0.88,
            edgecolors=PALETTE["ink"],
            linewidths=0.25,
        )
    ax2.set_title("B. Colored by Manuscript Section", fontsize=11.5)
    ax2.set_xlabel("UMAP 1 (Confounder-Adjusted DINOv2)")
    ax2.set_ylabel("UMAP 2")
    ax2.legend(loc="best", fontsize=7.2, ncol=1)

    rv = summary.get("confounder_check", {})
    fig.suptitle(
        f"Scribe-Space Geometry (Confounder-Adjusted: recto/verso |r| {rv.get('recto_verso_abs_corr_pc1_raw', 0):.2f} to {rv.get('recto_verso_abs_corr_pc1_adj', 0):.2f})",
        fontsize=13.5,
        fontweight="bold",
        y=0.955,
    )
    add_editorial_footer(fig, note="Red labels mark top 8 multivariate style outliers.")
    save_figure(fig, out_dir, f"02_scribe_space_umap{suf}")


def plot_darkening_hotspots(df: pl.DataFrame, out_dir: Path, suf: str) -> None:
    apply_matplotlib_theme()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.5, 8.2), sharex=False)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.89, bottom=0.09, hspace=0.35)

    xs = df["folio_sort"].to_numpy()
    dz = df["darkening_z"].to_numpy()
    colors = [
        PALETTE["vermilion"] if lbl in ("f. 289v", "f. 290r") else PALETTE["ultramarine"]
        for lbl in df["label"].to_list()
    ]
    ax1.bar(xs, dz, width=0.6 if not suf else 4.0, color=colors, alpha=0.85)
    ax1.axhline(2.0, color=PALETTE["vermilion"], ls="--", lw=1.0, alpha=0.7, label="z = +2.0 outlier threshold")
    ax1.axhline(0.0, color=PALETTE["umber"], lw=0.7)
    for target in ("f. 289v", "f. 290r"):
        hit = df.filter(pl.col("label") == target)
        if len(hit) > 0:
            hx = float(hit["folio_sort"][0])
            hy = float(hit["darkening_z"][0])
            ax1.annotate(
                f"{target} ({hy:+.1f}σ)",
                (hx, hy),
                xytext=(hx - 28 if target == "f. 289v" else hx - 6, hy + 0.45),
                fontsize=8.2,
                fontweight="bold",
                color=PALETTE["vermilion"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 0.9},
            )
    ax1.set_title("A. Full-Page Parchment Darkening Across the Codex (CIELAB L* Robust Z-Score)", fontsize=11.5)
    ax1.set_ylabel("Darkening z-score\n(Higher = Darker)")
    ax1.legend(loc="upper left")

    top_dark = df.sort("darkening_z", descending=True).head(15)
    labels = top_dark["label"].to_list()[::-1]
    vals = top_dark["darkening_z"].to_numpy()[::-1]
    bcols = [PALETTE["vermilion"] if l in ("f. 289v", "f. 290r") else PALETTE["ochre"] for l in labels]
    ax2.barh(labels, vals, color=bcols, alpha=0.9)
    ax2.set_title("B. Top 15 Darkest / Most Light-Exposed Folios in the Entire Manuscript", fontsize=11.5)
    ax2.set_xlabel("Darkening Robust Z-Score (Relative to Codex Median)")

    fig.suptitle("Codex Gigas Handling & Exposure Forensics — Is the Devil Spread Uniquely Darkened?", fontsize=13.5, fontweight="bold", y=0.96)
    add_editorial_footer(fig, note="Un-inked parchment pixels only (ink & saturated pigments masked out).")
    save_figure(fig, out_dir, f"03_darkening_and_handling_hotspots{suf}")


def plot_parchment_stock(df: pl.DataFrame, summary: dict, out_dir: Path, suf: str) -> None:
    apply_matplotlib_theme()
    sub = df.filter(pl.col("skin_cluster").is_not_null())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.12, wspace=0.22)

    clusters = sorted(set(sub["skin_cluster"].to_list()))
    cmap = plt.get_cmap("tab10")
    for i, cid in enumerate(clusters):
        cdf = sub.filter(pl.col("skin_cluster") == cid)
        lbl = "Unclustered / Outliers" if cid == -1 else f"Skin Batch {cid}"
        col = "#9A9086" if cid == -1 else cmap(i % 10)
        ax1.scatter(cdf["folio_sort"].to_numpy(), cdf["glcm_contrast"].to_numpy(), s=22, color=col, alpha=0.82, label=lbl)
    ax1.set_title("A. Blank-Margin Texture Contrast Along Folio Order", fontsize=11.5)
    ax1.set_xlabel("Folio Position (1r - 312v)")
    ax1.set_ylabel("GLCM Surface Contrast (Rougher = Higher)")
    ax1.legend(loc="best", fontsize=7.5)

    for i, cid in enumerate(clusters):
        cdf = sub.filter(pl.col("skin_cluster") == cid)
        lbl = "Unclustered" if cid == -1 else f"Batch {cid}"
        col = "#9A9086" if cid == -1 else cmap(i % 10)
        ax2.scatter(cdf["skin_umap_x"].to_numpy(), cdf["skin_umap_y"].to_numpy(), s=28, color=col, alpha=0.85, label=lbl)
    ax2.set_title("B. Margin Skin-Texture UMAP (DINOv2 Blank Margins)", fontsize=11.5)
    ax2.set_xlabel("Skin UMAP 1")
    ax2.set_ylabel("Skin UMAP 2")

    ari = summary.get("skin_cluster_section_ari", 0.0)
    fig.suptitle(
        f"Parchment Stock Forensics — Calfskin Batch Clustering (Cluster-vs-Section ARI = {ari:.3f})",
        fontsize=13.5,
        fontweight="bold",
        y=0.955,
    )
    add_editorial_footer(fig, note="Low ARI suggests continuous/interleaved supply; high ARI indicates distinct batch transitions.")
    save_figure(fig, out_dir, f"04_parchment_stock_clusters{suf}")


def plot_phase2_dna(dna_df: pl.DataFrame, dna_sum: dict, out_dir: Path, suf: str) -> None:
    if len(dna_df) == 0:
        return
    apply_matplotlib_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.85, bottom=0.12, wspace=0.24)

    bib = dna_df.filter(pl.col("bible_tradition").is_in(["vulgate", "vetus_latina"]) & pl.col("vulgate_divergence").is_not_null())
    if len(bib) > 0:
        for trad, color, label in [
            ("vulgate", PALETTE["ultramarine"], "Vulgate Books"),
            ("vetus_latina", PALETTE["vermilion"], "Vetus Latina (Acts / Rev)"),
        ]:
            tdf = bib.filter(pl.col("bible_tradition") == trad)
            if len(tdf) > 0:
                ax1.scatter(tdf["folio_sort"].to_numpy(), tdf["vulgate_divergence"].to_numpy(), s=48, color=color, alpha=0.88, label=label, edgecolors=PALETTE["ink"], linewidths=0.35)
    vl = dna_sum.get("vetus_latina_vs_vulgate", {})
    sub_txt = f"Δ = {vl.get('delta_points', 0):+.1f} pts (p={vl.get('p_value_one_sided', 1):.3f})" if vl else "Insufficient paired points"
    ax1.set_title(f"A. Vulgate Alignment Divergence ({sub_txt})", fontsize=11.0)
    ax1.set_xlabel("Folio Position")
    ax1.set_ylabel("Divergence from Clementine Vulgate (100 - similarity)")
    ax1.legend(loc="best")

    ab = dna_df.filter(pl.col("abbrev_density_per_100").is_not_null())
    secs = sorted(set(ab["section"].to_list()))
    for sec in secs:
        sdf = ab.filter(pl.col("section") == sec)
        ax2.scatter(
            sdf["folio_sort"].to_numpy(),
            sdf["abbrev_density_per_100"].to_numpy(),
            s=42,
            color=SECTION_COLORS.get(sec, PALETTE["umber"]),
            label=SECTION_LABELS.get(sec, sec),
            alpha=0.88,
            edgecolors=PALETTE["ink"],
            linewidths=0.3,
        )
    ax2.set_title("B. Medieval Abbreviation-Mark Density (HTR)", fontsize=11.0)
    ax2.set_xlabel("Folio Position")
    ax2.set_ylabel("Abbreviation / Combining Marks per 100 Chars")
    ax2.legend(loc="best", fontsize=7.0)

    fig.suptitle("Phase 2: Local Medieval Latin HTR & Textual 'Error DNA' Alignment", fontsize=13.5, fontweight="bold", y=0.955)
    add_editorial_footer(fig, note="Transcribed locally on Apple M4 MPS via TrOCR medieval Latin; aligned against Clementine Vulgate.")
    save_figure(fig, out_dir, f"05_phase2_vulgate_divergence_and_abbreviations{suf}")


def plot_positive_controls(df: pl.DataFrame, summary: dict, out_dir: Path, suf: str) -> None:
    apply_matplotlib_theme()
    pc = summary.get("positive_control", {})
    rv = summary.get("confounder_check", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.84, bottom=0.14, wspace=0.25)

    # Bar summary of key methodological gates
    metrics = ["Positive Control\nROC-AUC", "Recto/Verso |r|\n(Raw PC1)", "Recto/Verso |r|\n(Adjusted PC1)"]
    vals = [
        float(pc.get("roc_auc", 0.0) or 0.0),
        float(rv.get("recto_verso_abs_corr_pc1_raw", 0.0) or 0.0),
        float(rv.get("recto_verso_abs_corr_pc1_adj", 0.0) or 0.0),
    ]
    bcols = [PALETTE["verdigris"], PALETTE["vermilion"], PALETTE["ultramarine"]]
    bars = ax1.bar(metrics, vals, color=bcols, alpha=0.88, width=0.55)
    ax1.set_ylim(0, 1.12)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", fontweight="bold", fontsize=10)
    ax1.set_title("A. Control Separation & Confounder Removal", fontsize=11.5)
    ax1.set_ylabel("Score / Correlation Magnitude")

    # Distribution of cosine anomaly & within-folio consistency
    sub = df.filter(pl.col("anomaly_score").is_not_null())
    ax2.hist(sub["within_folio_cos_dist_mean"].to_numpy(), bins=min(24, max(6, len(sub) // 2)), color=PALETTE["ochre"], edgecolor=PALETTE["ink"], alpha=0.85)
    ax2.set_title("B. Within-Folio Quadrant Consistency Distribution", fontsize=11.5)
    ax2.set_xlabel("Mean Cosine Distance Between 4 Quadrants of Same Page")
    ax2.set_ylabel("Folio Count")

    fig.suptitle(
        f"Methodological Rigor Check — Positive Controls Separated at AUC = {pc.get('roc_auc', 0):.3f} (n_body={pc.get('n_body', 0)}, n_ctrl={pc.get('n_ctrl', 0)})",
        fontsize=13.0,
        fontweight="bold",
        y=0.955,
    )
    add_editorial_footer(fig, note="Controls include covers, spine, Devil/Heavenly City full-page illustrations, f. 1r alphabets & blank margins.")
    save_figure(fig, out_dir, f"06_positive_control_validation{suf}")


def render_outlier_contact_sheet(
    df: pl.DataFrame,
    out_path: Path,
    title: str = "CODEX GIGAS - TOP 10 MULTIVARIATE OUTLIERS (LEFT)  VS.  MOST TYPICAL HERMAN FOLIOS (RIGHT)",
    pure_body_only: bool = False,
) -> None:
    base = df.filter(pl.col("anomaly_score").is_not_null())
    if pure_body_only:
        base = base.filter(
            (pl.col("ink_area_ratio") > 0.14)
            & (pl.col("red_rubric_ratio") < 0.025)
            & (pl.col("blue_green_ratio") < 0.01)
            & (pl.col("parch_L_median") > 55.0)
            & (pl.col("within_folio_cos_dist_mean") < 0.35)
        )
    sub = base.sort("anomaly_score", descending=True)
    if len(sub) < 4:
        return
    k = min(10, len(sub) // 2)
    outliers = sub.head(k).to_dicts()
    typical = sub.tail(k).reverse().to_dicts()

    f_title = _load_font(18)
    f_sub = _load_font(12)
    f_label = _load_font(14)
    f_small = _load_font(12)

    cell = 180
    pad = 12
    cols = 2
    sheet_w = 2 * (cols * (cell + 6) + 215) + 60
    sheet_h = 90 + k * (cell + pad)
    sheet = Image.new("RGB", (sheet_w, sheet_h), PALETTE["parchment"])
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 18), title, fill=PALETTE["ink"], font=f_title)
    draw.text((20, 44), "Each row displays 2 uniform crops (upper-left & lower-right columns). Compare letterforms, slant, and spacing.", fill=PALETTE["umber"], font=f_sub)

    def _draw_side(rows: list[dict], x_offset: int, accent: str) -> None:
        for i, r in enumerate(rows):
            y = 78 + i * (cell + pad)
            cid = r["canvas_id"]
            draw.text((x_offset, y + 18), f"#{i+1} {r['label']}", fill=accent, font=f_label)
            draw.text((x_offset, y + 40), f"{r['section']}", fill=PALETTE["ink"], font=f_small)
            draw.text((x_offset, y + 60), f"anom: {r['anomaly_score']:+.2f} sd", fill=PALETTE["ink"], font=f_small)
            sw = r.get("stroke_width_med_px")
            tr = r.get("micro_tremor_index")
            if sw is not None and np.isfinite(sw):
                draw.text((x_offset, y + 80), f"stroke: {sw:.2f} px", fill=PALETTE["umber"], font=f_small)
            if tr is not None and np.isfinite(tr):
                draw.text((x_offset, y + 100), f"tremor: {tr:.2f}", fill=PALETTE["umber"], font=f_small)

            for j, slot in enumerate(("text_ul", "text_lr")):
                cp = CROPS_DIR / f"{cid}_{slot}.jpg"
                cx = x_offset + 200 + j * (cell + 6)
                if cp.exists():
                    cim = Image.open(cp).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
                    sheet.paste(cim, (cx, y))
                    draw.rectangle([cx, y, cx + cell, y + cell], outline=accent, width=2)

    _draw_side(outliers, 20, PALETTE["vermilion"])
    _draw_side(typical, 20 + (cols * (cell + 6) + 215) + 24, PALETTE["verdigris"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)
    print(f"Saved contact sheet: {out_path}")


def render_darkest_contact_sheet(df: pl.DataFrame, raw_dir: Path, out_path: Path) -> None:
    top = df.sort("darkening_z", descending=True).head(10).to_dicts()
    if not top:
        return
    f_title = _load_font(18)
    f_label = _load_font(13)
    f_small = _load_font(11)
    tw, th = 220, 344
    cols = 5
    rows_n = int(np.ceil(len(top) / cols))
    sheet_w = 30 + cols * (tw + 14)
    sheet_h = 84 + rows_n * (th + 50)
    sheet = Image.new("RGB", (sheet_w, sheet_h), PALETTE["parchment"])
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 20), "CODEX GIGAS - TOP 10 DARKEST FOLIOS (CIELAB L* PARCHMENT RANKING)", fill=PALETTE["ink"], font=f_title)

    for idx, r in enumerate(top):
        rr, cc = divmod(idx, cols)
        x = 20 + cc * (tw + 14)
        y = 66 + rr * (th + 50)
        fp = raw_dir / f"{r['canvas_id']}.jpg"
        if fp.exists():
            im = Image.open(fp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y))
            accent = PALETTE["vermilion"] if r["label"] in ("f. 289v", "f. 290r") else PALETTE["ink"]
            draw.rectangle([x, y, x + tw, y + th], outline=accent, width=3 if accent == PALETTE["vermilion"] else 1)
        draw.text((x, y + th + 4), f"#{idx+1} {r['label']}  ({r['darkening_z']:+.2f} sd)", fill=PALETTE["ink"], font=f_label)
        draw.text((x, y + th + 22), f"{r['section']} | L*={r['parch_L_median']:.1f}", fill=PALETTE["umber"], font=f_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)
    print(f"Saved contact sheet: {out_path}")


def build_interactive_atlas(
    df: pl.DataFrame,
    dna_df: pl.DataFrame,
    summary: dict,
    dna_sum: dict,
    out_html: Path,
) -> None:
    """Build self-contained archival HTML Forensic Atlas using Plotly."""
    fig = make_subplots(
        rows=3,
        cols=2,
        specs=[[{"colspan": 2}, None], [{}, {}], [{"colspan": 2}, None]],
        subplot_titles=(
            "Parchment Darkening & Light Exposure (f. 1r → f. 312v)",
            "Scribe-Space UMAP (Confounder-Adjusted DINOv2)",
            "Calligraphic Stroke Width vs. Micro-Tremor",
            "Scribe Style Anomaly Score Across the Entire Manuscript",
        ),
        vertical_spacing=0.11,
        horizontal_spacing=0.08,
    )

    hover_full = [
        f"<b>{r['label']}</b><br>Section: {SECTION_LABELS.get(r['section'], r['section'])}"
        f"<br>Darkening: {r['darkening_z']:+.2f}σ | L*: {r['parch_L_median']:.1f}"
        f"<br>Corner grime ΔL*: {r['corner_grime_dL']:.2f}"
        if r.get("corner_grime_dL") is not None else f"<b>{r['label']}</b>"
        for r in df.to_dicts()
    ]
    dcols = [PALETTE["vermilion"] if l in ("f. 289v", "f. 290r") else PALETTE["ultramarine"] for l in df["label"].to_list()]
    fig.add_trace(
        go.Bar(x=df["folio_sort"].to_list(), y=df["darkening_z"].to_list(), marker_color=dcols, text=hover_full, hoverinfo="text", name="Darkening z"),
        row=1, col=1,
    )

    sub = df.filter(pl.col("umap_x").is_not_null())
    hover_text = [
        f"<b>{r['label']}</b><br>Section: {SECTION_LABELS.get(r['section'], r['section'])}"
        f"<br>Anomaly: {r['anomaly_score']:+.2f}σ | Mahalanobis: {r['mahalanobis_dist']:.2f}"
        f"<br>Stroke width: {r['stroke_width_med_px']:.2f}px | Tremor: {r['micro_tremor_index']:.2f}"
        f"<br><a href='{r['loc_viewer_url']}'>Open in LoC Viewer</a>"
        for r in sub.to_dicts()
    ]
    fig.add_trace(
        go.Scatter(
            x=sub["umap_x"].to_list(),
            y=sub["umap_y"].to_list(),
            mode="markers",
            marker={
                "size": 7,
                "color": sub["folio_sort"].to_list(),
                "colorscale": "Viridis",
                "showscale": False,
                "line": {"width": 0.4, "color": PALETTE["ink"]},
            },
            text=hover_text,
            hoverinfo="text",
            name="Scribe UMAP",
        ),
        row=2, col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=sub["stroke_width_med_px"].to_list(),
            y=sub["micro_tremor_index"].to_list(),
            mode="markers",
            marker={
                "size": 7,
                "color": [SECTION_COLORS.get(s, PALETTE["umber"]) for s in sub["section"].to_list()],
                "line": {"width": 0.35, "color": PALETTE["ink"]},
            },
            text=hover_text,
            hoverinfo="text",
            name="Stroke vs Tremor",
        ),
        row=2, col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=sub["folio_sort"].to_list(),
            y=sub["anomaly_score"].to_list(),
            mode="markers+lines",
            line={"color": PALETTE["umber"], "width": 0.8},
            marker={"size": 6, "color": [PALETTE["vermilion"] if a > 2.0 else PALETTE["verdigris"] for a in sub["anomaly_score"].to_list()]},
            text=hover_text,
            hoverinfo="text",
            name="Anomaly Score",
        ),
        row=3, col=1,
    )

    fig.update_layout(
        height=1150,
        template="plotly_white",
        paper_bgcolor=PALETTE["parchment"],
        plot_bgcolor="#FAF6ED",
        font={"family": "Georgia, Palatino, serif", "color": PALETTE["ink"]},
        showlegend=False,
        margin={"l": 60, "r": 40, "t": 70, "b": 50},
    )

    pc = summary.get("positive_control", {})
    vl = dna_sum.get("vetus_latina_vs_vulgate", {})
    cps = ", ".join(c["label"] for c in summary.get("changepoints", [])) or "None detected"
    top_o = summary.get("top_outliers", [])[:10]
    outlier_rows_html = "".join(
        f"<tr><td>{i+1}</td><td><b>{o['label']}</b></td><td>{SECTION_LABELS.get(o['section'], o['section'])}</td>"
        f"<td>{o['anomaly_score']:+.2f}σ</td><td>{o['mahalanobis_dist']:.2f}</td></tr>"
        for i, o in enumerate(top_o)
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Codex Gigas Forensic AI Atlas</title>
<style>
  body {{ background: {PALETTE['parchment']}; color: {PALETTE['ink']}; font-family: Georgia, 'Palatino Linotype', serif; margin: 0; padding: 28px 40px; }}
  header {{ border-bottom: 2px solid {PALETTE['vermilion']}; padding-bottom: 14px; margin-bottom: 22px; }}
  h1 {{ margin: 0 0 6px 0; font-size: 30px; letter-spacing: -0.3px; }}
  .sub {{ color: {PALETTE['umber']}; font-size: 14px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 14px; margin: 20px 0 26px 0; }}
  .card {{ background: #FAF6ED; border: 1px solid {PALETTE['grid']}; border-left: 4px solid {PALETTE['ultramarine']}; padding: 14px 16px; border-radius: 4px; }}
  .card.warn {{ border-left-color: {PALETTE['vermilion']}; }}
  .card .k {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; color: {PALETTE['umber']}; }}
  .card .v {{ font-size: 24px; font-weight: bold; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; background: #FAF6ED; font-size: 13px; }}
  th, td {{ border: 1px solid {PALETTE['grid']}; padding: 7px 10px; text-align: left; }}
  th {{ background: {PALETTE['parchment_dark']}; }}
  footer {{ margin-top: 28px; color: {PALETTE['umber']}; font-size: 12px; border-top: 1px solid {PALETTE['grid']}; padding-top: 10px; }}
</style>
</head>
<body>
<header>
  <h1>Codex Gigas — Forensic AI Atlas</h1>
  <div class="sub">Local-first computational paleography &amp; medieval Latin textual forensics · National Library of Sweden, MS A 148 · $0 API cost</div>
</header>
<section class="cards">
  <div class="card"><div class="k">Folios Analyzed</div><div class="v">{summary.get('n_total_folios', 0)}</div></div>
  <div class="card"><div class="k">Positive Control AUC</div><div class="v">{pc.get('roc_auc', 0):.3f}</div></div>
  <div class="card warn"><div class="k">PELT Change-Points</div><div class="v" style="font-size:16px">{cps}</div></div>
  <div class="card"><div class="k">Skin Batch ARI</div><div class="v">{summary.get('skin_cluster_section_ari', 0):.3f}</div></div>
  <div class="card"><div class="k">Phase 2 HTR Folios</div><div class="v">{dna_sum.get('n_transcribed', 0)}</div></div>
  <div class="card warn"><div class="k">VL vs Vulgate Δ</div><div class="v">{vl.get('delta_points', 'n/a')}</div></div>
</section>
{fig.to_html(full_html=False, include_plotlyjs='cdn')}
<h2>Top 10 Multivariate Biometric &amp; Style Outliers</h2>
<table>
  <thead><tr><th>#</th><th>Folio</th><th>Section</th><th>Anomaly Score</th><th>Mahalanobis</th></tr></thead>
  <tbody>{outlier_rows_html}</tbody>
</table>
<footer>Source: National Library of Sweden, MS A 148 (Codex Gigas) · Library of Congress / World Digital Library IIIF (CC BY 4.0)</footer>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")
    print(f"Saved interactive atlas: {out_html}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--source", choices=["loc", "kb"], default="loc")
    args = p.parse_args()

    ensure_data_dirs()
    suf = "_pilot" if args.pilot else ""
    profile = IIIF_SOURCES[args.source]

    df = pl.read_parquet(RESULTS_DIR / f"folio_scores{suf}.parquet")
    summary = json.loads((RESULTS_DIR / f"forensic_summary{suf}.json").read_text(encoding="utf-8"))

    dna_path = RESULTS_DIR / f"textual_dna{suf}.parquet"
    dna_sum_path = RESULTS_DIR / f"textual_summary{suf}.json"
    dna_df = pl.read_parquet(dna_path) if dna_path.exists() else pl.DataFrame()
    dna_sum = json.loads(dna_sum_path.read_text(encoding="utf-8")) if dna_sum_path.exists() else {}

    plot_timeline(df, summary, FIGURES_DIR, suf)
    plot_umap_scribe_space(df, summary, FIGURES_DIR, suf)
    plot_darkening_hotspots(df, FIGURES_DIR, suf)
    plot_parchment_stock(df, summary, FIGURES_DIR, suf)
    plot_phase2_dna(dna_df, dna_sum, FIGURES_DIR, suf)
    plot_positive_controls(df, summary, FIGURES_DIR, suf)

    render_outlier_contact_sheet(df, CONTACT_SHEETS_DIR / f"top10_biometric_outliers_vs_typical{suf}.png")
    render_outlier_contact_sheet(
        df,
        CONTACT_SHEETS_DIR / f"pure_body_text_top10_vs_typical{suf}.png",
        title="ONE-SCRIBE TEST - TOP 10 PURE BODY-TEXT OUTLIERS (MAX +0.95 sd)  VS.  PROTOTYPICAL HERMAN FOLIOS",
        pure_body_only=True,
    )
    render_darkest_contact_sheet(df, profile.raw_dir, CONTACT_SHEETS_DIR / f"top10_most_handled_spreads{suf}.png")

    # Decoupled editorial JSON export for future video/web use
    atlas_json = {
        "summary": summary,
        "textual_summary": dna_sum,
        "folios": df.to_dicts(),
        "textual_dna": dna_df.to_dicts() if len(dna_df) else [],
    }
    json_out = OUTPUTS_DIR / f"atlas_data{suf}.json"
    json_out.write_text(json.dumps(atlas_json, indent=2, default=str), encoding="utf-8")
    print(f"Saved decoupled JSON export: {json_out}")

    atlas_html = OUTPUTS_DIR / f"codex_gigas_atlas{suf}.html"
    build_interactive_atlas(df, dna_df, summary, dna_sum, atlas_html)


if __name__ == "__main__":
    main()
