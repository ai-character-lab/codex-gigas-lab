"""Stage 11: Export compact editorial JSON + crisp WebP plates for the interactive web showcase."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from PIL import Image
from skimage.filters import threshold_sauvola
from sklearn.metrics import roc_curve

from codex_lab.config import (
    CROP_BOXES_PARQUET,
    DATA_ROOT,
    FEATURES_DIR,
    FOLIOS_PARQUET,
    RAW_LOC_NATIVE_DIR,
    RAW_LOC_DIR,
    RESULTS_DIR,
)
from codex_lab.layout import analyze_page_layout, compute_ink_and_color_masks, detect_parchment_bbox, detect_two_columns
from codex_lab.theme import SECTION_LABELS

# Load shared helpers from 10_hardening_audit.py
_h_spec = importlib.util.spec_from_file_location("hardening", Path(__file__).parent / "10_hardening_audit.py")
hardening = importlib.util.module_from_spec(_h_spec)
assert _h_spec and _h_spec.loader
_h_spec.loader.exec_module(hardening)

OUT_ROOT = Path(os.environ.get("CODEX_WEB_OUT", "docs"))
ASSETS_DIR = OUT_ROOT / "assets"
DATA_DIR = OUT_ROOT / "data"


def lab_to_hex(L: float, a: float, b: float) -> str:
    """Convert standard CIELAB (L: 0..100, a/b: -128..127) to sRGB hex string."""
    if not (np.isfinite(L) and np.isfinite(a) and np.isfinite(b)):
        return "#C8BBA2"
    lab_u8 = np.array(
        [[[
            int(np.clip(round(L * 255.0 / 100.0), 0, 255)),
            int(np.clip(round(a + 128.0), 0, 255)),
            int(np.clip(round(b + 128.0), 0, 255)),
        ]]],
        dtype=np.uint8,
    )
    rgb = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB)[0, 0]
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


def save_webp(img_rgb: np.ndarray, dest: Path, max_w: int = 0, quality: int = 84) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(img_rgb)
    if max_w > 0 and im.width > max_w:
        nh = max(1, int(round(im.height * (max_w / im.width))))
        im = im.resize((max_w, nh), Image.Resampling.LANCZOS)
    im.save(dest, format="WEBP", quality=quality, method=6)


def make_broken_sauvola_crop(img_bgr: np.ndarray, scale_factor: float = 1.0, target_size: int = 256) -> np.ndarray:
    """Reproduce the v0.9 brittle Sauvola binary + white-border trap so readers see how AI cheated."""
    work = hardening.mask_rubric_pixels(img_bgr)
    if abs(scale_factor - 1.0) > 0.03:
        nw = max(32, int(round(work.shape[1] * scale_factor)))
        nh = max(32, int(round(work.shape[0] * scale_factor)))
        work = cv2.resize(work, (nw, nh), interpolation=cv2.INTER_AREA)
    h, w = work.shape[:2]
    if h >= target_size and w >= target_size:
        y0, x0 = (h - target_size) // 2, (w - target_size) // 2
        work = work[y0 : y0 + target_size, x0 : x0 + target_size]
    else:
        canvas = np.full((target_size, target_size, 3), 255, dtype=np.uint8)
        dy0, dx0 = (target_size - h) // 2, (target_size - w) // 2
        canvas[dy0 : dy0 + h, dx0 : dx0 + w] = work
        work = canvas
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    thr = threshold_sauvola(gray, window_size=35, k=0.22)
    b = (gray < thr).astype(np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mono = np.where(b > 0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(mono, cv2.COLOR_GRAY2RGB)


def rolling_median(xs: np.ndarray, ys: np.ndarray, win: int = 17) -> list[dict]:
    order = np.argsort(xs)
    xo, yo = xs[order], ys[order]
    half = win // 2
    pts = []
    # Downsample gracefully (~150 points max) for razor-sharp, tiny SVG paths
    step = max(1, len(xo) // 160)
    for i in range(0, len(xo), step):
        seg = yo[max(0, i - half) : min(len(yo), i + half + 1)]
        ok = seg[np.isfinite(seg)]
        if len(ok):
            pts.append({"f": round(float(xo[i]), 1), "v": round(float(np.median(ok)), 3)})
    if len(xo) > 0 and (len(xo) - 1) % step != 0:
        seg = yo[max(0, len(xo) - 1 - half) :]
        ok = seg[np.isfinite(seg)]
        if len(ok):
            pts.append({"f": round(float(xo[-1]), 1), "v": round(float(np.median(ok)), 3)})
    return pts


def export_plates(folios_df: pl.DataFrame, crops_df: pl.DataFrame, hard_sum: dict) -> None:
    label_to_cid = {r["label"]: r["canvas_id"] for r in folios_df.to_dicts()}

    # 1. Hero / Stained-Hinge museum plates (~640px wide WebP)
    hinge_specs = [
        ("f. 289v", "plate_289v_heavenly_city.webp", 640),
        ("f. 290r", "plate_290r_devil.webp", 640),
        ("f. 287v", "plate_287v_penitential.webp", 560),
        ("f. 290v", "plate_290v_exorcisms.webp", 560),
        ("f. 1v", "plate_1v_alphabets.webp", 560),
    ]
    for lbl, fname, mw in hinge_specs:
        cid = label_to_cid[lbl]
        bgr = cv2.imread(str(RAW_LOC_DIR / f"{cid}.jpg"))
        assert bgr is not None, f"Missing {cid}"
        save_webp(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ASSETS_DIR / fname, max_w=mw, quality=84)

    # 2. Outlier reveal crops (320x320 square WebP from upper-left text crop)
    outlier_specs = [
        ("f. 254r", "text_ul", "outlier_254r_initial.webp"),
        ("f. 258v", "text_ul", "outlier_258v_initial.webp"),
        ("f. 65r", "text_ul", "outlier_65r_initial.webp"),
        ("f. 91v", "text_ul", "outlier_91v_incipit.webp"),
    ]
    for lbl, slot, fname in outlier_specs:
        cid = label_to_cid[lbl]
        hit = crops_df.filter((pl.col("canvas_id") == cid) & (pl.col("slot") == slot))
        assert len(hit) > 0, f"Missing crop {lbl} {slot}"
        bgr = cv2.imread(hit["crop_path"][0])
        save_webp(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ASSETS_DIR / fname, max_w=320, quality=84)

    # 3. Blind Lineup (Herman + 3 external e-codices Bibles) across all 3 visual modes
    h_cid = label_to_cid["f. 145r"]
    h_hit = crops_df.filter((pl.col("canvas_id") == h_cid) & (pl.col("slot") == "text_ul"))
    h_bgr = cv2.imread(h_hit["crop_path"][0])
    save_webp(cv2.cvtColor(h_bgr, cv2.COLOR_BGR2RGB), ASSETS_DIR / "lineup_herman_rgb.webp", max_w=320, quality=86)
    save_webp(make_broken_sauvola_crop(h_bgr, 1.0, 256), ASSETS_DIR / "lineup_herman_broken_bin.webp", max_w=320, quality=88)
    save_webp(hardening.make_ink_only_crop(h_bgr, 1.0, 256, True), ASSETS_DIR / "lineup_herman_norm_gray.webp", max_w=320, quality=86)

    scale_map = hard_sum["test_bc_second_scribe_calibration"]["external_scale_factors"]
    ctrl_root = DATA_ROOT / "control_manuscripts"
    ext_map = [
        ("engelberg", "engelberg_bke0003"),
        ("stgallen", "stgallen_csg0076"),
        ("bodmer", "bodmer_28"),
    ]
    for short_key, ms_id in ext_map:
        pages = sorted((ctrl_root / ms_id).glob("p*.jpg"))
        assert pages, f"Missing control pages for {ms_id}"
        # Pick middle interior page for crisp representative calligraphy
        im = cv2.imread(str(pages[len(pages) // 2]))
        ih, iw = im.shape[:2]
        lay = analyze_page_layout(im, side="r", tier1_crop_px=256)
        text_boxes = [c for c in lay.crops_tier1 if c.kind == "text" and c.ink_ratio >= 0.08]
        c = text_boxes[0]
        crop = im[c.y : c.y + c.h, c.x : c.x + c.w]
        if crop.shape[:2] != (256, 256):
            crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
        cx, cy = c.x + c.w // 2, c.y + c.h // 2
        lw, lh = min(512, iw), min(512, ih)
        lx0 = max(0, min(cx - lw // 2, iw - lw))
        ly0 = max(0, min(cy - lh // 2, ih - lh))
        large_crop = im[ly0 : ly0 + lh, lx0 : lx0 + lw]
        sf = float(scale_map[ms_id]["scale_to_herman"])

        save_webp(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), ASSETS_DIR / f"lineup_{short_key}_rgb.webp", max_w=320, quality=86)
        save_webp(make_broken_sauvola_crop(crop, sf, 256), ASSETS_DIR / f"lineup_{short_key}_broken_bin.webp", max_w=320, quality=88)
        save_webp(hardening.make_ink_only_crop(large_crop, sf, 256, True), ASSETS_DIR / f"lineup_{short_key}_norm_gray.webp", max_w=320, quality=86)

    # 4. HTR Line Strips from native f. 256r (Matthew 14:12-14)
    cid_256 = label_to_cid["f. 256r"]
    nat_256 = RAW_LOC_NATIVE_DIR / f"{cid_256}.jpg"
    if nat_256.exists():
        im256 = cv2.imread(str(nat_256))
        pbox = detect_parchment_bbox(im256)
        ink_m, _ = compute_ink_and_color_masks(im256)
        lc, _, _ = detect_two_columns(ink_m, pbox)
        if lc:
            import importlib.util as _iu
            hs = _iu.spec_from_file_location("htr_mod", Path(__file__).parent / "08_latin_htr.py")
            hm = _iu.module_from_spec(hs)
            assert hs and hs.loader
            hs.loader.exec_module(hm)
            # 3-line accidental crop (old pitch) vs exact 1-line crop
            cx0, cy0, cx1, cy1 = lc
            col = im256[cy0:cy1, cx0:cx1]
            # Find clean middle line around line 8 (~450px into col)
            strips_1 = hm.segment_column_lines(im256, lc, max_lines=10, offset_start=6)
            if strips_1:
                save_webp(strips_1[1], ASSETS_DIR / "htr_256r_1line.webp", max_w=760, quality=86)
            # Grab 3-line band around the exact same vertical area
            mid_y = cy0 + int(0.11 * (cy1 - cy0))
            band = im256[max(0, mid_y - 54) : min(im256.shape[0], mid_y + 54), cx0:cx1]
            save_webp(cv2.cvtColor(band, cv2.COLOR_BGR2RGB), ASSETS_DIR / "htr_256r_3lines.webp", max_w=760, quality=84)


def build_json(out_root: Path | None = None) -> None:
    global OUT_ROOT, ASSETS_DIR, DATA_DIR
    if out_root is not None:
        OUT_ROOT = out_root
        ASSETS_DIR = OUT_ROOT / "assets"
        DATA_DIR = OUT_ROOT / "data"
    folios_df = pl.read_parquet(FOLIOS_PARQUET)
    scores_df = pl.read_parquet(RESULTS_DIR / "folio_scores.parquet").sort("folio_sort")
    crops_df = pl.read_parquet(CROP_BOXES_PARQUET)
    metro_crops = pl.read_parquet(FEATURES_DIR / "stroke_metrology_crops.parquet")
    f_sum = json.loads((RESULTS_DIR / "forensic_summary.json").read_text(encoding="utf-8"))
    h_sum = json.loads((RESULTS_DIR / "hardening_summary.json").read_text(encoding="utf-8"))
    cal_df = pl.read_parquet(RESULTS_DIR / "hardening_calibration.parquet")

    export_plates(folios_df, crops_df, h_sum)

    # Compute per-folio left/right nib slant + wobble for clean interactive spine & curvature SVG
    clean_mc = (
        metro_crops.join(
            scores_df.select("canvas_id", "parch_L_median", "ink_area_ratio", "is_illustration", "side", "folio_sort"),
            on="canvas_id",
            how="inner",
        )
        .filter((~pl.col("is_illustration")) & (pl.col("parch_L_median") >= 52.0) & (pl.col("ink_area_ratio") >= 0.10))
        .with_columns(
            pl.when(pl.col("slot").is_in(["text_ul", "text_ll"])).then(pl.lit("L")).otherwise(pl.lit("R")).alias("cs")
        )
    )
    lr_agg = (
        clean_mc.group_by(["canvas_id", "cs"])
        .agg(pl.col("nib_slant_deg").median().alias("sl"), pl.col("baseline_wobble_px").median().alias("wb"))
    )
    left_map = {r["canvas_id"]: r for r in lr_agg.filter(pl.col("cs") == "L").to_dicts()}
    right_map = {r["canvas_id"]: r for r in lr_agg.filter(pl.col("cs") == "R").to_dicts()}

    # Build spine array (621 numbered folios)
    spine = []
    for r in scores_df.to_dicts():
        cid = r["canvas_id"]
        L = float(r["parch_L_median"]) if r["parch_L_median"] is not None else 65.0
        a = float(r["parch_a_median"]) if r["parch_a_median"] is not None else 3.0
        b = float(r["parch_b_median"]) if r["parch_b_median"] is not None else 15.0
        sl_l = left_map.get(cid, {}).get("sl")
        sl_r = right_map.get(cid, {}).get("sl")
        wb_l = left_map.get(cid, {}).get("wb")
        spine.append({
            "f": round(float(r["folio_sort"]), 1),
            "label": r["label"],
            "sec": r["section"],
            "sec_lbl": SECTION_LABELS.get(r["section"], r["section"]),
            "L": round(L, 1),
            "rgb": lab_to_hex(L, a, b),
            "dz": round(float(r["darkening_z"]), 2) if r["darkening_z"] is not None and np.isfinite(r["darkening_z"]) else 0.0,
            "anom": round(float(r["anomaly_score"]), 2) if r["anomaly_score"] is not None and np.isfinite(r["anomaly_score"]) else None,
            "slL": round(float(sl_l), 2) if sl_l is not None and np.isfinite(sl_l) else None,
            "slR": round(float(sl_r), 2) if sl_r is not None and np.isfinite(sl_r) else None,
            "wb": round(float(wb_l), 2) if wb_l is not None and np.isfinite(wb_l) else None,
            "illus": bool(r["is_illustration"]),
            "miss": bool(r["near_missing_leaf"]),
            "url": r["loc_viewer_url"],
        })

    # Precomputed rolling median curves for Chapter 2 curvature explorer
    pts_l = np.array([(p["f"], p["slL"]) for p in spine if p["slL"] is not None], dtype=np.float64)
    pts_r = np.array([(p["f"], p["slR"]) for p in spine if p["slR"] is not None], dtype=np.float64)
    pts_asym_r = np.array(
        [(p["f"], p["slR"] - p["slL"]) for p in spine if p["slL"] is not None and p["slR"] is not None and p["label"].endswith("r")],
        dtype=np.float64,
    )
    pts_asym_v = np.array(
        [(p["f"], p["slR"] - p["slL"]) for p in spine if p["slL"] is not None and p["slR"] is not None and p["label"].endswith("v")],
        dtype=np.float64,
    )
    pts_mean = np.array(
        [(p["f"], 0.5 * (p["slL"] + p["slR"])) for p in spine if p["slL"] is not None and p["slR"] is not None],
        dtype=np.float64,
    )

    # Precomputed Mode 3 histogram + external points for Chapter 3
    cg_vals = cal_df.filter(pl.col("group") == "codex_gigas")["mode3_dist"].to_numpy()
    counts, edges = np.histogram(cg_vals, bins=28, range=(0.0, 0.70))
    hist = [
        {"x0": round(float(edges[i]), 3), "x1": round(float(edges[i + 1]), 3), "c": int(counts[i])}
        for i in range(len(counts))
    ]
    ext_pts = [
        {"ms": r["ms_id"], "short": r["section"], "lbl": r["label"], "d": round(float(r["mode3_dist"]), 4)}
        for r in cal_df.filter(pl.col("group") == "external_control").to_dicts()
    ]

    # Build clean ROC approximation from actual distances? Use Mode 3 exact curve + Mode 1/2 summary points
    y_m3 = np.concatenate([np.zeros(len(cg_vals)), np.ones(len(ext_pts))])
    s_m3 = np.concatenate([cg_vals, np.array([e["d"] for e in ext_pts])])
    fpr3, tpr3, _ = roc_curve(y_m3, s_m3)
    roc_step = max(1, len(fpr3) // 65)
    roc_m3 = [{"x": round(float(fpr3[i]), 4), "y": round(float(tpr3[i]), 4)} for i in range(0, len(fpr3), roc_step)]
    if roc_m3[-1]["x"] < 1.0 or roc_m3[-1]["y"] < 1.0:
        roc_m3.append({"x": 1.0, "y": 1.0})

    payload = {
        "meta": {
            "total_canvases": 629,
            "numbered_folios": len(spine),
            "paired_curvature_folios": h_sum["test_a_binding_curvature"]["n_paired_folios"],
            "calibrated_folios": h_sum["test_bc_second_scribe_calibration"]["modes"]["mode3_scale_matched_gray"]["n_herman_folios"],
            "htr_folios": 66,
            "api_cost_gbp": 0,
            "pos_control_auc": f_sum["positive_control"]["roc_auc"],
            "rv_corr_raw": f_sum["confounder_check"]["recto_verso_abs_corr_pc1_raw"],
            "rv_corr_adj": f_sum["confounder_check"]["recto_verso_abs_corr_pc1_adj"],
            "missing_leaf_near_sd": f_sum["missing_leaf_proximity_test"]["median_near"],
            "missing_leaf_far_sd": f_sum["missing_leaf_proximity_test"]["median_far"],
            "skin_ari": f_sum["skin_cluster_section_ari"],
        },
        "spine": spine,
        "curvature": {
            "stats": h_sum["test_a_binding_curvature"],
            "left_col": rolling_median(pts_l[:, 0], pts_l[:, 1], 17),
            "right_col": rolling_median(pts_r[:, 0], pts_r[:, 1], 17),
            "mean_slant": rolling_median(pts_mean[:, 0], pts_mean[:, 1], 17),
            "recto_asym": rolling_median(pts_asym_r[:, 0], pts_asym_r[:, 1], 19),
            "verso_asym": rolling_median(pts_asym_v[:, 0], pts_asym_v[:, 1], 19),
            "campaigns": [
                {"f0": 1.5, "f1": 118.0, "name": "Old Testament", "range": "81.5–86.0°", "col": "#264B73"},
                {"f0": 118.5, "f1": 252.5, "name": "Josephus · Isidore · Medical", "range": "87.0–90.0°", "col": "#B8862D"},
                {"f0": 253.0, "f1": 278.5, "name": "New Testament", "range": "82.5–84.5°", "col": "#B23028"},
                {"f0": 279.0, "f1": 312.5, "name": "Epistles · Cosmas · Calendar", "range": "88.0–89.5°", "col": "#2E6F5E"},
            ],
        },
        "calibration": {
            "modes": h_sum["test_bc_second_scribe_calibration"]["modes"],
            "external_scale_factors": h_sum["test_bc_second_scribe_calibration"]["external_scale_factors"],
            "herman_pitch_px": h_sum["test_bc_second_scribe_calibration"]["herman_median_pitch_px"],
            "mode3_hist": hist,
            "external_points": ext_pts,
            "roc_mode3": roc_m3,
            "broken_sauvola_auc": 0.9928,
        },
        "htr": {
            "verse_matches": [
                {"label": "f. 256r", "book": "Gospels (Vulgate)", "verse": "Matthew 14:5–6", "sim": 76.9, "note": "Pilot match — Herod & Salome (John the Baptist's beheading)"},
                {"label": "f. 52r", "book": "Old Testament (Vulgate)", "verse": "Book of Daniel", "sim": 75.9, "note": "Pilot match — Nebuchadnezzar / Jerusalem"},
                {"label": "f. 265v", "book": "Gospels (Vulgate)", "verse": "Luke 20:43–44", "sim": 66.3, "note": "Full 66-folio sweep match"},
                {"label": "f. 276v", "book": "Revelation (Vetus Latina)", "verse": "Rev 3:3–4 & Rev 7", "sim": 65.8, "note": "Transposed word order: 'nomina pauca'"},
                {"label": "f. 272r", "book": "Acts (Vetus Latina)", "verse": "Acts 17:11", "sim": 63.8, "note": "Thessalonians / Beroea passage"},
            ],
            "steps": [
                {
                    "id": "three_line",
                    "badge": "Attempt 1 · Broken",
                    "title": "3-line strip feeds TrOCR a visual pile-up",
                    "img": "assets/htr_256r_3lines.webp",
                    "conf": "0.52",
                    "sim": "46.4%",
                    "output": "quide sunt insciatori. & qui exiliquor inuenitur & alitius -sanis. secuntudo ł t̃tiȩciponitur bahit᷑",
                    "explain": "Because Codex Gigas rules ~106 tight lines per column, our initial peak spacing skipped every other line and fed TrOCR three stacked lines—so it fell back on hallucinating Latin grammar phrases from its training set.",
                },
                {
                    "id": "one_line",
                    "badge": "Attempt 2 · Fixed",
                    "title": "Single-line crop unlocks 13th-century Latin",
                    "img": "assets/htr_256r_1line.webp",
                    "conf": "0.66",
                    "sim": "76.9%",
                    "output": "stratalis heidos saltaui filã heidatio is iuuenio. & placue hierudo · Vnde qui iurento p̃dictis est tradare · ... futurbã multã & misertꝰ eis",
                    "explain": "Dropping minimum line spacing to ch // 160 isolated single crisp lines. Without changing the model at all, TrOCR suddenly read Matthew 14:6–14 complete with authentic medieval abbreviation marks.",
                },
                {
                    "id": "vulgate_lock",
                    "badge": "Step 3 · 4-Gram Alignment",
                    "title": "Character 4-grams lock onto the exact verse",
                    "img": "assets/htr_256r_1line.webp",
                    "conf": "0.66",
                    "sim": "76.9%",
                    "output": "Ref (Clementine Vulgate, Matthew 14:6–7): “die autem natalis herodis saltauit filia herodiadis in medio et placuit herodi unde cum iuramento pollicitus est ei dare”",
                    "explain": "Exact-word search missed spelling slips like heidos/herodis. Character 4-gram seeding locked straight onto Matthew 14:6–7—and caught Vetus Latina divergence on the pilot (p = 0.018), though ornate lines across 66 folios washed out the group test (p = 0.930).",
                },
            ],
        },
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_json = DATA_DIR / "codex_showcase.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Exported {out_json} ({out_json.stat().st_size:,} bytes)")
    total_assets = sum(p.stat().st_size for p in ASSETS_DIR.glob("*.webp"))
    print(f"Exported {len(list(ASSETS_DIR.glob('*.webp')))} WebP plates ({total_assets / 1024:.1f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export compact JSON and WebP plates for the static showcase.")
    ap.add_argument("--out", default="", help="Output directory (defaults to $CODEX_WEB_OUT or ./docs)")
    args = ap.parse_args()
    build_json(Path(args.out) if args.out else None)
