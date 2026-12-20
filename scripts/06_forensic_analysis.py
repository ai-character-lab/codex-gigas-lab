"""Stage 4: Confounder-adjusted statistical forensics, positive controls, outliers & change-points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import hdbscan
import numpy as np
import polars as pl
import ruptures as rpt
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import umap

from codex_lab.config import FEATURES_DIR, FOLIOS_PARQUET, RESULTS_DIR, SEED, ensure_data_dirs


def residualize_matrix(Y: np.ndarray, X_conf: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Linearly regress out confounder matrix X_conf from feature matrix Y (preserving global mean)."""
    if X_conf.shape[1] == 0 or Y.shape[0] < 6:
        return Y.copy()
    valid_x = np.nan_to_num(X_conf, nan=0.0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(valid_x)
    reg = Ridge(alpha=alpha)
    reg.fit(Xs, Y)
    return Y - reg.predict(Xs) + Y.mean(axis=0, keepdims=True)


def compute_mahalanobis_scores(X: np.ndarray, n_components: int = 8) -> np.ndarray:
    """Robust PCA-projected Mahalanobis distance from the central scribe distribution."""
    n, d = X.shape
    k = max(2, min(n_components, n - 2, d))
    pca = PCA(n_components=k, random_state=SEED)
    Z = pca.fit_transform(X)
    mu = np.median(Z, axis=0)
    cov = np.cov(Z, rowvar=False) + np.eye(k) * 1e-4
    inv_cov = np.linalg.inv(cov)
    diff = Z - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", diff, inv_cov, diff))


def detect_changepoints(series: np.ndarray, pen_scale: float = 6.0) -> list[int]:
    """Run PELT change-point detection on a 1D or 2D ordered series (returns 0-based split indices)."""
    if series.ndim == 1:
        series = series.reshape(-1, 1)
    n = series.shape[0]
    if n < 12:
        return []
    clean = np.nan_to_num(series, nan=np.nanmedian(series, axis=0))
    std = np.std(clean, axis=0)
    std[std < 1e-8] = 1.0
    normed = (clean - np.mean(clean, axis=0)) / std
    algo = rpt.Pelt(model="rbf", min_size=max(5, n // 30)).fit(normed)
    pen = pen_scale * np.log(max(n, 2))
    bps = algo.predict(pen=pen)
    return [int(b) for b in bps if b < n]


def run_positive_control_check(
    hand_emb: np.ndarray,
    ctrl_emb: np.ndarray,
) -> dict[str, float]:
    """Verify embedding pipeline cleanly separates non-body-text controls from Herman's body text."""
    if ctrl_emb.shape[0] == 0 or hand_emb.shape[0] < 5:
        return {"roc_auc": float("nan"), "n_body": int(hand_emb.shape[0]), "n_ctrl": 0}
    centroid = hand_emb.mean(axis=0)
    centroid /= max(np.linalg.norm(centroid), 1e-8)
    body_dist = 1.0 - (hand_emb @ centroid)
    ctrl_dist = 1.0 - (ctrl_emb @ centroid)
    y_true = np.concatenate([np.zeros(len(body_dist)), np.ones(len(ctrl_dist))])
    scores = np.concatenate([body_dist, ctrl_dist])
    auc = float(roc_auc_score(y_true, scores))
    return {
        "roc_auc": round(auc, 4),
        "n_body": int(len(body_dist)),
        "n_ctrl": int(len(ctrl_dist)),
        "body_dist_median": round(float(np.median(body_dist)), 4),
        "ctrl_dist_median": round(float(np.median(ctrl_dist)), 4),
        "body_dist_p95": round(float(np.percentile(body_dist, 95)), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()

    ensure_data_dirs()
    suf = "_pilot" if args.pilot else ""

    folios_df = pl.read_parquet(FOLIOS_PARQUET)
    parch_df = pl.read_parquet(FEATURES_DIR / f"parchment_layout{suf}.parquet")
    stroke_df = pl.read_parquet(FEATURES_DIR / f"stroke_metrology{suf}.parquet")
    hand_df = pl.read_parquet(FEATURES_DIR / f"hand_embeddings{suf}.parquet")
    skin_df = pl.read_parquet(FEATURES_DIR / f"skin_embeddings{suf}.parquet")
    ctrl_path = FEATURES_DIR / f"positive_controls{suf}.parquet"
    ctrl_df = pl.read_parquet(ctrl_path) if ctrl_path.exists() else pl.DataFrame()

    # Join all Phase 1 tables on canvas_id
    base = (
        folios_df.select(
            "canvas_idx", "canvas_id", "label", "folio_num", "side", "folio_sort",
            "section", "bible_tradition", "is_text_folio", "is_illustration",
            "near_missing_leaf", "loc_viewer_url", "kb_viewer_url",
        )
        .join(
            parch_df.drop(["canvas_idx", "label", "folio_num", "side", "folio_sort", "section", "is_illustration"]),
            on="canvas_id",
            how="inner",
        )
        .join(
            stroke_df.drop(["canvas_idx", "label", "section"]),
            on="canvas_id",
            how="left",
        )
        .join(
            hand_df.select("canvas_id", "within_folio_cos_dist_mean", "within_folio_cos_dist_max", pl.col("embedding").alias("hand_emb")),
            on="canvas_id",
            how="left",
        )
        .join(
            skin_df.select("canvas_id", "glcm_contrast", "glcm_homogeneity", "glcm_energy", "hf_energy", pl.col("embedding").alias("skin_emb")),
            on="canvas_id",
            how="left",
        )
        .sort("canvas_idx")
    )

    # Whole-book parchment darkening z-scores (include illustrations like 289v Heavenly City & 290r Devil!)
    l_vals = base["parch_L_median"].to_numpy()
    l_med = float(np.nanmedian(l_vals))
    l_mad = float(np.nanmedian(np.abs(l_vals - l_med))) * 1.4826
    l_scale = l_mad if l_mad > 1e-4 else float(np.nanstd(l_vals))
    darkening_z = (l_med - l_vals) / max(l_scale, 1e-4)  # Positive = DARKER than typical folio

    b_vals = base["parch_b_median"].to_numpy()
    b_med = float(np.nanmedian(b_vals))
    b_mad = float(np.nanmedian(np.abs(b_vals - b_med))) * 1.4826
    b_scale = b_mad if b_mad > 1e-4 else float(np.nanstd(b_vals))
    yellowing_z = (b_vals - b_med) / max(b_scale, 1e-4)

    base = base.with_columns(
        pl.Series("darkening_z", darkening_z),
        pl.Series("yellowing_z", yellowing_z),
    )

    # Subset to text-bearing folios with valid handwriting embeddings for scribe forensics
    text_df = base.filter(pl.col("hand_emb").is_not_null() & (~pl.col("is_illustration"))).sort("canvas_idx")
    hand_emb_raw = np.vstack(text_df["hand_emb"].to_list()).astype(np.float32)

    # Positive control validation
    ctrl_emb = np.vstack(ctrl_df["embedding"].to_list()).astype(np.float32) if len(ctrl_df) > 0 else np.zeros((0, hand_emb_raw.shape[1]), dtype=np.float32)
    ctrl_stats = run_positive_control_check(hand_emb_raw, ctrl_emb)
    print(f"Positive control ROC-AUC: {ctrl_stats['roc_auc']} (n_body={ctrl_stats['n_body']}, n_ctrl={ctrl_stats['n_ctrl']})")

    # Build confounder matrix: recto/verso indicator + parchment lightness + GLCM roughness/homogeneity
    # (controls for Gregory's Rule hair-side vs flesh-side + studio left/right lighting)
    is_verso = (text_df["side"] == "v").cast(pl.Float32).to_numpy()
    conf_cols = [
        is_verso,
        text_df["parch_L_median"].to_numpy().astype(np.float32),
        text_df["glcm_contrast"].to_numpy().astype(np.float32),
        text_df["glcm_homogeneity"].to_numpy().astype(np.float32),
    ]
    X_conf = np.column_stack(conf_cols)
    # Check recto/verso variance BEFORE residualization
    raw_pca1 = PCA(n_components=1, random_state=SEED).fit_transform(hand_emb_raw).ravel()
    rv_corr_raw = float(abs(np.corrcoef(is_verso, raw_pca1)[0, 1])) if np.std(is_verso) > 0 else 0.0

    hand_emb_adj = residualize_matrix(hand_emb_raw, X_conf, alpha=5.0)
    adj_pca1 = PCA(n_components=1, random_state=SEED).fit_transform(hand_emb_adj).ravel()
    rv_corr_adj = float(abs(np.corrcoef(is_verso, adj_pca1)[0, 1])) if np.std(is_verso) > 0 else 0.0

    # Also residualize key calligraphic stroke metrics
    stroke_cols = [
        "stroke_width_med_px",
        "thick_thin_ratio",
        "nib_slant_deg",
        "baseline_wobble_px",
        "micro_tremor_index",
        "ink_dip_variance",
    ]
    S_raw = np.column_stack([text_df[c].to_numpy().astype(np.float32) for c in stroke_cols])
    S_clean = np.nan_to_num(S_raw, nan=np.nanmedian(S_raw, axis=0))
    S_adj = residualize_matrix(S_clean, X_conf, alpha=2.0)

    # Combined PCA drift axis + Mahalanobis + Isolation Forest anomaly scores
    pca_hand = PCA(n_components=min(10, len(text_df) - 2), random_state=SEED)
    hand_pcs = pca_hand.fit_transform(hand_emb_adj)
    maha = compute_mahalanobis_scores(hand_emb_adj, n_components=min(8, len(text_df) - 2))

    # Cosine distance from codex median centroid
    adj_norm = hand_emb_adj / np.maximum(np.linalg.norm(hand_emb_adj, axis=1, keepdims=True), 1e-8)
    med_centroid = np.median(adj_norm, axis=0)
    med_centroid /= max(np.linalg.norm(med_centroid), 1e-8)
    cos_anomaly = 1.0 - (adj_norm @ med_centroid)

    iso = IsolationForest(random_state=SEED, contamination=0.05)
    iso_score = -iso.fit(hand_pcs[:, : min(6, hand_pcs.shape[1])]).score_samples(
        hand_pcs[:, : min(6, hand_pcs.shape[1])]
    )

    # Unified anomaly index (mean z-score of Mahalanobis, cosine distance, and Isolation Forest)
    def _z(x: np.ndarray) -> np.ndarray:
        s = float(np.std(x))
        return (x - float(np.mean(x))) / (s if s > 1e-8 else 1.0)

    anomaly_score = (_z(maha) + _z(cos_anomaly) + _z(iso_score)) / 3.0

    # UMAP 2D projection of confounder-adjusted scribe space
    n_nbrs = max(3, min(15, len(text_df) - 2))
    reducer = umap.UMAP(n_neighbors=n_nbrs, min_dist=0.15, metric="cosine", random_state=SEED)
    umap_xy = reducer.fit_transform(hand_emb_adj)

    # HDBSCAN clustering on handwriting
    min_cs = max(3, min(12, len(text_df) // 25))
    hdb = hdbscan.HDBSCAN(min_cluster_size=min_cs, metric="euclidean")
    hand_cluster = hdb.fit_predict(umap_xy)

    # Change-point detection (chronological tomography along folio order)
    cp_series = np.column_stack([hand_pcs[:, : min(2, hand_pcs.shape[1])], _z(S_adj[:, 0]), _z(S_adj[:, 4])])
    cp_indices = detect_changepoints(cp_series, pen_scale=4.5 if args.pilot else 6.0)
    cp_folios = [
        {
            "idx": i,
            "canvas_id": text_df["canvas_id"][i],
            "label": text_df["label"][i],
            "section": text_df["section"][i],
            "folio_sort": float(text_df["folio_sort"][i]),
        }
        for i in cp_indices
    ]

    # Chronological monotonic drift test (Spearman correlation with folio_sort)
    from scipy.stats import spearmanr

    f_order = text_df["folio_sort"].to_numpy()
    drift_tests = {}
    for col_i, cname in enumerate(stroke_cols):
        rho, pval = spearmanr(f_order, S_adj[:, col_i])
        drift_tests[cname] = {"spearman_rho": round(float(rho), 4), "p_value": float(pval)}
    rho_pc1, p_pc1 = spearmanr(f_order, hand_pcs[:, 0])
    drift_tests["hand_embed_pc1"] = {"spearman_rho": round(float(rho_pc1), 4), "p_value": float(p_pc1)}

    # Skin-texture clustering (calfskin batch / wealthy-patron hypothesis)
    skin_df_valid = base.filter(pl.col("skin_emb").is_not_null()).sort("canvas_idx")
    skin_emb = np.vstack(skin_df_valid["skin_emb"].to_list()).astype(np.float32)
    skin_reducer = umap.UMAP(n_neighbors=max(3, min(15, len(skin_df_valid) - 2)), min_dist=0.2, metric="cosine", random_state=SEED)
    skin_xy = skin_reducer.fit_transform(skin_emb)
    skin_cluster = hdbscan.HDBSCAN(min_cluster_size=max(3, min(12, len(skin_df_valid) // 25))).fit_predict(skin_xy)
    # Test alignment between skin cluster and manuscript section via Adjusted Rand Index
    from sklearn.metrics import adjusted_rand_score

    skin_section_ari = float(adjusted_rand_score(skin_df_valid["section"].to_list(), skin_cluster))

    # Build scores table back on base
    text_scores_df = pl.DataFrame(
        {
            "canvas_id": text_df["canvas_id"],
            "hand_pc1": hand_pcs[:, 0].astype(np.float32),
            "hand_pc2": hand_pcs[:, 1].astype(np.float32) if hand_pcs.shape[1] > 1 else np.zeros(len(text_df), dtype=np.float32),
            "umap_x": umap_xy[:, 0].astype(np.float32),
            "umap_y": umap_xy[:, 1].astype(np.float32),
            "hand_cluster": hand_cluster.astype(np.int32),
            "mahalanobis_dist": maha.astype(np.float32),
            "cos_anomaly": cos_anomaly.astype(np.float32),
            "isoforest_score": iso_score.astype(np.float32),
            "anomaly_score": anomaly_score.astype(np.float32),
            "stroke_width_adj": S_adj[:, 0].astype(np.float32),
            "nib_slant_adj": S_adj[:, 2].astype(np.float32),
            "micro_tremor_adj": S_adj[:, 4].astype(np.float32),
        }
    )

    skin_scores_df = pl.DataFrame(
        {
            "canvas_id": skin_df_valid["canvas_id"],
            "skin_umap_x": skin_xy[:, 0].astype(np.float32),
            "skin_umap_y": skin_xy[:, 1].astype(np.float32),
            "skin_cluster": skin_cluster.astype(np.int32),
        }
    )

    final_df = (
        base.drop(["hand_emb", "skin_emb"])
        .join(text_scores_df, on="canvas_id", how="left")
        .join(skin_scores_df, on="canvas_id", how="left")
        .sort("canvas_idx")
    )

    scores_out = RESULTS_DIR / f"folio_scores{suf}.parquet"
    final_df.write_parquet(scores_out)

    # Top rankings
    top_outliers = (
        final_df.filter(pl.col("anomaly_score").is_not_null())
        .sort("anomaly_score", descending=True)
        .select("canvas_id", "label", "section", "anomaly_score", "mahalanobis_dist", "within_folio_cos_dist_mean", "stroke_width_med_px", "micro_tremor_index")
        .head(25)
        .to_dicts()
    )
    top_dark = (
        final_df.sort("parch_L_median")
        .select("canvas_id", "label", "section", "parch_L_median", "darkening_z", "yellowing_z", "corner_grime_dL")
        .head(20)
        .to_dicts()
    )
    top_grime = (
        final_df.filter(pl.col("corner_grime_dL").is_not_null())
        .sort("corner_grime_dL", descending=True)
        .select("canvas_id", "label", "section", "corner_grime_dL", "parch_L_median", "darkening_z")
        .head(20)
        .to_dicts()
    )
    devil_check = (
        final_df.filter(pl.col("label").is_in(["f. 289v", "f. 290r"]))
        .select("canvas_id", "label", "section", "parch_L_median", "darkening_z", "yellowing_z")
        .to_dicts()
    )

    # Missing-leaf proximity test (compare anomaly & darkening near cut-out leaves vs rest)
    from scipy.stats import mannwhitneyu

    near = final_df.filter(pl.col("near_missing_leaf") & pl.col("anomaly_score").is_not_null())["anomaly_score"].to_numpy()
    far = final_df.filter((~pl.col("near_missing_leaf")) & pl.col("anomaly_score").is_not_null())["anomaly_score"].to_numpy()
    missing_leaf_test = {}
    if len(near) >= 2 and len(far) >= 5:
        u_stat, u_p = mannwhitneyu(near, far, alternative="two-sided")
        missing_leaf_test = {
            "n_near": int(len(near)),
            "n_far": int(len(far)),
            "median_near": round(float(np.median(near)), 4),
            "median_far": round(float(np.median(far)), 4),
            "p_value": float(u_p),
        }

    summary = {
        "n_total_folios": int(len(final_df)),
        "n_text_analyzed": int(len(text_df)),
        "positive_control": ctrl_stats,
        "confounder_check": {
            "recto_verso_abs_corr_pc1_raw": round(rv_corr_raw, 4),
            "recto_verso_abs_corr_pc1_adj": round(rv_corr_adj, 4),
        },
        "devil_spread_darkening": devil_check,
        "changepoints": cp_folios,
        "monotonic_drift_spearman": drift_tests,
        "skin_cluster_section_ari": round(skin_section_ari, 4),
        "n_skin_clusters": int(len(set(skin_cluster) - {-1})),
        "n_hand_clusters": int(len(set(hand_cluster) - {-1})),
        "missing_leaf_proximity_test": missing_leaf_test,
        "top_outliers": top_outliers,
        "top_darkest": top_dark,
        "top_thumb_grime": top_grime,
    }
    summary_out = RESULTS_DIR / f"forensic_summary{suf}.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved {scores_out} and {summary_out}")
    print(f"Confounder check (recto/verso |r| on PC1): raw={rv_corr_raw:.3f} -> adj={rv_corr_adj:.3f}")
    print("Devil spread darkening:", devil_check)
    print("Change-points detected:", [f"{c['label']} ({c['section']})" for c in cp_folios])
    print("Top 5 biometric outliers:", [(o["label"], o["section"], round(o["anomaly_score"], 2)) for o in top_outliers[:5]])
    print(f"Skin-cluster vs section ARI: {skin_section_ari:.3f}")


if __name__ == "__main__":
    main()
