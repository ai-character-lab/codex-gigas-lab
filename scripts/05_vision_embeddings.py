"""Stage 3C: Local DINOv2-small (Apple MPS) handwriting & parchment skin embeddings + GLCM texture."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import polars as pl
import torch
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from tqdm import tqdm

from codex_lab.config import (
    CROP_BOXES_PARQUET,
    DINOV2_MODEL_NAME,
    FEATURES_DIR,
    FOLIOS_PARQUET,
    IIIF_SOURCES,
    configure_model_caches,
    ensure_data_dirs,
    get_device,
)


def extract_glcm_features(img_path: Path) -> dict[str, float]:
    """Parchment surface texture descriptors (hair-side vs. flesh-side + skin batch signal)."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"glcm_contrast": float("nan"), "glcm_homogeneity": float("nan"), "glcm_energy": float("nan"), "hf_energy": float("nan")}
    # Quantize to 32 grey levels for robust GLCM on aged vellum
    small = cv2.resize(img, (256, 256))
    q = (small // 8).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1, 3, 6], angles=[0, np.pi / 4, np.pi / 2], levels=32, symmetric=True, normed=True)
    contrast = float(graycoprops(glcm, "contrast").mean())
    homog = float(graycoprops(glcm, "homogeneity").mean())
    energy = float(graycoprops(glcm, "energy").mean())
    lap = cv2.Laplacian(small.astype(np.float32), cv2.CV_32F)
    hf_energy = float(np.std(lap))
    return {
        "glcm_contrast": contrast,
        "glcm_homogeneity": homog,
        "glcm_energy": energy,
        "hf_energy": hf_energy,
    }


def load_dinov2(device: str):
    import timm

    model = timm.create_model(DINOV2_MODEL_NAME, pretrained=True, num_classes=0)
    model.eval().to(device)
    data_cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_cfg, is_training=False)
    return model, transform


@torch.inference_mode()
def embed_paths(
    paths: list[Path],
    model,
    transform,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Return L2-normalized embedding matrix (N, D)."""
    vecs: list[np.ndarray] = []
    for start in tqdm(range(0, len(paths), batch_size), desc="DINOv2 MPS batches"):
        batch_paths = paths[start : start + batch_size]
        imgs = [transform(Image.open(p).convert("RGB")) for p in batch_paths]
        x = torch.stack(imgs, dim=0).to(device)
        out = model(x)
        out = torch.nn.functional.normalize(out, dim=-1)
        vecs.append(out.cpu().numpy().astype(np.float32))
    return np.vstack(vecs) if vecs else np.zeros((0, 384), dtype=np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--source", choices=["loc", "kb"], default="loc")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    configure_model_caches()
    ensure_data_dirs()
    device = get_device()
    print(f"Using device: {device} | model: {DINOV2_MODEL_NAME}")

    boxes_path = CROP_BOXES_PARQUET.with_name("crop_boxes_pilot.parquet") if args.pilot else CROP_BOXES_PARQUET
    crops_df = pl.read_parquet(boxes_path)
    crops_rows = [r for r in crops_df.to_dicts() if Path(r["crop_path"]).exists()]

    model, transform = load_dinov2(device)

    paths = [Path(r["crop_path"]) for r in crops_rows]
    emb = embed_paths(paths, model, transform, device, batch_size=args.batch_size)
    dim = emb.shape[1]

    # Separate text vs. margin embeddings
    text_by_canvas: dict[str, list[np.ndarray]] = {}
    text_meta: dict[str, dict] = {}
    margin_by_canvas: dict[str, list[np.ndarray]] = {}
    margin_glcm: dict[str, list[dict[str, float]]] = {}
    margin_meta: dict[str, dict] = {}

    for r, vec in zip(crops_rows, emb):
        cid = r["canvas_id"]
        if r["kind"] == "text":
            text_by_canvas.setdefault(cid, []).append(vec)
            text_meta[cid] = r
        else:
            margin_by_canvas.setdefault(cid, []).append(vec)
            margin_glcm.setdefault(cid, []).append(extract_glcm_features(Path(r["crop_path"])))
            margin_meta[cid] = r

    # Folio-level handwriting embeddings + within-folio consistency (mean pairwise cosine distance)
    hand_rows: list[dict] = []
    for cid, vlist in sorted(text_by_canvas.items()):
        mat = np.vstack(vlist)
        mean_v = mat.mean(axis=0)
        mean_v /= max(np.linalg.norm(mean_v), 1e-8)
        if len(vlist) >= 2:
            sims = mat @ mat.T
            iu = np.triu_indices(len(vlist), k=1)
            within_dist = float(1.0 - np.mean(sims[iu]))
            within_max = float(1.0 - np.min(sims[iu]))
        else:
            within_dist = float("nan")
            within_max = float("nan")
        meta = text_meta[cid]
        hand_rows.append(
            {
                "canvas_idx": meta["canvas_idx"],
                "canvas_id": cid,
                "label": meta["label"],
                "section": meta["section"],
                "n_text_crops": len(vlist),
                "within_folio_cos_dist_mean": within_dist,
                "within_folio_cos_dist_max": within_max,
                "embedding": mean_v.tolist(),
            }
        )

    hand_out = FEATURES_DIR / ("hand_embeddings_pilot.parquet" if args.pilot else "hand_embeddings.parquet")
    pl.DataFrame(hand_rows).write_parquet(hand_out)
    print(f"Saved {hand_out} ({len(hand_rows)} folios, dim={dim})")

    # Folio-level margin skin-texture embeddings + GLCM
    skin_rows: list[dict] = []
    for cid, vlist in sorted(margin_by_canvas.items()):
        mat = np.vstack(vlist)
        mean_v = mat.mean(axis=0)
        mean_v /= max(np.linalg.norm(mean_v), 1e-8)
        glcms = margin_glcm[cid]
        meta = margin_meta[cid]
        skin_rows.append(
            {
                "canvas_idx": meta["canvas_idx"],
                "canvas_id": cid,
                "label": meta["label"],
                "section": meta["section"],
                "n_margin_crops": len(vlist),
                "glcm_contrast": float(np.nanmean([g["glcm_contrast"] for g in glcms])),
                "glcm_homogeneity": float(np.nanmean([g["glcm_homogeneity"] for g in glcms])),
                "glcm_energy": float(np.nanmean([g["glcm_energy"] for g in glcms])),
                "hf_energy": float(np.nanmean([g["hf_energy"] for g in glcms])),
                "embedding": mean_v.tolist(),
            }
        )

    skin_out = FEATURES_DIR / ("skin_embeddings_pilot.parquet" if args.pilot else "skin_embeddings.parquet")
    pl.DataFrame(skin_rows).write_parquet(skin_out)
    print(f"Saved {skin_out} ({len(skin_rows)} folios, dim={dim})")

    # Positive control embeddings: full-page non-body controls (covers, Devil 290r, Heavenly City 289v,
    # f. 1r alphabets, plus synthetically rotated/inverted/synthetic-display patches from text crops)
    profile = IIIF_SOURCES[args.source]
    folios_df = pl.read_parquet(FOLIOS_PARQUET)
    ctrl_candidates = folios_df.filter(
        (~pl.col("is_text_folio")) | pl.col("is_illustration") | (pl.col("label") == "f. 1r")
    ).to_dicts()
    ctrl_paths: list[Path] = []
    ctrl_meta: list[dict] = []
    for r in ctrl_candidates:
        fpath = profile.raw_dir / f"{r['canvas_id']}.jpg"
        if fpath.exists():
            ctrl_paths.append(fpath)
            ctrl_meta.append({"canvas_id": r["canvas_id"], "label": r["label"], "ctrl_type": r["section"]})

    # Also embed 6 top-center/upper-border regions from text pages (running titles / illuminated headers / parchment edges)
    ctrl_vecs: list[np.ndarray] = []
    if ctrl_paths:
        ctrl_vecs.append(embed_paths(ctrl_paths, model, transform, device, batch_size=8))
    # Add margin crops themselves as unambiguous non-body-text positive controls (first 12)
    margin_ctrl_paths = [Path(r["crop_path"]) for r in crops_rows if r["kind"] == "margin"][:16]
    if margin_ctrl_paths:
        ctrl_vecs.append(embed_paths(margin_ctrl_paths, model, transform, device, batch_size=16))
        for mp in margin_ctrl_paths:
            ctrl_meta.append({"canvas_id": mp.stem.split("_")[0], "label": mp.stem, "ctrl_type": "blank_margin"})

    if ctrl_vecs:
        all_ctrl = np.vstack(ctrl_vecs)
        ctrl_rows = [
            {**meta, "embedding": vec.tolist()}
            for meta, vec in zip(ctrl_meta, all_ctrl)
        ]
        ctrl_out = FEATURES_DIR / ("positive_controls_pilot.parquet" if args.pilot else "positive_controls.parquet")
        pl.DataFrame(ctrl_rows).write_parquet(ctrl_out)
        print(f"Saved {ctrl_out} ({len(ctrl_rows)} positive control samples)")


if __name__ == "__main__":
    main()
