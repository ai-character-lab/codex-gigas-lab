"""Stage 5 (Phase 2A): Local Medieval Latin HTR (Kraken CATMuS or TrOCR MPS backend)."""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import polars as pl
import torch
from PIL import Image
from scipy.signal import find_peaks
from tqdm import tqdm

from codex_lab.config import (
    FOLIOS_PARQUET,
    HTR_DIR,
    IIIF_SOURCES,
    MODELS_CACHE_DIR,
    RAW_LOC_NATIVE_DIR,
    RESULTS_DIR,
    TROCR_MODEL_PRIMARY,
    configure_model_caches,
    ensure_data_dirs,
    get_device,
)
from codex_lab.layout import compute_ink_and_color_masks, detect_parchment_bbox, detect_two_columns

# Abbreviation markers typical of medieval Latin HTR (NFD combining marks, titlo, tilde, etc.)
ABBREV_CHARS = set("̄̃̓ꝑꝓꝕꝗꝙꝝꝯꝰꝛ˙̣̇")
PILOT_HTR_FOLIOS = {
    "f. 2r",    # Genesis (Vulgate OT)
    "f. 52r",   # OT (Vulgate)
    "f. 256r",  # NT Gospel (Vulgate)
    "f. 262v",  # NT Gospel (Vulgate)
    "f. 270r",  # NT Acts (Vetus Latina)
    "f. 271v",  # NT Acts (Vetus Latina)
    "f. 276v",  # NT Revelation (Vetus Latina)
    "f. 282r",  # NT Epistles (Vulgate)
    "f. 290v",  # Exorcisms & Conjurations
    "f. 296r",  # Cosmas Chronicle
    "f. 308r",  # Calendar / Necrology
    "f. 310r",  # Calendar / Hermanus inclusus region
}


def segment_column_lines(
    img_bgr: np.ndarray,
    col_box: tuple[int, int, int, int],
    max_lines: int = 16,
    offset_start: int = 2,
) -> list[np.ndarray]:
    """Slice a detected text column into clean horizontal line strip images (RGB)."""
    cx0, cy0, cx1, cy1 = col_box
    col = img_bgr[cy0:cy1, cx0:cx1]
    if col.size == 0 or col.shape[0] < 80 or col.shape[1] < 80:
        return []

    gray = cv2.cvtColor(col, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 12
    )
    # Small deskew
    best_deg, best_var = 0.0, -1.0
    ch, cw = col.shape[:2]
    small = cv2.resize(ink.astype(np.float32), (max(32, cw // 2), max(32, ch // 2)))
    scx, scy = small.shape[1] / 2.0, small.shape[0] / 2.0
    for deg in np.linspace(-2.0, 2.0, 13):
        M = cv2.getRotationMatrix2D((scx, scy), float(deg), 1.0)
        rot = cv2.warpAffine(small, M, (small.shape[1], small.shape[0]))
        v = float(np.var(rot.mean(axis=1)))
        if v > best_var:
            best_var, best_deg = v, float(deg)

    M_full = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), best_deg, 1.0)
    col_rot = cv2.warpAffine(col, M_full, (cw, ch), borderMode=cv2.BORDER_REPLICATE)
    ink_rot = cv2.warpAffine(ink.astype(np.float32), M_full, (cw, ch))

    row_proj = ink_rot.mean(axis=1)
    row_smooth = cv2.GaussianBlur(row_proj.reshape(-1, 1), (1, 5), 0).ravel()
    if row_smooth.max() < 5.0:
        return []

    # Codex Gigas carries ~100-108 tightly ruled lines per column (~32-38px pitch on 12.3MP native).
    # Use autocorrelation-safe minimum distance (ch // 160) so we never skip every other line!
    peaks, _ = find_peaks(
        row_smooth,
        distance=max(10, ch // 160),
        prominence=max(3.0, 0.12 * float(row_smooth.max())),
    )
    if len(peaks) < 3:
        return []

    # Robust line pitch from tightest half of peak gaps (prevents paragraph breaks from inflating pitch)
    gaps = np.diff(peaks)
    pitch = float(np.percentile(gaps, 45))
    half_h = max(10, int(round(0.49 * pitch)))
    selected = peaks[offset_start : offset_start + max_lines]

    strips: list[np.ndarray] = []
    for py in selected:
        y0 = max(0, int(py) - half_h)
        y1 = min(ch, int(py) + half_h)
        if y1 - y0 < 10:
            continue
        strip_rgb = cv2.cvtColor(col_rot[y0:y1, :], cv2.COLOR_BGR2RGB)
        strips.append(strip_rgb)
    return strips


def count_abbreviation_markers(text: str) -> float:
    """Count medieval Latin abbreviation symbols/combining marks per 100 characters."""
    if not text:
        return 0.0
    nfd = unicodedata.normalize("NFD", text)
    hits = sum(1 for ch in nfd if ch in ABBREV_CHARS or unicodedata.category(ch) == "Mn")
    return 100.0 * hits / max(len(text), 1)


def normalize_latin(text: str) -> str:
    """Lightly normalize medieval Latin orthography for Vulgate fuzzy alignment."""
    s = unicodedata.normalize("NFKD", text)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.lower()
    # Classic medieval Latin equivalences: u/v, i/j, ae/oe -> e, long-s -> s
    s = s.replace("ſ", "s").replace("v", "u").replace("j", "i")
    s = s.replace("æ", "e").replace("œ", "e").replace("ae", "e").replace("oe", "e")
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_trocr_backend(model_id: str, device: str):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    processor = TrOCRProcessor.from_pretrained(model_id)
    model = VisionEncoderDecoderModel.from_pretrained(model_id)
    model.to(device)
    model.eval()
    return processor, model


@torch.inference_mode()
def transcribe_lines_trocr(
    strips: list[np.ndarray],
    processor,
    model,
    device: str,
    batch_size: int = 8,
) -> tuple[list[str], list[float]]:
    texts: list[str] = []
    confs: list[float] = []
    for start in range(0, len(strips), batch_size):
        batch = [Image.fromarray(s) for s in strips[start : start + batch_size]]
        inputs = processor(images=batch, return_tensors="pt").pixel_values.to(device)
        gen = model.generate(
            inputs,
            max_new_tokens=96,
            return_dict_in_generate=True,
            output_scores=True,
        )
        decoded = processor.batch_decode(gen.sequences, skip_special_tokens=True)
        texts.extend(decoded)

        # Estimate mean token log-prob confidence per line
        if gen.scores:
            step_probs = [torch.softmax(sc.float(), dim=-1).max(dim=-1).values for sc in gen.scores]
            stacked = torch.stack(step_probs, dim=1)  # (B, T)
            for b_idx in range(stacked.shape[0]):
                confs.append(float(stacked[b_idx].mean().cpu()))
        else:
            confs.extend([float("nan")] * len(decoded))
    return texts, confs


def select_target_folios(folios_df: pl.DataFrame, mode: str, pilot: bool) -> pl.DataFrame:
    if pilot:
        return folios_df.filter(pl.col("label").str.to_lowercase().is_in({s.lower() for s in PILOT_HTR_FOLIOS})).sort("canvas_idx")
    if mode == "all":
        return folios_df.filter(pl.col("is_text_folio") & (~pl.col("is_illustration"))).sort("canvas_idx")

    # Targeted high-value set (~90-100 folios):
    # 1. Stratified sample across OT, Josephus, Isidore, Medical, Gospels, Epistles, Cosmas
    # 2. Dense coverage of Vetus Latina Acts (269v-273r) & Revelation (276r-277v)
    # 3. All Exorcisms/Charms (290v-291v) & Calendar/Necrology (305r-312v)
    # 4. Top 25 biometric outlier folios flagged by Phase 1
    chosen: set[str] = set()

    def _add_every(sec: str, step: int, cap: int = 20) -> None:
        sub = folios_df.filter((pl.col("section") == sec) & pl.col("is_text_folio") & (~pl.col("is_illustration"))).sort("canvas_idx")
        for i, cid in enumerate(sub["canvas_id"].to_list()):
            if i % step == 0 and len([x for x in chosen]) < 300:
                chosen.add(cid)
            if i // step >= cap - 1:
                break

    _add_every("old_testament", 28, 8)
    _add_every("josephus_antiquities", 30, 3)
    _add_every("josephus_war", 25, 1)
    _add_every("isidore_etymologiae", 20, 4)
    _add_every("medical_texts", 12, 2)
    _add_every("new_testament_vulgate", 5, 10)
    _add_every("new_testament_vetus_latina", 1, 14)  # ALL VL Acts + Revelation pages
    _add_every("penitential", 4, 2)
    _add_every("exorcisms_charms", 1, 3)             # ALL exorcisms/charms
    _add_every("cosmas_chronicle", 6, 3)
    _add_every("calendar_necrology", 4, 4)

    # Pull Phase-1 top 15 biometric outliers if available
    scores_path = RESULTS_DIR / "folio_scores.parquet"
    if scores_path.exists():
        sc_df = pl.read_parquet(scores_path)
        outliers = (
            sc_df.filter(pl.col("anomaly_score").is_not_null())
            .sort("anomaly_score", descending=True)["canvas_id"]
            .head(15)
            .to_list()
        )
        chosen.update(outliers)

    return folios_df.filter(pl.col("canvas_id").is_in(chosen)).sort("canvas_idx")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["loc", "kb"], default="loc")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--mode", choices=["targeted", "all"], default="targeted")
    p.add_argument("--max-lines-per-col", type=int, default=14)
    p.add_argument("--model", default=TROCR_MODEL_PRIMARY)
    args = p.parse_args()

    # Set HF_HOME cleanly before first transformers import inside load_trocr_backend
    raw_hf = str(MODELS_CACHE_DIR.parent / "hf")
    import os as _os
    _os.environ.setdefault("HF_HOME", raw_hf)
    _os.environ.setdefault("HUGGINGFACE_HUB_CACHE", f"{raw_hf}/hub")
    configure_model_caches()
    ensure_data_dirs()
    device = get_device()
    profile = IIIF_SOURCES[args.source]

    folios_df = pl.read_parquet(FOLIOS_PARQUET)
    target_df = select_target_folios(folios_df, mode=args.mode, pilot=args.pilot)
    print(f"Phase 2 HTR: {len(target_df)} folios | backend=TrOCR ({args.model}) | device={device}")

    processor, model = load_trocr_backend(args.model, device)

    out_path = HTR_DIR / ("transcriptions_pilot.parquet" if args.pilot else "transcriptions.parquet")
    # Support resuming existing transcriptions
    done_ids: set[str] = set()
    existing_rows: list[dict] = []
    if out_path.exists() and not args.pilot:
        old_df = pl.read_parquet(out_path)
        existing_rows = old_df.to_dicts()
        done_ids = {r["canvas_id"] for r in existing_rows}
        print(f"Resuming: {len(done_ids)} folios already transcribed.")

    new_rows: list[dict] = []
    for r in tqdm(target_df.to_dicts(), desc="Medieval Latin HTR"):
        cid = r["canvas_id"]
        if cid in done_ids:
            continue
        # Prefer full 12.3 MP native image on loc for sharper HTR line strips
        native_path = RAW_LOC_NATIVE_DIR / f"{cid}.jpg"
        img_path = native_path if (args.source == "loc" and native_path.exists()) else (profile.raw_dir / f"{cid}.jpg")
        if not img_path.exists():
            continue
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        pbox = detect_parchment_bbox(img_bgr)
        ink_mask, _ = compute_ink_and_color_masks(img_bgr)
        left_col, right_col, _ = detect_two_columns(ink_mask, pbox)

        strips: list[np.ndarray] = []
        if left_col:
            strips.extend(segment_column_lines(img_bgr, left_col, max_lines=args.max_lines_per_col, offset_start=3))
        if right_col:
            strips.extend(segment_column_lines(img_bgr, right_col, max_lines=args.max_lines_per_col, offset_start=3))

        if not strips:
            continue

        lines, confs = transcribe_lines_trocr(strips, processor, model, device, batch_size=8)
        raw_text = "\n".join(lines)
        norm_text = normalize_latin(raw_text)
        abbrev_density = count_abbreviation_markers(raw_text)
        mean_conf = float(np.nanmean(confs)) if confs else float("nan")
        n_words = len(norm_text.split())

        new_rows.append(
            {
                "canvas_idx": r["canvas_idx"],
                "canvas_id": cid,
                "label": r["label"],
                "folio_num": r["folio_num"],
                "side": r["side"],
                "folio_sort": r["folio_sort"],
                "section": r["section"],
                "bible_tradition": r["bible_tradition"],
                "n_lines_htr": len(lines),
                "n_words_norm": n_words,
                "htr_confidence": mean_conf,
                "abbrev_density_per_100": abbrev_density,
                "raw_text": raw_text,
                "norm_text": norm_text,
                "model_id": args.model,
            }
        )

        # Checkpoint every 15 folios on full runs
        if not args.pilot and len(new_rows) % 15 == 0:
            pl.DataFrame(existing_rows + new_rows).sort("canvas_idx").write_parquet(out_path)

    all_rows = existing_rows + new_rows
    if all_rows:
        out_df = pl.DataFrame(all_rows).sort("canvas_idx")
        out_df.write_parquet(out_path)
        print(f"Saved {out_path} ({len(out_df)} folios transcribed)")
        print("\nSample transcription snippets:")
        for row in out_df.head(3).to_dicts():
            snip = row["raw_text"].replace("\n", " / ")[:140]
            print(f"  {row['label']} ({row['section']}, conf={row['htr_confidence']:.2f}, abbr={row['abbrev_density_per_100']:.2f}): {snip}")


if __name__ == "__main__":
    main()
