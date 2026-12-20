"""Stage 6 (Phase 2B): Align HTR Latin transcriptions against Clementine Vulgate ('Error DNA')."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import httpx
import numpy as np
import polars as pl
from rapidfuzz import fuzz
from scipy.stats import mannwhitneyu, spearmanr

from codex_lab.config import HTR_DIR, REF_TEXTS_DIR, RESULTS_DIR, USER_AGENT, ensure_data_dirs
from codex_lab.sections import book_for_folio_sort

# Public-domain Clementine Vulgate JSON from scrollmapper/bible_databases
VULGATE_URLS = [
    "https://raw.githubusercontent.com/scrollmapper/bible_databases/master/formats/json/VulgClementine.json",
    "https://raw.githubusercontent.com/scrollmapper/bible_databases/master/sources/en/VulgClementine/VulgClementine.json",
    "https://api.getbible.net/v2/vulgate.json",
]

OT_BOOKS = {
    "Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua", "Judges", "Ruth",
    "1 Samuel", "2 Samuel", "I Samuel", "II Samuel", "1 Kings", "2 Kings", "I Kings", "II Kings",
    "1 Chronicles", "2 Chronicles", "Ezra", "Nehemiah", "Tobit", "Judith", "Esther", "Job",
    "Psalms", "Proverbs", "Ecclesiastes", "Song of Solomon", "Wisdom", "Sirach", "Isaiah",
    "Jeremiah", "Lamentations", "Baruch", "Ezekiel", "Daniel", "Hosea", "Joel", "Amos",
    "Obadiah", "Jonah", "Micah", "Nahum", "Habakkuk", "Zephaniah", "Haggai", "Zechariah",
    "Malachi", "1 Maccabees", "2 Maccabees", "I Kings", "II Kings", "III Kings", "IV Kings",
    "1 Esdras", "2 Esdras", "I Paralipomenon", "II Paralipomenon", "Ecclesiasticus",
    "Canticum Canticorum", "Osee", "Ioe", "Michaeas", "Sophonias", "Aggaeus",
}
GOSPEL_BOOKS = {"Matthew", "Mark", "Luke", "John", "Matthaeus", "Marcus", "Lucas", "Ioannes"}
ACTS_BOOKS = {"Acts", "Actus Apostolorum"}
REV_BOOKS = {"Revelation", "Revelation of John", "Apocalypsis"}
CATHOLIC_BOOKS = {"James", "1 Peter", "2 Peter", "1 John", "2 John", "3 John", "Jude", "Iacobus", "I Petrus", "II Petrus", "I Ioannes", "II Ioannes", "III Ioannes", "Iudas"}
PAULINE_BOOKS = {
    "Romans", "1 Corinthians", "2 Corinthians", "Galatians", "Ephesians", "Philippians",
    "Colossians", "1 Thessalonians", "2 Thessalonians", "1 Timothy", "2 Timothy", "Titus",
    "Philemon", "Hebrews",
}


def norm_latin(text: str) -> str:
    s = unicodedata.normalize("NFKD", text)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.lower().replace("ſ", "s").replace("v", "u").replace("j", "i")
    s = s.replace("æ", "e").replace("œ", "e").replace("ae", "e").replace("oe", "e")
    s = re.sub(r"[^a-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def fetch_or_load_vulgate() -> dict[str, str]:
    """Download public-domain Clementine Vulgate JSON and group normalized text by book bucket."""
    vul_dir = REF_TEXTS_DIR / "vulgate"
    vul_dir.mkdir(parents=True, exist_ok=True)
    cache_json = vul_dir / "vulgate_raw.json"

    if not cache_json.exists():
        headers = {"User-Agent": USER_AGENT}
        for url in VULGATE_URLS:
            try:
                with httpx.Client(timeout=45.0, follow_redirects=True, headers=headers) as client:
                    r = client.get(url)
                    if r.status_code == 200 and len(r.content) > 500_000:
                        cache_json.write_bytes(r.content)
                        print(f"Downloaded Vulgate from {url} ({len(r.content):,} bytes)")
                        break
            except Exception as exc:
                print(f"Vulgate source failed ({url}): {exc}")

    if not cache_json.exists():
        raise RuntimeError("Could not download Clementine Vulgate JSON from any configured mirror.")

    raw = json.loads(cache_json.read_text(encoding="utf-8"))
    buckets: dict[str, list[str]] = {
        "old_testament": [],
        "gospels": [],
        "acts": [],
        "catholic_epistles": [],
        "revelation": [],
        "pauline_epistles": [],
    }

    def _route(book_name: str, text: str) -> None:
        bn = book_name.strip()
        if bn in GOSPEL_BOOKS or any(k in bn.lower() for k in ("matth", "mark", "marc", "luke", "luc", "john", "ioan")) and not any(x in bn for x in ("1 ", "2 ", "3 ", "I ", "II ", "III ", "Rev", "Apoc")):
            buckets["gospels"].append(text)
        elif bn in ACTS_BOOKS or bn.lower().startswith("act"):
            buckets["acts"].append(text)
        elif bn in REV_BOOKS or "apoc" in bn.lower() or "revel" in bn.lower():
            buckets["revelation"].append(text)
        elif bn in CATHOLIC_BOOKS:
            buckets["catholic_epistles"].append(text)
        elif bn in PAULINE_BOOKS:
            buckets["pauline_epistles"].append(text)
        else:
            buckets["old_testament"].append(text)

    if isinstance(raw, dict) and "books" in raw and isinstance(raw["books"], list):
        # getbible v2 or scrollmapper v2 format
        for book in raw["books"]:
            bname = book.get("name", "")
            verses = []
            for ch in book.get("chapters", []):
                for v in ch.get("verses", []):
                    verses.append(str(v.get("text", "")))
            if verses:
                _route(bname, norm_latin(" ".join(verses)))
    elif isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict):
                bname = str(entry.get("name", entry.get("book", "")))
                txt = str(entry.get("text", ""))
                if not txt and "chapters" in entry:
                    parts = []
                    for ch in entry["chapters"]:
                        if isinstance(ch, list):
                            parts.extend(str(x) for x in ch)
                        elif isinstance(ch, dict):
                            parts.extend(str(v.get("text", "")) for v in ch.get("verses", []))
                    txt = " ".join(parts)
                if txt:
                    _route(bname, norm_latin(txt))

    return {k: " ".join(v) for k, v in buckets.items() if v}


def best_vulgate_window_match(
    query: str,
    ref_corpus: str,
    raw_text: str = "",
    chunk_words: int = 60,
) -> tuple[float, float, str]:
    """Locate the exact Vulgate passage via character 4-gram seeding + per-line rapidfuzz alignment."""
    lines = [norm_latin(l) for l in raw_text.split("\n") if len(norm_latin(l)) >= 18] if raw_text else []
    if not lines:
        q_words = query.split()
        lines = [" ".join(q_words[i : i + 10]) for i in range(0, len(q_words), 10) if len(q_words[i : i + 10]) >= 5]
    if not lines or len(ref_corpus) < 50:
        return float("nan"), float("nan"), ""

    # Build character 4-gram set (robust to single-char HTR slips & medieval spelling shifts)
    q_grams: set[str] = set()
    for l in lines:
        for i in range(max(0, len(l) - 4)):
            g = l[i : i + 4]
            if " " not in g:
                q_grams.add(g)

    ref_words = ref_corpus.split()
    step = 25
    scores_idx: list[tuple[int, int, str]] = []
    for start in range(0, max(1, len(ref_words) - chunk_words), step):
        blk = " ".join(ref_words[start : start + chunk_words])
        hits = sum(1 for g in q_grams if g in blk)
        if hits >= 5:
            scores_idx.append((hits, start, blk))

    scores_idx.sort(reverse=True)
    candidates = scores_idx[:10]
    if not candidates:
        candidates = [
            (0, s, " ".join(ref_words[s : s + chunk_words]))
            for s in range(0, max(1, len(ref_words) - chunk_words), max(1, len(ref_words) // 8))
        ][:8]

    best_sim = 0.0
    best_tok_set = 0.0
    best_snip = ""
    for _, _, ref_win in candidates:
        line_sims = [float(fuzz.partial_ratio(l, ref_win)) for l in lines]
        line_ts = [float(fuzz.token_set_ratio(l, ref_win)) for l in lines]
        top_k = min(3, len(line_sims))
        sim = float(np.mean(sorted(line_sims, reverse=True)[:top_k]))
        ts = float(np.mean(sorted(line_ts, reverse=True)[:top_k]))
        if (0.75 * sim + 0.25 * ts) > (0.75 * best_sim + 0.25 * best_tok_set):
            best_sim = sim
            best_tok_set = ts
            best_snip = ref_win[:180]

    return best_sim, best_tok_set, best_snip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()

    ensure_data_dirs()
    suf = "_pilot" if args.pilot else ""
    htr_path = HTR_DIR / f"transcriptions{suf}.parquet"
    htr_df = pl.read_parquet(htr_path)

    buckets = fetch_or_load_vulgate()
    print("Vulgate reference buckets (words):", {k: len(v.split()) for k, v in buckets.items()})

    # Build combined NT reference for auto-detecting book mismatch around approximate boundaries
    out_rows: list[dict] = []
    for r in htr_df.to_dicts():
        b_hint = book_for_folio_sort(float(r["folio_sort"]))
        norm_txt = str(r.get("norm_text", ""))
        sim = float("nan")
        tok_set = float("nan")
        best_bucket = b_hint
        snip = ""

        raw_txt = str(r.get("raw_text", ""))
        if b_hint in buckets and len(norm_txt.split()) >= 8:
            sim, tok_set, snip = best_vulgate_window_match(norm_txt, buckets[b_hint], raw_text=raw_txt)
        elif b_hint == "non_biblical":
            # Also check accidental alignment against Gospels as a negative reference baseline
            if "gospels" in buckets and len(norm_txt.split()) >= 8:
                sim, tok_set, snip = best_vulgate_window_match(norm_txt, buckets["gospels"], raw_text=raw_txt)
            best_bucket = "non_biblical_control"

        divergence = (100.0 - sim) if np.isfinite(sim) else float("nan")
        out_rows.append(
            {
                "canvas_idx": r["canvas_idx"],
                "canvas_id": r["canvas_id"],
                "label": r["label"],
                "folio_sort": r["folio_sort"],
                "section": r["section"],
                "bible_tradition": r["bible_tradition"],
                "ref_bucket": best_bucket,
                "htr_confidence": r["htr_confidence"],
                "abbrev_density_per_100": r["abbrev_density_per_100"],
                "n_words_norm": r["n_words_norm"],
                "vulgate_similarity": sim,
                "vulgate_token_set": tok_set,
                "vulgate_divergence": divergence,
                "sample_htr_snip": norm_txt[:160],
                "matched_vulgate_snip": snip,
            }
        )

    dna_df = pl.DataFrame(out_rows).sort("canvas_idx")
    dna_out = RESULTS_DIR / f"textual_dna{suf}.parquet"
    dna_df.write_parquet(dna_out)

    # Test Vetus Latina vs Vulgate divergence benchmark
    vul_vals = dna_df.filter((pl.col("bible_tradition") == "vulgate") & pl.col("vulgate_divergence").is_not_null())["vulgate_divergence"].to_numpy()
    vl_vals = dna_df.filter((pl.col("bible_tradition") == "vetus_latina") & pl.col("vulgate_divergence").is_not_null())["vulgate_divergence"].to_numpy()
    vl_test = {}
    if len(vul_vals) >= 2 and len(vl_vals) >= 2:
        stat, pval = mannwhitneyu(vl_vals, vul_vals, alternative="greater")
        vl_test = {
            "n_vulgate": int(len(vul_vals)),
            "n_vetus_latina": int(len(vl_vals)),
            "median_vulgate_divergence": round(float(np.median(vul_vals)), 2),
            "median_vetus_latina_divergence": round(float(np.median(vl_vals)), 2),
            "delta_points": round(float(np.median(vl_vals) - np.median(vul_vals)), 2),
            "p_value_one_sided": float(pval),
        }

    # Cross-correlate Phase 2 metrics with Phase 1 biometric scores
    corrs = {}
    scores_path = RESULTS_DIR / f"folio_scores{suf}.parquet"
    if scores_path.exists():
        sc = pl.read_parquet(scores_path).select(
            "canvas_id", "micro_tremor_index", "stroke_width_med_px",
            "line_pitch_mean_px", "darkening_z", "anomaly_score",
        )
        merged = dna_df.join(sc, on="canvas_id", how="inner")
        for p2_col in ("abbrev_density_per_100", "htr_confidence", "vulgate_divergence"):
            for p1_col in ("micro_tremor_index", "stroke_width_med_px", "line_pitch_mean_px", "darkening_z", "anomaly_score"):
                sub = merged.select(p2_col, p1_col).drop_nulls()
                if len(sub) >= 6:
                    rho, pval = spearmanr(sub[p2_col].to_numpy(), sub[p1_col].to_numpy())
                    corrs[f"{p2_col}__vs__{p1_col}"] = {
                        "spearman_rho": round(float(rho), 3),
                        "p_value": float(pval),
                        "n": int(len(sub)),
                    }

    summary = {
        "n_transcribed": int(len(dna_df)),
        "vetus_latina_vs_vulgate": vl_test,
        "cross_phase_correlations": corrs,
        "mean_htr_confidence": round(float(dna_df["htr_confidence"].drop_nulls().mean()), 4),
        "mean_abbrev_density": round(float(dna_df["abbrev_density_per_100"].drop_nulls().mean()), 4),
    }
    sum_out = RESULTS_DIR / f"textual_summary{suf}.json"
    sum_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved {dna_out} and {sum_out}")
    print("Vetus Latina vs Vulgate divergence:", vl_test)
    print(
        dna_df.select("label", "bible_tradition", "ref_bucket", "htr_confidence", "abbrev_density_per_100", "vulgate_similarity", "vulgate_divergence").head(15)
    )


if __name__ == "__main__":
    main()
