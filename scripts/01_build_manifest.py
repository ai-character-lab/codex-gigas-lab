"""Stage 1: Build the canonical 629-canvas folio manifest and codicology index."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import polars as pl

from codex_lab.config import (
    FOLIOS_PARQUET,
    KB_IIIF_PREFIX,
    LOC_IIIF_PREFIX,
    MANIFEST_CACHE_PATH,
    MANIFEST_URL,
    USER_AGENT,
    ensure_data_dirs,
)
from codex_lab.sections import classify_folio


def fetch_manifest(force: bool = False) -> dict:
    if MANIFEST_CACHE_PATH.exists() and not force:
        return json.loads(MANIFEST_CACHE_PATH.read_text(encoding="utf-8"))

    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(timeout=30.0, follow_redirects=True, headers=headers) as client:
        resp = client.get(MANIFEST_URL)
        resp.raise_for_status()
        data = resp.json()

    MANIFEST_CACHE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def build_folios_df(manifest: dict) -> pl.DataFrame:
    canvases = manifest["sequences"][0]["canvases"]
    rows: list[dict[str, object]] = []
    for idx, canvas in enumerate(canvases, start=1):
        label = str(canvas.get("label", "")).strip()
        meta = classify_folio(label)
        img_res = canvas.get("images", [{}])[0].get("resource", {})
        kb_svc = img_res.get("service", {}).get("@id", f"{KB_IIIF_PREFIX}/ms-100500_{idx:04d}.tif")
        loc_svc = f"{LOC_IIIF_PREFIX}:{idx:04d}"
        rows.append(
            {
                "canvas_idx": idx,
                "canvas_id": f"{idx:04d}",
                "label": label,
                "kb_width": int(canvas.get("width") or 0),
                "kb_height": int(canvas.get("height") or 0),
                "loc_iiif_base": loc_svc,
                "kb_iiif_base": kb_svc,
                "loc_viewer_url": f"https://www.loc.gov/resource/gdcwdl.wdl_03042/?sp={idx}",
                "kb_viewer_url": f"https://www.manuscripta.se/ms/100500",
                **meta,
            }
        )
    return pl.DataFrame(rows)


def main() -> None:
    force = "--force" in sys.argv
    ensure_data_dirs()
    manifest = fetch_manifest(force=force)
    df = build_folios_df(manifest)
    df.write_parquet(FOLIOS_PARQUET)

    total = len(df)
    text_n = int(df["is_text_folio"].sum())
    pilot_n = int(df["is_pilot"].sum())
    print(f"Saved {FOLIOS_PARQUET} ({total} canvases, {text_n} numbered folios, {pilot_n} pilot)")
    print("\nSection counts:")
    print(
        df.group_by("section")
        .len()
        .sort("len", descending=True)
    )
    print("\nPilot canvases:")
    print(
        df.filter(pl.col("is_pilot"))
        .select("canvas_id", "label", "section", "bible_tradition", "is_illustration")
        .sort("canvas_id")
    )


if __name__ == "__main__":
    main()
