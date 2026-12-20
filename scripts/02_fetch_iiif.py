"""Stage 2: Polite, resumable IIIF fetcher + local native 1:1 crop slicer & layout detector."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

import cv2
import httpx
import polars as pl
from PIL import Image, ImageDraw
from tqdm import tqdm

from codex_lab.config import (
    CONTACT_SHEETS_DIR,
    CROP_BOXES_PARQUET,
    CROP_SIZE_PX,
    CROPS_DIR,
    FOLIOS_PARQUET,
    IIIF_SOURCES,
    MAX_CONCURRENCY,
    RAW_LOC_NATIVE_DIR,
    USER_AGENT,
    ensure_data_dirs,
)
from codex_lab.layout import analyze_page_layout, scale_box_to_native
from codex_lab.theme import PALETTE


async def download_with_retry(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    dest: Path,
    retries: int = 3,
) -> tuple[bool, int, str]:
    """Download URL to dest atomically with exponential backoff."""
    if dest.exists() and dest.stat().st_size > 10_000:
        return True, 200, "cached"

    dest.parent.mkdir(parents=True, exist_ok=True)
    async with sem:
        for attempt in range(retries):
            try:
                resp = await client.get(url)
                if resp.status_code == 200 and len(resp.content) > 10_000:
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_bytes(resp.content)
                    tmp.replace(dest)
                    return True, 200, hashlib.sha256(resp.content).hexdigest()[:16]
                if resp.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(1.5 * (2**attempt))
                    continue
                return False, resp.status_code, f"http_{resp.status_code}"
            except Exception as exc:
                if attempt == retries - 1:
                    return False, 0, f"err_{type(exc).__name__}"
                await asyncio.sleep(1.2 * (2**attempt))
    return False, 0, "exhausted"


def render_crop_qa_sheet(
    selected_rows: list[dict],
    crop_rows: list[dict],
    raw_dir: Path,
    out_path: Path,
    max_pages: int = 8,
) -> None:
    """Create a visual QA contact sheet showing detected boxes + extracted native text/margin crops."""
    by_canvas: dict[str, list[dict]] = {}
    for cr in crop_rows:
        by_canvas.setdefault(cr["canvas_id"], []).append(cr)

    preferred_labels = {
        "f. 2r", "f. 52r", "f. 125r", "f. 210r",
        "f. 256r", "f. 270r", "f. 290v", "f. 308r",
    }
    chosen = [r for r in selected_rows if r["label"].lower() in preferred_labels]
    if len(chosen) < max_pages:
        extras = [r for r in selected_rows if r["is_text_folio"] and not r["is_illustration"] and r not in chosen]
        chosen.extend(extras[: max_pages - len(chosen)])
    chosen = chosen[:max_pages]

    if not chosen:
        return

    tile_w, tile_h = 260, 405
    crop_px = 128
    row_h = tile_h + 24
    sheet_w = tile_w + 4 * (crop_px + 6) + 2 * (crop_px + 6) + 40
    sheet_h = 70 + len(chosen) * row_h

    sheet = Image.new("RGB", (sheet_w, sheet_h), PALETTE["parchment"])
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (20, 18),
        "CODEX GIGAS — AUTOMATED CROP QA AUDIT (Green=Body Text | Gold=Blank Margin)",
        fill=PALETTE["ink"],
    )

    for idx, row in enumerate(chosen):
        cid = row["canvas_id"]
        y_top = 56 + idx * row_h
        img_path = raw_dir / f"{cid}.jpg"
        if not img_path.exists():
            continue
        im = Image.open(img_path).convert("RGB")
        orig_w, orig_h = im.size
        thumb = im.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        tdraw = ImageDraw.Draw(thumb)

        sx, sy = tile_w / orig_w, tile_h / orig_h
        c_list = by_canvas.get(cid, [])
        for c in c_list:
            col = (46, 160, 90) if c["kind"] == "text" else (210, 150, 30)
            bx0 = int(c["t1_x"] * sx)
            by0 = int(c["t1_y"] * sy)
            bx1 = int((c["t1_x"] + c["t1_w"]) * sx)
            by1 = int((c["t1_y"] + c["t1_h"]) * sy)
            tdraw.rectangle([bx0, by0, bx1, by1], outline=col, width=2)

        sheet.paste(thumb, (16, y_top))
        draw.text((16, y_top + tile_h + 2), f"{row['label']} ({row['section']})", fill=PALETTE["ink"])

        slot_order = ["text_ul", "text_ll", "text_ur", "text_lr", "margin_outer", "margin_bottom"]
        cmap = {c["slot"]: c for c in c_list}
        cx = 16 + tile_w + 18
        for slot in slot_order:
            c = cmap.get(slot)
            if c and Path(c["crop_path"]).exists():
                cim = Image.open(c["crop_path"]).convert("RGB").resize((crop_px, crop_px), Image.Resampling.LANCZOS)
                sheet.paste(cim, (cx, y_top + 40))
                border = (46, 160, 90) if c["kind"] == "text" else (184, 134, 45)
                draw.rectangle([cx, y_top + 40, cx + crop_px, y_top + 40 + crop_px], outline=border, width=2)
                draw.text((cx, y_top + 22), slot, fill=PALETTE["ink"])
                draw.text((cx, y_top + 40 + crop_px + 4), f"ink={c['ink_ratio']:.2f}", fill=PALETTE["umber"])
            cx += crop_px + 6

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)
    print(f"Saved Crop QA sheet: {out_path}")


async def run_fetch(args: argparse.Namespace) -> None:
    ensure_data_dirs()
    profile = IIIF_SOURCES[args.source]
    df = pl.read_parquet(FOLIOS_PARQUET).sort("canvas_idx")

    if args.pilot:
        df = df.filter(pl.col("is_pilot"))
    elif args.only_text:
        df = df.filter(pl.col("is_text_folio"))
    if args.limit > 0:
        df = df.head(args.limit)

    rows = df.to_dicts()
    use_native_flag = args.native and (args.source == "loc")
    dl_dir = RAW_LOC_NATIVE_DIR if use_native_flag else profile.raw_dir
    suffix = "/full/pct:100/0/default.jpg" if use_native_flag else profile.full_page_suffix
    manifest_log = dl_dir / "download_manifest.jsonl"

    print(f"Downloading {len(rows)} pages ({args.source}, {suffix}) -> {dl_dir}")
    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    headers = {"User-Agent": USER_AGENT, "Connection": "close"}
    limits = httpx.Limits(max_keepalive_connections=0, max_connections=MAX_CONCURRENCY * 2)

    ok_count = 0
    fail_rows: list[tuple] = []
    async with httpx.AsyncClient(timeout=18.0, limits=limits, follow_redirects=True, headers=headers) as client:
        async def _fetch_one(r: dict) -> tuple[dict, str, bool, int, str]:
            base = r["loc_iiif_base"] if args.source == "loc" else r["kb_iiif_base"]
            url = f"{base}{suffix}"
            dest = dl_dir / f"{r['canvas_id']}.jpg"
            ok, code, info = await download_with_retry(client, sem, url, dest, retries=3)
            return r, url, ok, code, info

        tasks = [asyncio.create_task(_fetch_one(r)) for r in rows]
        pbar = tqdm(total=len(tasks), desc="IIIF full-page download")
        with manifest_log.open("a", encoding="utf-8") as fh:
            for fut in asyncio.as_completed(tasks):
                r, url, ok, code, info = await fut
                fh.write(json.dumps({"canvas_id": r["canvas_id"], "url": url, "ok": ok, "code": code, "info": info}) + "\n")
                if ok:
                    ok_count += 1
                else:
                    fail_rows.append((r["canvas_id"], r["label"], code, info))
                pbar.update(1)
        pbar.close()

    print(f"Download complete: {ok_count}/{len(rows)} ok, {len(fail_rows)} failed.")
    if fail_rows:
        print("Failures sample:", fail_rows[:10])

    if args.skip_crops:
        return

    # Uniform apples-to-apples crop slicing from the complete working set (pct:50 for loc),
    # eliminating any mixed-resolution blur bias across folios.
    print("Detecting layouts and slicing uniform local crops...")
    crop_rows: list[dict] = []
    remote_crop_meta: list[dict] = []

    for r in tqdm(rows, desc="Layout + local crop slice"):
        cid = r["canvas_id"]
        work_path = profile.raw_dir / f"{cid}.jpg"
        native_path = RAW_LOC_NATIVE_DIR / f"{cid}.jpg"

        if not work_path.exists():
            continue
        work_bgr = cv2.imread(str(work_path))
        if work_bgr is None:
            continue

        if not r["is_text_folio"] or r["is_illustration"]:
            continue

        t1_h, t1_w = work_bgr.shape[:2]
        layout = analyze_page_layout(work_bgr, side=r["side"], tier1_crop_px=256)

        if args.source == "loc" and not use_native_flag:
            nat_w, nat_h = t1_w, t1_h
            src_bgr = work_bgr
            src_tag = "loc_pct50_uniform"
            crop_px_target = 256
        elif args.source == "loc" and use_native_flag and native_path.exists():
            src_bgr = cv2.imread(str(native_path))
            if src_bgr is None:
                continue
            nat_h, nat_w = src_bgr.shape[:2]
            src_tag = "loc_pct100_native"
            crop_px_target = CROP_SIZE_PX
        else:
            src_bgr = None
            nat_w = int(r["kb_width"] or round(t1_w * profile.scale_to_native))
            nat_h = int(r["kb_height"] or round(t1_h * profile.scale_to_native))
            src_tag = "kb_remote"
            crop_px_target = CROP_SIZE_PX

        for c in layout.crops_tier1:
            nx, ny, nw, nh = scale_box_to_native(c, t1_w, t1_h, nat_w, nat_h, crop_px_target)
            crop_path = CROPS_DIR / f"{cid}_{c.slot}.jpg"
            meta = {
                "canvas_idx": r["canvas_idx"],
                "canvas_id": cid,
                "label": r["label"],
                "section": r["section"],
                "slot": c.slot,
                "kind": c.kind,
                "is_two_column": layout.is_two_column,
                "t1_x": c.x,
                "t1_y": c.y,
                "t1_w": c.w,
                "t1_h": c.h,
                "nat_x": nx,
                "nat_y": ny,
                "nat_w": nw,
                "nat_h": nh,
                "ink_ratio": c.ink_ratio,
                "sat_ratio": c.sat_ratio,
                "crop_path": str(crop_path),
                "source": src_tag,
                "ok": False,
                "http_code": 200,
            }
            if src_bgr is not None:
                crop = src_bgr[ny : ny + nh, nx : nx + nw]
                cv2.imwrite(str(crop_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                meta["ok"] = True
                crop_rows.append(meta)
            else:
                meta["url"] = f"{r['kb_iiif_base']}/{nx},{ny},{nw},{nh}/full/0/default.jpg"
                remote_crop_meta.append(meta)

    if remote_crop_meta:
        print(f"Fetching {len(remote_crop_meta)} remote crops (kb mode)...")
        async with httpx.AsyncClient(timeout=20.0, limits=limits, follow_redirects=True, headers=headers) as client:
            async def _fetch_crop(m: dict) -> tuple[dict, bool, int, str]:
                ok, code, info = await download_with_retry(client, sem, m["url"], Path(m["crop_path"]))
                return m, ok, code, info

            tasks = [asyncio.create_task(_fetch_crop(m)) for m in remote_crop_meta]
            for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Remote KB crops"):
                m, ok, code, _ = await fut
                m["ok"] = ok
                m["http_code"] = code
                if ok:
                    crop_rows.append(m)

    if crop_rows:
        out_parquet = (
            CROP_BOXES_PARQUET.with_name("crop_boxes_pilot.parquet")
            if args.pilot
            else CROP_BOXES_PARQUET
        )
        pl.DataFrame(crop_rows).sort(["canvas_idx", "slot"]).write_parquet(out_parquet)
        print(f"Saved {len(crop_rows)} native 1:1 crops & metadata: {out_parquet}")

    qa_name = "crop_qa_pilot.png" if args.pilot else "crop_qa_audit.png"
    render_crop_qa_sheet(rows, crop_rows, profile.raw_dir, CONTACT_SHEETS_DIR / qa_name)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch Codex Gigas IIIF images & slice native 1:1 crops locally")
    p.add_argument("--source", choices=["loc", "kb"], default="loc")
    p.add_argument("--pilot", action="store_true", help="Fetch only the curated pilot canvases")
    p.add_argument("--only-text", action="store_true", help="Skip covers/spine")
    p.add_argument("--limit", type=int, default=0, help="Optional cap on canvas count")
    p.add_argument("--skip-crops", action="store_true")
    p.add_argument("--native", action="store_true", help="Download pct:100 native 12.3 MP (default: uniform fast pct:50)")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run_fetch(parse_args()))
