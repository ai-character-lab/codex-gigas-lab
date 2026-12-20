# Codex Gigas Forensic Lab — Developer & Agent Guide

Local-first computational paleography and medieval Latin HTR lab for the *Codex Gigas* (National Library of Sweden, MS A 148).

## Storage & Environment Rules
- **Dataset location:** Set `CODEX_DATA_ROOT` to an external drive or dedicated directory (~3.4 GB for all 629 uniform `pct:50` scans, selective `pct:100` HTR scans, crops, embeddings, and model caches). Defaults to `./data`.
- **Python version:** Pin `uv` to Python 3.13 (`>=3.13,<3.14`).
- **Required env vars** for scripts using `transformers` / `timm` / `scripts/`:
  ```bash
  export PYTHONPATH=src
  export CODEX_DATA_ROOT="./data"
  export UV_CACHE_DIR="$CODEX_DATA_ROOT/cache/uv"
  export HF_HOME="$CODEX_DATA_ROOT/cache/hf"
  export HUGGINGFACE_HUB_CACHE="$CODEX_DATA_ROOT/cache/hf/hub"
  export TORCH_HOME="$CODEX_DATA_ROOT/cache/torch"
  ```
  (Set `HF_HOME` *before* importing `transformers` so cached weights are reused without re-downloading.)

## Standard Commands
```bash
# Tests (synthetic metrology, layout clamping, section map, confounder math, hardening)
PYTHONPATH=src uv run pytest tests/ -v

# Phase 1 pipeline (uniform pct:50 -> zero mixed-resolution blur bias)
PYTHONPATH=src uv run python scripts/01_build_manifest.py
PYTHONPATH=src uv run python scripts/02_fetch_iiif.py        # add --pilot or --source kb
PYTHONPATH=src uv run python scripts/03_parchment_and_layout.py
PYTHONPATH=src uv run python scripts/04_stroke_metrology.py
PYTHONPATH=src uv run python scripts/05_vision_embeddings.py
PYTHONPATH=src uv run python scripts/06_forensic_analysis.py

# Phase 2 HTR (requires pct:100 native scans for sharp single-line reading)
PYTHONPATH=src uv run python scripts/08_latin_htr.py --mode targeted --max-lines-per-col 8
PYTHONPATH=src uv run python scripts/09_textual_error_dna.py

# Scientific hardening (binding-curvature test + 3-mode external scribe calibration)
PYTHONPATH=src uv run python scripts/10_hardening_audit.py

# Static atlas & interactive web showcase export
PYTHONPATH=src uv run python scripts/07_build_atlas.py
PYTHONPATH=src uv run python scripts/11_export_web_showcase.py --out docs
```

## Known Pitfalls (Do Not Re-Introduce)
1. **LoC IIIF edge stalls:** Use canonical `pct:50` / `pct:100` pyramid scales (never `/full/1600,/`) and keep `httpx.Limits(max_keepalive_connections=0)` + `Connection: close`.
2. **National Library of Sweden (`--source kb`):** `iiif.manuscripta.se` had an expired Let's Encrypt cert in December 2026. Never disable TLS verification.
3. **Discrete EDT stroke width:** Formula is `2.0 * radii - 1.0`, not `2.0 * radii`.
4. **TrOCR line crops:** *Codex Gigas* columns carry ~100–108 tightly ruled lines; use `find_peaks(..., distance=ch // 160)` and `half_h = 0.49 * pitch` on `pct:100` native scans.
5. **Off-the-shelf HTR bias:** `medieval-data/trocr-medieval-latin-caroline` carries a strong grammar-treatise prior. Install Kraken + `catmus-medieval.mlmodel` in a separate isolated venv if benchmarking it.
6. **Hardening visual QA:** Avoid Sauvola binarization when comparing manuscripts with different inks or DPI scaling; use full-bleed background-divided percentile-normalized grayscale.
