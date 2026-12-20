# Codex Gigas Forensic Lab

Local-first computational paleography and medieval Latin HTR audit across all **629 digitized canvases** of the 13th-century *Codex Gigas* (National Library of Sweden, MS A 148), run on an Apple M4 Mac mini (16 GB) at **£0 API cost**.

**Interactive essay (zero dependencies, runs in any browser):**
https://ai-character-lab.github.io/codex-gigas-lab/

## What held up

- **Darkened Devil spread (`f. 286v–291v`):** Popular guides claim the Devil portrait darkened from display light exposure. Measuring median CIELAB parchment lightness (`L*`) with ink and pigments masked out shows an entire 11-folio hinge written on deliberately brown-stained parchment (Penitential, Heavenly City `L* = 46.7`, Devil `L* = 48.2`, Exorcisms). The opening alphabets leaf (`f. 1v`) is the third darkest page in the codex.
- **One scribe, four writing campaigns (`n = 572` paired folios):** Across 230 pure body-text folios, the largest anomaly is only `+0.95 sd`. Nib slant shifts by roughly `5°` in tight lockstep across both columns at major book boundaries (Old Testament, Josephus/Isidore/Medical, New Testament, Epistles/Cosmas/Calendar). Intra-page `(Right - Left)` asymmetry shows no binding-curvature gradient (`rho = -0.048`, `p = 0.257`), and slant drift survives skew adjustment (`rho = +0.276`, `p = 3.8e-11`).
- **Missing-leaf proximity:** Folios next to documented excisions show much higher structural anomaly scores than interior leaves (`p = 3.60e-7`).
- **Single-line medieval Latin HTR (`66` native `pct:100` folios):** Slicing tightly ruled single lines locked onto Clementine Vulgate verses using character 4-gram seeding (`f. 256r` Matthew 14:5–6 at `76.9%` pilot similarity, `f. 52r` Daniel at `75.9%`, `f. 265v` Luke 20:43–44 at `66.3%`).

## Three AI traps caught along the way

1. **Lighting confounder (`0.538 -> 0.003`):** Recto/verso studio lighting and hair/flesh parchment variance drove over half of the correlation on DINOv2 PC1. Ridge residualization wiped it to zero before clustering.
2. **Preprocessing shortcut (`0.993* -> 0.853`):** When calibrating against three contemporaneous Latin Bibles from e-codices (Engelberg Cod. 3, St. Gallen Cod. Sang. 76, Cod. Bodmer 28), Sauvola binarization (`k = 0.22`) inflated 5-fold CV `ROC-AUC` to `0.993` by erasing faint sepia strokes and leaving white borders on scaled crops. Visual inspection caught it; switching to full-bleed background-divided percentile-normalized grayscale gave an honest `AUC = 0.853`.
3. **Domain-prior washout (`p = 0.018 -> p = 0.930`):** A 12-folio pilot showed significant *Vetus Latina* divergence from the Vulgate, then washed out across all 66 ornate folios because `medieval-data/trocr-medieval-latin-caroline` carries a strong Carolingian grammar-treatise prior. Both numbers are reported openly.

## Reproducing locally

Large manuscript scans, crops, embeddings, and Hugging Face weights (~3.4 GB) are excluded from Git. Set `CODEX_DATA_ROOT` to an external drive or working folder first.

```bash
export PYTHONPATH=src
export CODEX_DATA_ROOT="./data"
export UV_CACHE_DIR="$CODEX_DATA_ROOT/cache/uv"
export HF_HOME="$CODEX_DATA_ROOT/cache/hf"
export HUGGINGFACE_HUB_CACHE="$CODEX_DATA_ROOT/cache/hf/hub"
export TORCH_HOME="$CODEX_DATA_ROOT/cache/torch"

uv sync --python 3.13
PYTHONPATH=src uv run pytest tests/ -v

# Phase 1: uniform pct:50 sweep across all 629 canvases
PYTHONPATH=src uv run python scripts/01_build_manifest.py
PYTHONPATH=src uv run python scripts/02_fetch_iiif.py
PYTHONPATH=src uv run python scripts/03_parchment_and_layout.py
PYTHONPATH=src uv run python scripts/04_stroke_metrology.py
PYTHONPATH=src uv run python scripts/05_vision_embeddings.py
PYTHONPATH=src uv run python scripts/06_forensic_analysis.py

# Phase 2: targeted native pct:100 HTR + Vulgate 4-gram alignment
PYTHONPATH=src uv run python scripts/08_latin_htr.py --mode targeted --max-lines-per-col 8
PYTHONPATH=src uv run python scripts/09_textual_error_dna.py

# Hardening pass: binding-curvature stress test + 3-mode external calibration
PYTHONPATH=src uv run python scripts/10_hardening_audit.py

# Rebuild static interactive essay assets in ./docs
PYTHONPATH=src uv run python scripts/11_export_web_showcase.py --out docs
```

See [AGENTS.md](AGENTS.md) for IIIF rate-limit notes, discrete EDT math, and known pitfalls.

## Licensing and image credits

- **Code, analysis, and static web essay:** MIT License (`LICENSE`). Copyright (c) 2026 `ai-character-lab`.
- **Codex Gigas manuscript imagery (`CC BY 4.0`):** National Library of Sweden, MS A 148, via Library of Congress World Digital Library IIIF. License: https://creativecommons.org/licenses/by/4.0/
- **Control Bible comparison crops (`CC BY-NC 4.0`, non-commercial research use):** e-codices, Virtual Manuscript Library of Switzerland (https://creativecommons.org/licenses/by-nc/4.0/):
  - Engelberg, Stiftsbibliothek, Cod. 3: https://www.e-codices.unifr.ch/en/list/one/bke/0003
  - St. Gallen, Stiftsbibliothek, Cod. Sang. 76: https://www.e-codices.unifr.ch/en/list/one/csg/0076
  - Cologny, Fondation Martin Bodmer, Cod. Bodmer 28: https://www.e-codices.unifr.ch/en/list/one/fmb/cb-0028

Note: `docs/assets/` contains downsampled research comparison crops from the CC BY-NC 4.0 control manuscripts for non-commercial scholarly illustration only. Do not use those crops in commercial or paid advertising material.
