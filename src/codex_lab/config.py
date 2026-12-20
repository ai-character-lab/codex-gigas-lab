"""Centralized configuration, data-root guards, and IIIF source profiles."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DATA_ROOT = Path(os.environ.get("CODEX_DATA_ROOT", "./data")).expanduser()

MANIFEST_DIR = DATA_ROOT / "manifest"
RAW_LOC_DIR = DATA_ROOT / "raw_loc_pct50"
RAW_LOC_NATIVE_DIR = DATA_ROOT / "raw_loc_native"
RAW_KB_DIR = DATA_ROOT / "raw_kb_pct25"
CROPS_DIR = DATA_ROOT / "crops_native"
FEATURES_DIR = DATA_ROOT / "features"
HTR_DIR = DATA_ROOT / "htr"
REF_TEXTS_DIR = DATA_ROOT / "reference_texts"
RESULTS_DIR = DATA_ROOT / "results"
OUTPUTS_DIR = DATA_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
CONTACT_SHEETS_DIR = OUTPUTS_DIR / "contact_sheets"
CACHE_DIR = DATA_ROOT / "cache"
HF_CACHE_DIR = CACHE_DIR / "hf"
TORCH_CACHE_DIR = CACHE_DIR / "torch"
MODELS_CACHE_DIR = CACHE_DIR / "models"

MANIFEST_URL = "https://www.manuscripta.se/iiif/100500/manifest.json"
MANIFEST_CACHE_PATH = MANIFEST_DIR / "manuscripta_100500.json"
FOLIOS_PARQUET = MANIFEST_DIR / "folios.parquet"
CROP_BOXES_PARQUET = MANIFEST_DIR / "crop_boxes.parquet"

LOC_IIIF_PREFIX = (
    "https://tile.loc.gov/image-services/iiif/service:gdc:gdcwdl:wd:l_:03:04:2:wdl_03042"
)
KB_IIIF_PREFIX = "https://iiif.manuscripta.se/iiif/ms-100500"

SEED = 42
MAX_CONCURRENCY = 4
HTTP_TIMEOUT = 30.0
USER_AGENT = "CodexGigasForensicLab/0.1 (computational-paleography-research)"

CROP_SIZE_PX = 512
DINOV2_MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
TROCR_MODEL_PRIMARY = "medieval-data/trocr-medieval-latin-caroline"
TROCR_MODEL_ALT = "LaMOP/TrOCR_Manicule_2026_Latin_Medieval"
CATMUS_ZENODO_URL = (
    "https://zenodo.org/records/15030337/files/catmus-medieval.mlmodel?download=1"
)


@dataclass(frozen=True)
class IIIFSourceProfile:
    name: str
    full_page_suffix: str
    raw_dir: Path
    scale_to_native: float
    default_width: int
    default_height: int


IIIF_SOURCES: dict[str, IIIFSourceProfile] = {
    "loc": IIIFSourceProfile(
        name="loc",
        full_page_suffix="/full/pct:50/0/default.jpg",
        raw_dir=RAW_LOC_DIR,
        scale_to_native=2.0,
        default_width=2807,
        default_height=4387,
    ),
    "kb": IIIFSourceProfile(
        name="kb",
        full_page_suffix="/full/pct:25/0/default.jpg",
        raw_dir=RAW_KB_DIR,
        scale_to_native=4.0,
        default_width=6400,
        default_height=10400,
    ),
}


def ensure_t7_mounted() -> None:
    """Create the configured data root directory (override location with CODEX_DATA_ROOT)."""
    DATA_ROOT.mkdir(parents=True, exist_ok=True)


def configure_model_caches() -> None:
    """Route Hugging Face, PyTorch, and model caches inside CODEX_DATA_ROOT."""
    ensure_t7_mounted()
    for path in (HF_CACHE_DIR, TORCH_CACHE_DIR, MODELS_CACHE_DIR):
        path.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
    os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
    os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE_DIR / "transformers")


def ensure_data_dirs() -> None:
    """Ensure all canonical T7 directories exist."""
    ensure_t7_mounted()
    for path in (
        MANIFEST_DIR,
        RAW_LOC_DIR,
        RAW_LOC_NATIVE_DIR,
        RAW_KB_DIR,
        CROPS_DIR,
        FEATURES_DIR,
        HTR_DIR,
        REF_TEXTS_DIR,
        RESULTS_DIR,
        OUTPUTS_DIR,
        FIGURES_DIR,
        CONTACT_SHEETS_DIR,
        HF_CACHE_DIR,
        TORCH_CACHE_DIR,
        MODELS_CACHE_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def get_device() -> str:
    """Return best available PyTorch device (MPS on Apple Silicon, else CPU)."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
