"""Editorial archival visual theme shared across Matplotlib, SVG, Plotly, and HTML."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt

PALETTE = {
    "parchment": "#F5EFE2",
    "parchment_dark": "#E8DFCC",
    "slate_dark": "#171412",
    "ink": "#221D18",
    "vermilion": "#A62C2B",
    "ultramarine": "#264B73",
    "ochre": "#B8862D",
    "verdigris": "#2E6F5E",
    "umber": "#7A6B5D",
    "grid": "#D8CEBA",
    "highlight": "#C84B31",
}

SECTION_COLORS = {
    "front_matter": "#8C8175",
    "old_testament": "#264B73",
    "josephus_antiquities": "#466E8C",
    "josephus_war": "#5C8596",
    "isidore_etymologiae": "#B8862D",
    "medical_texts": "#2E6F5E",
    "new_testament_vulgate": "#3D5A80",
    "new_testament_vetus_latina": "#A62C2B",
    "penitential": "#6E4A5A",
    "heavenly_city": "#D4A017",
    "devil_portrait": "#7A1C1C",
    "exorcisms_charms": "#8E3B46",
    "cosmas_chronicle": "#5B6F4A",
    "calendar_necrology": "#7A6B5D",
    "end_matter": "#8C8175",
}

SECTION_LABELS = {
    "front_matter": "Covers / Front Matter",
    "old_testament": "Old Testament",
    "josephus_antiquities": "Josephus: Antiquities",
    "josephus_war": "Josephus: Jewish War",
    "isidore_etymologiae": "Isidore: Etymologiae",
    "medical_texts": "Medical Treatises",
    "new_testament_vulgate": "New Testament (Vulgate)",
    "new_testament_vetus_latina": "NT (Vetus Latina: Acts / Rev)",
    "penitential": "Penitential / Confession",
    "heavenly_city": "Heavenly City (f. 289v)",
    "devil_portrait": "Portrait of the Devil (f. 290r)",
    "exorcisms_charms": "Exorcisms & Charms",
    "cosmas_chronicle": "Cosmas: Chronicle of Bohemia",
    "calendar_necrology": "Calendar & Necrology",
    "end_matter": "End Matter / Spine",
}

ATTRIBUTION = (
    "Source: National Library of Sweden, MS A 148 (Codex Gigas) · "
    "Library of Congress / World Digital Library IIIF · CC BY 4.0"
)


def apply_matplotlib_theme() -> None:
    """Configure editorial archival defaults for all Matplotlib figures."""
    mpl.rcParams.update(
        {
            "figure.facecolor": PALETTE["parchment"],
            "axes.facecolor": "#FAF6ED",
            "axes.edgecolor": PALETTE["umber"],
            "axes.linewidth": 0.8,
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlecolor": PALETTE["ink"],
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
            "grid.alpha": 0.75,
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "font.family": "serif",
            "font.serif": ["Georgia", "Palatino", "DejaVu Serif"],
            "svg.fonttype": "none",
            "legend.frameon": True,
            "legend.facecolor": PALETTE["parchment"],
            "legend.edgecolor": PALETTE["grid"],
            "legend.fontsize": 8.5,
        }
    )


def add_editorial_footer(fig: plt.Figure, note: str | None = None) -> None:
    """Place a subtle archival attribution line along the bottom of a figure."""
    text = f"{ATTRIBUTION}  |  {note}" if note else ATTRIBUTION
    fig.text(
        0.02,
        0.008,
        text,
        fontsize=7.2,
        color=PALETTE["umber"],
        ha="left",
        va="bottom",
    )


def save_figure(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    formats: Iterable[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Save figure as both 300 DPI PNG and editable vector SVG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
        saved.append(path)
    plt.close(fig)
    return saved
