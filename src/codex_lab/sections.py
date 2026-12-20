"""Canonical folio parsing, codicological section mapping, and pilot selection for Codex Gigas (A 148)."""

from __future__ import annotations

import re
from dataclasses import dataclass

FOLIO_RE = re.compile(r"^f\.\s*(\d+)\s*([rv])$", re.IGNORECASE)


@dataclass(frozen=True)
class FolioParsed:
    folio_num: int | None
    side: str | None  # 'r', 'v', or None
    folio_sort: float  # e.g., 1.0 for 1r, 1.5 for 1v
    is_text_folio: bool


def parse_folio_label(label: str) -> FolioParsed:
    """Parse manuscripta.se labels like 'f. 290r', 'left cover, outside', or 'Spine'."""
    cleaned = label.strip()
    m = FOLIO_RE.match(cleaned)
    if not m:
        return FolioParsed(folio_num=None, side=None, folio_sort=-1.0, is_text_folio=False)
    num = int(m.group(1))
    side = m.group(2).lower()
    sort_val = num + (0.5 if side == "v" else 0.0)
    return FolioParsed(folio_num=num, side=side, folio_sort=sort_val, is_text_folio=True)


# Exact/scholarly section boundaries for Codex Gigas (National Library of Sweden, A 148).
# Note: Acts & Revelation folio ranges are refined by Phase-2 HTR alignment when available.
SECTION_RANGES: list[tuple[float, float, str, str, bool]] = [
    # (start_sort, end_sort, section_id, bible_tradition, is_illustration)
    (1.0, 1.0, "front_matter", "none", False),          # f. 1r alphabets / front notes
    (1.5, 118.0, "old_testament", "vulgate", False),    # Old Testament
    (118.5, 178.5, "josephus_antiquities", "none", False),
    (179.0, 200.5, "josephus_war", "none", False),
    (201.0, 239.5, "isidore_etymologiae", "none", False),
    (240.0, 252.5, "medical_texts", "none", False),
    (253.0, 269.0, "new_testament_vulgate", "vulgate", False),        # Gospels
    (269.5, 273.0, "new_testament_vetus_latina", "vetus_latina", False),  # Acts (approx)
    (273.5, 275.5, "new_testament_vulgate", "vulgate", False),        # Catholic Epistles
    (276.0, 278.0, "new_testament_vetus_latina", "vetus_latina", False),  # Revelation (approx)
    (278.5, 286.0, "new_testament_vulgate", "vulgate", False),        # Pauline Epistles
    (286.5, 289.0, "penitential", "none", False),
    (289.5, 289.5, "heavenly_city", "none", True),      # f. 289v Heavenly City
    (290.0, 290.0, "devil_portrait", "none", True),     # f. 290r Devil
    (290.5, 291.5, "exorcisms_charms", "none", False),  # f. 290v-291v Conjurations & charms
    (292.0, 293.5, "penitential", "none", False),       # Short pieces / transition
    (294.0, 304.5, "cosmas_chronicle", "none", False),  # Cosmas of Prague
    (305.0, 312.5, "calendar_necrology", "none", False),
]

# Known missing-leaf / excision boundaries in Codex Gigas (foliation adjacent to stubs/lacunae).
# Includes the beginning lacuna (missing f. 1 predecessor), the excised Rule of St. Benedict
# around f. 304/305 (and/or f. 291-294 transition), and end-of-codex lacunae.
MISSING_LEAF_NEIGHBORS: set[int] = {1, 2, 291, 292, 293, 294, 304, 305, 311, 312}

# Curated 22-folio stratified pilot spanning every major section + Vetus Latina + Devil spread.
PILOT_FOLIOS: list[str] = [
    "f. 1r",    # Front alphabets / positive-control non-body layout
    "f. 2r",    # Genesis opening (Vulgate OT)
    "f. 20r",   # OT early
    "f. 52r",   # OT mid
    "f. 95r",   # OT late
    "f. 125r",  # Josephus: Antiquities
    "f. 155v",  # Josephus: Antiquities (verso check)
    "f. 185r",  # Josephus: Jewish War
    "f. 210r",  # Isidore: Etymologiae
    "f. 230v",  # Isidore (verso)
    "f. 245r",  # Medical treatises
    "f. 256r",  # NT Gospel (Vulgate)
    "f. 262v",  # NT Gospel (Vulgate)
    "f. 270r",  # NT Acts (Vetus Latina)
    "f. 271v",  # NT Acts (Vetus Latina)
    "f. 276v",  # NT Revelation (Vetus Latina)
    "f. 282r",  # NT Epistles (Vulgate)
    "f. 287r",  # Penitential / Confession
    "f. 289v",  # Heavenly City of Jerusalem (full-page illustration)
    "f. 290r",  # Portrait of the Devil (full-page illustration)
    "f. 290v",  # Exorcisms & Conjurations
    "f. 296r",  # Cosmas: Chronicle of Bohemia
    "f. 308r",  # Calendar & Necrology
    "f. 310r",  # Calendar / Hermanus inclusus entry region
]

PILOT_SET: set[str] = {s.lower() for s in PILOT_FOLIOS}

# Landmark folios annotated on editorial timelines
LANDMARKS: list[tuple[float, str, str]] = [
    (2.0, "Genesis", "old_testament"),
    (118.5, "Josephus", "josephus_antiquities"),
    (201.0, "Isidore", "isidore_etymologiae"),
    (240.0, "Medical", "medical_texts"),
    (253.0, "Gospels", "new_testament_vulgate"),
    (269.5, "Acts (VL)", "new_testament_vetus_latina"),
    (276.0, "Rev (VL)", "new_testament_vetus_latina"),
    (289.5, "Heavenly City", "heavenly_city"),
    (290.0, "Devil (290r)", "devil_portrait"),
    (290.5, "Exorcisms", "exorcisms_charms"),
    (294.0, "Cosmas", "cosmas_chronicle"),
    (305.0, "Calendar", "calendar_necrology"),
]


def classify_folio(label: str) -> dict[str, object]:
    """Return structured codicological metadata for a manifest canvas label."""
    parsed = parse_folio_label(label)
    if not parsed.is_text_folio or parsed.folio_num is None:
        lower = label.lower()
        sec = "front_matter" if ("left" in lower or "front" in lower) else "end_matter"
        return {
            "folio_num": None,
            "side": None,
            "folio_sort": -1.0 if sec == "front_matter" else 999.0,
            "is_text_folio": False,
            "section": sec,
            "bible_tradition": "none",
            "is_illustration": False,
            "near_missing_leaf": False,
            "is_pilot": False,
        }

    section = "end_matter"
    tradition = "none"
    is_illus = False
    for start, end, sec_id, trad, illus in SECTION_RANGES:
        if start <= parsed.folio_sort <= end:
            section = sec_id
            tradition = trad
            is_illus = illus
            break

    is_pilot = label.strip().lower() in PILOT_SET
    return {
        "folio_num": parsed.folio_num,
        "side": parsed.side,
        "folio_sort": parsed.folio_sort,
        "is_text_folio": True,
        "section": section,
        "bible_tradition": tradition,
        "is_illustration": is_illus,
        "near_missing_leaf": parsed.folio_num in MISSING_LEAF_NEIGHBORS,
        "is_pilot": is_pilot,
    }


def book_for_folio_sort(folio_sort: float) -> str:
    """Rough biblical book / section hint for Phase-2 Vulgate alignment."""
    if folio_sort < 1.5:
        return "none"
    if folio_sort < 118.5:
        return "old_testament"
    if folio_sort < 253.0:
        return "non_biblical"
    if folio_sort < 269.5:
        return "gospels"
    if folio_sort < 273.5:
        return "acts"
    if folio_sort < 276.0:
        return "catholic_epistles"
    if folio_sort < 278.5:
        return "revelation"
    if folio_sort <= 286.0:
        return "pauline_epistles"
    return "non_biblical"
