import importlib.util
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "10_hardening_audit.py"
spec = importlib.util.spec_from_file_location("hardening_audit", SCRIPT_PATH)
mod = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(mod)


def test_rubric_masking_removes_red_and_preserves_dark_ink():
    # Synthetic beige parchment (BGR: 190, 210, 225)
    img = np.full((256, 256, 3), (190, 210, 225), dtype=np.uint8)
    # Dark iron-gall ink bar (BGR: 35, 40, 45)
    img[60:72, 30:220] = (35, 40, 45)
    # Bright vermilion red rubric bar (BGR: 25, 35, 210)
    img[140:155, 30:220] = (25, 35, 210)

    mono_rgb = mod.make_ink_only_crop(img, scale_factor=1.0, target_size=256, mask_rubric=True)
    assert mono_rgb.shape == (256, 256, 3)
    # Dark ink bar should remain dark (< 45)
    assert float(mono_rgb[63:69, 60:190].mean()) < 45.0
    # Red rubric bar should vanish to bright parchment background (> 235)
    assert float(mono_rgb[144:151, 60:190].mean()) > 235.0
