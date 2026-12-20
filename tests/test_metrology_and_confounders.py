import importlib.util
from pathlib import Path

import cv2
import numpy as np

# Load stroke metrology module directly from scripts/
SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "04_stroke_metrology.py"
spec = importlib.util.spec_from_file_location("stroke_metrology", SCRIPT_PATH)
mod = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(mod)


def _make_synthetic_lines(thickness: int) -> np.ndarray:
    img = np.full((512, 512), 230, dtype=np.uint8)
    for y in range(40, 480, 42):
        cv2.line(img, (20, y), (490, y), 30, thickness=thickness)
    return img > 0  # placeholder


def test_synthetic_stroke_width_accuracy():
    for expected in (4, 8):
        canvas = np.zeros((512, 512), dtype=np.uint8)
        for y in range(50, 460, 48):
            canvas[y : y + expected, 30:480] = 1
        med, iqr, ratio = mod.measure_stroke_width(canvas > 0)
        assert abs(med - expected) / expected <= 0.28, f"expected ~{expected}px, got {med:.2f}px"
        assert ratio >= 0.8
    # Verify thick (8px) cleanly exceeds thin (4px) by ~2x
    c4 = np.zeros((512, 512), dtype=np.uint8)
    c8 = np.zeros((512, 512), dtype=np.uint8)
    for y in range(50, 460, 48):
        c4[y : y + 4, 30:480] = 1
        c8[y : y + 8, 30:480] = 1
    m4, _, _ = mod.measure_stroke_width(c4 > 0)
    m8, _, _ = mod.measure_stroke_width(c8 > 0)
    assert 1.6 <= (m8 / m4) <= 2.4, f"ratio {m8}/{m4} off"


def test_residualization_removes_linear_confounder():
    script_06 = Path(__file__).resolve().parents[1] / "scripts" / "06_forensic_analysis.py"
    sp = importlib.util.spec_from_file_location("forensic_analysis", script_06)
    fa = importlib.util.module_from_spec(sp)
    assert sp and sp.loader
    sp.loader.exec_module(fa)

    rng = np.random.default_rng(42)
    rv = rng.integers(0, 2, size=100).astype(np.float32)
    signal = rng.normal(0, 1, size=(100, 4)).astype(np.float32)
    # Inject strong recto/verso shift
    Y = signal + rv[:, None] * 5.0
    Y_adj = fa.residualize_matrix(Y, rv[:, None], alpha=0.01)

    raw_corr = abs(np.corrcoef(rv, Y[:, 0])[0, 1])
    adj_corr = abs(np.corrcoef(rv, Y_adj[:, 0])[0, 1])
    assert raw_corr > 0.85
    assert adj_corr < 0.05
