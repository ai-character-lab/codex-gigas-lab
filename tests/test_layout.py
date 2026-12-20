import numpy as np

from codex_lab.layout import CropBox, scale_box_to_native


def test_scale_box_to_native_clamps_bounds():
    box = CropBox("text_ul", "text", 1300, 2100, 256, 256, 0.2, 0.0)
    x, y, w, h = scale_box_to_native(box, 1404, 2194, 2807, 4387, native_crop_px=512)
    assert w == 512 and h == 512
    assert 0 <= x <= 2807 - 512
    assert 0 <= y <= 4387 - 512

    edge_box = CropBox("margin_outer", "margin", 0, 0, 128, 128, 0.01, 0.0)
    x2, y2, w2, h2 = scale_box_to_native(edge_box, 1404, 2194, 2807, 4387, native_crop_px=512)
    assert x2 == 0 and y2 == 0 and w2 == 512 and h2 == 512
