from codex_lab.sections import classify_folio, parse_folio_label


def test_parse_folio_labels():
    r = parse_folio_label("f. 290r")
    assert r.is_text_folio and r.folio_num == 290 and r.side == "r" and r.folio_sort == 290.0

    v = parse_folio_label("f. 289v")
    assert v.is_text_folio and v.folio_num == 289 and v.side == "v" and v.folio_sort == 289.5

    c = parse_folio_label("left cover, outside")
    assert not c.is_text_folio and c.folio_num is None


def test_classify_key_sections():
    assert classify_folio("f. 289v")["section"] == "heavenly_city"
    assert classify_folio("f. 289v")["is_illustration"] is True
    assert classify_folio("f. 290r")["section"] == "devil_portrait"
    assert classify_folio("f. 290r")["is_illustration"] is True
    assert classify_folio("f. 290v")["section"] == "exorcisms_charms"
    assert classify_folio("f. 270r")["bible_tradition"] == "vetus_latina"
    assert classify_folio("f. 276v")["bible_tradition"] == "vetus_latina"
    assert classify_folio("f. 256r")["bible_tradition"] == "vulgate"
    assert classify_folio("f. 304v")["near_missing_leaf"] is True
