from datetime import date

import numpy as np
import pytest

from sat.eurosat import CLASSES, PATCH_SIZE
from ui.change import (NEW, NO_DATA, REVERSE, Grid, before_after_thumb, change_table, date_from_name,
                       date_notes, outline_flags, p_buildings, ranked, same_grid, season_gap_days, summary_text)

IDX = {c: i for i, c in enumerate(CLASSES)}
UTM = "EPSG:32634"
T = (10.0, 0.0, 688000.0, 0.0, -10.0, 5192960.0)


def proba(*rows):
    """One row per patch: {class: p}, the rest of the mass on Pasture."""
    out = np.zeros((len(rows), len(CLASSES)))
    for i, r in enumerate(rows):
        for c, p in r.items():
            out[i, IDX[c]] = p
        out[i, IDX["Pasture"]] += 1 - out[i].sum()
    return out


def test_p_buildings_leaves_highway_out():
    assert np.allclose(p_buildings(proba({"Highway": 0.9, "Industrial": 0.05}, {"Residential": 0.4, "Industrial": 0.3})),
                       [0.05, 0.7])


def test_change_table_flags_new_and_reverse():
    before = proba({"Residential": 0.1}, {"Residential": 0.9}, {"Highway": 0.95}, {"Residential": 0.5}, {})
    after = proba({"Residential": 0.8}, {"Residential": 0.1}, {"Residential": 0.9}, {"Residential": 0.9}, {})
    valid = np.ones(5, bool)
    t = change_table(before, after, valid, valid, cols=5)
    # Highway -> Residential counts as new: Highway is not built-up here.
    assert t.outcome.tolist() == [NEW, REVERSE, NEW, "", ""]
    assert t.row.tolist() == [0] * 5 and t.col.tolist() == list(range(5))
    assert np.allclose(t.rise, [0.7, -0.8, 0.9, 0.4, 0.0])
    assert ranked(t).col.tolist() == [2, 0]          # largest rise first


def test_change_table_needs_data_in_both_images():
    before, after = proba({}, {}), proba({"Industrial": 1.0}, {"Industrial": 1.0})
    t = change_table(before, after, np.array([True, False]), np.array([True, True]), cols=2)
    assert t.outcome.tolist() == [NEW, NO_DATA]


def test_change_table_thresholds():
    before, after = proba({"Residential": 0.25}), proba({"Residential": 0.75})
    ok = np.ones(1, bool)
    assert change_table(before, after, ok, ok, 1, 0.3, 0.7).outcome[0] == NEW
    assert change_table(before, after, ok, ok, 1, 0.2, 0.8).outcome[0] == ""
    with pytest.raises(ValueError):
        change_table(before, after, ok, ok, 1, 0.7, 0.3)


def test_summary_warns_when_mostly_noise():
    before = proba({}, {"Residential": 1.0})
    after = proba({"Residential": 1.0}, {})
    ok = np.ones(2, bool)
    text = summary_text(change_table(before, after, ok, ok, 2), 0.3, 0.7)
    assert "1 patch flagged" in text and "1 reverse flag" in text and "mostly noise" in text


def test_same_grid():
    a = Grid(UTM, T, 1984, 1984)
    assert same_grid(a, Grid(UTM, T, 1984, 1984)) == (True, "")
    assert not same_grid(a, Grid(UTM, T, 1920, 1984))[0]
    assert not same_grid(a, Grid("EPSG:32635", T, 1984, 1984))[0]
    shifted = (10.0, 0.0, 688640.0, 0.0, -10.0, 5192960.0)    # one patch to the east
    assert not same_grid(a, Grid(UTM, shifted, 1984, 1984))[0]
    ok, note = same_grid(a, Grid(None, None, 1984, 1984))
    assert ok and "georeference" in note


def test_dates_from_names_and_season():
    assert date_from_name("dataset/cluj_images/images/2018-08-10.tif") == date(2018, 8, 10)
    assert date_from_name("/tmp/gradio/abc/2026-07-31.tif") == date(2026, 7, 31)
    assert date_from_name("my_image.tif") is None
    assert season_gap_days(date(2018, 8, 10), date(2026, 7, 31)) == 10
    assert season_gap_days(date(2020, 12, 30), date(2021, 1, 2)) == 3
    assert date_notes(date(2018, 8, 10), date(2026, 7, 31)) == []
    assert "days apart in the season" in date_notes(date(2018, 4, 1), date(2026, 8, 1))[0]
    assert "not older" in date_notes(date(2026, 7, 31), date(2018, 8, 10))[0]
    assert "could not be read" in date_notes(None, date(2018, 8, 10))[0]


def test_pictures_have_the_expected_shapes():
    s = PATCH_SIZE
    rgb = np.full((2 * s, 3 * s, 3), 0.5)
    before, after = proba({}, {}, {}, {}, {}, {}), proba({}, {"Residential": 1.0}, {}, {}, {}, {})
    ok = np.ones(6, bool)
    img = outline_flags(rgb, change_table(before, after, ok, ok, cols=3))
    assert img.shape == rgb.shape and img.dtype == np.uint8
    assert tuple(img[0, s + s // 2]) == (255, 0, 216)           # magenta top edge of patch (0, 1)
    thumb = before_after_thumb(rgb, rgb, 0, s, scale=2, gap=4)
    assert thumb.shape == (2 * s, 2 * (2 * s + 4), 3)
