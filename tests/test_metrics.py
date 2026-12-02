import numpy as np

from sat.eurosat import CLASSES
from sat.metrics import binary_scores, built_up_scores, p_built_up

IDX = {c: i for i, c in enumerate(CLASSES)}


def test_p_built_up_sums_the_three_classes():
    proba = np.zeros((1, 10))
    proba[0, [IDX["Highway"], IDX["Industrial"], IDX["Residential"], IDX["River"]]] = 0.1, 0.2, 0.3, 0.4
    assert np.allclose(p_built_up(proba), 0.6)


def test_confusion_inside_built_up_is_not_an_error():
    y = np.array([IDX[c] for c in ("Residential", "Highway", "River", "Forest")])
    pred = np.array([IDX[c] for c in ("Industrial", "River", "Highway", "Forest")])
    s = built_up_scores(y, pred, np.eye(10)[pred])
    for v in (s["predicted_class"], s["thresholds"]["0.5"]):
        assert (v["missed"], v["false_alarms"], v["recall"], v["precision"]) == (1, 1, 0.5, 0.5)
        assert v["missed_by_class"]["Highway"] == 1 and v["false_alarms_by_class"]["River"] == 1


def test_nothing_flagged_gives_nan_precision():
    s = binary_scores(np.array([IDX["Highway"]]), np.array([False]))
    assert s["recall"] == 0 and np.isnan(s["precision"])
