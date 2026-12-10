import pandas as pd
import pytest

from monitoring.scenarios import assess, shift_age, shift_classes


def test_age_shift_keeps_original_window():
    source = pd.DataFrame({"age": [20, 40], "target": [0, 1]})

    result = shift_age(source)

    assert result["age"].tolist() == [25, 45]
    assert result["target"].tolist() == [0, 1]
    assert source["age"].tolist() == [20, 40]


def test_class_shift_resamples_complete_rows():
    source = pd.DataFrame({"age": range(40), "target": [0] * 20 + [1] * 20})

    result = shift_classes(source, positive_share=0.1)

    assert len(result) == len(source)
    assert result["target"].sum() == 4
    assert (result["target"] == (result["age"] >= 20).astype(int)).all()


def test_f1_and_group_recall_use_true_labels():
    rows = pd.DataFrame(
        {
            "sex": ["Female"] * 3 + ["Male"] * 3,
            "target": [1, 1, 0, 1, 1, 0],
            "prediction": [1, 0, 0, 1, 1, 1],
        }
    )

    result = assess(rows)

    assert result["f1"] == pytest.approx(0.75)
    assert result["groups"]["Female"]["recall"] == 0.5
    assert result["groups"]["Male"]["recall"] == 1
    assert result["recall_gap"] == 0.5
