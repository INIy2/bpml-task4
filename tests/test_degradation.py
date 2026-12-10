import pandas as pd

from monitoring.scenarios import corrupt_features


def test_corrupting_mixed_features_preserves_types_and_ground_truth():
    rows = pd.DataFrame(
        {
            "age": [20, 30, 40, 50],
            "education": ["school", "college", "university", "other"],
            "target": [0, 0, 1, 0],
            "sex": ["Male", "Female", "Female", "Female"],
        }
    )

    result = corrupt_features(rows, ["age", "education"])

    assert result.dtypes.equals(rows.dtypes)
    assert result["target"].equals(rows["target"])
    assert result["sex"].equals(rows["sex"])
    assert result["age"].tolist() != rows["age"].tolist()
