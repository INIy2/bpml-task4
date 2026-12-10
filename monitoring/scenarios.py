import pandas as pd
from sklearn.metrics import f1_score, recall_score

SEED = 42


def shift_age(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(age=rows["age"] + 5)


def shift_classes(rows: pd.DataFrame, positive_share: float = 0.1) -> pd.DataFrame:
    positive_count = round(len(rows) * positive_share)
    positives = rows.loc[rows["target"] == 1].sample(
        n=positive_count, replace=True, random_state=SEED
    )
    negatives = rows.loc[rows["target"] == 0].sample(
        n=len(rows) - positive_count, replace=True, random_state=SEED + 1
    )
    return pd.concat([positives, negatives]).sample(frac=1, random_state=SEED).reset_index(drop=True)


def corrupt_features(rows: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    shuffled = rows[features].sample(frac=1, random_state=SEED)
    return rows.assign(**{column: shuffled[column].array for column in features})


def assess(rows: pd.DataFrame) -> dict:
    groups = {}
    for sex, group in rows.groupby("sex", observed=True):
        groups[str(sex)] = {
            "size": len(group),
            "positive_rate": float(group["prediction"].mean()),
            "recall": float(recall_score(group["target"], group["prediction"], zero_division=0)),
        }

    recalls = [group["recall"] for group in groups.values()]
    return {
        "size": len(rows),
        "f1": float(f1_score(rows["target"], rows["prediction"], zero_division=0)),
        "target_share": float(rows["target"].mean()),
        "groups": groups,
        "recall_gap": max(recalls) - min(recalls),
    }
