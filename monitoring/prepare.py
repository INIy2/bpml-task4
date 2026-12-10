import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from evidently import DataDefinition, Dataset, Report
from evidently.core.datasets import BinaryClassification
from evidently.metrics import F1Score, Recall, ValueDrift
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from monitoring.scenarios import SEED, assess, corrupt_features, shift_age, shift_classes

ARTIFACTS = Path("artifacts")
THRESHOLD = 0.55


def load_data() -> pd.DataFrame:
    adult = fetch_openml(name="adult", version=2, as_frame=True, data_home="data")
    return adult.data.assign(target=adult.target.str.strip().str.rstrip(".").eq(">50K").astype(int))


def with_predictions(
    rows: pd.DataFrame, model: CatBoostClassifier, features: list[str]
) -> pd.DataFrame:
    return rows.assign(prediction=model.predict(rows[features]).astype(int))


def compare(current: pd.DataFrame, reference: pd.DataFrame, target_path: Path) -> None:
    schema = DataDefinition(
        numerical_columns=["age"],
        categorical_columns=["sex", "target", "prediction"],
        classification=[BinaryClassification(target="target", prediction_labels="prediction")],
    )
    columns = ["age", "sex", "target", "prediction"]
    report = Report(
        [
            ValueDrift(column="age", method="ks", threshold=0.01),
            ValueDrift(column="target", method="chisquare", threshold=0.01),
            F1Score(),
        ],
        include_tests=True,
    )
    def evaluate(metrics: Report, window: pd.DataFrame, baseline: pd.DataFrame, path: Path):
        result = metrics.run(
            Dataset.from_pandas(window[columns], data_definition=schema),
            Dataset.from_pandas(baseline[columns], data_definition=schema),
        )
        result.save_html(str(path.with_suffix(".html")))
        path.with_suffix(".json").write_text(result.json(), encoding="utf-8")

    evaluate(report, current, reference, target_path)
    for sex in current["sex"].unique():
        evaluate(
            Report([Recall(conf_matrix=False)], include_tests=False),
            current.loc[current["sex"] == sex],
            reference.loc[reference["sex"] == sex],
            target_path.with_name(f"{target_path.name}-{sex}"),
        )


def prepare() -> None:
    adult = load_data()
    features = adult.columns.difference(["sex", "target"], sort=False).tolist()
    categorical = adult[features].select_dtypes(exclude="number").columns.tolist()
    adult[categorical] = adult[categorical].astype("string").fillna("Unknown").astype(str)
    train, holdout = train_test_split(
        adult, test_size=0.4, stratify=adult["target"], random_state=SEED
    )
    reference, current = train_test_split(
        holdout, test_size=0.5, stratify=holdout["target"], random_state=SEED
    )
    model = CatBoostClassifier(
        iterations=350,
        depth=6,
        learning_rate=0.1,
        cat_features=categorical,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
    )
    model.fit(train[features], train["target"])
    reference = with_predictions(reference, model, features)

    ARTIFACTS.mkdir(exist_ok=True)
    windows = {
        "normal": current,
        "drift": shift_classes(shift_age(current)),
        "degraded": corrupt_features(current, features),
    }
    summary = {}
    for name, window in windows.items():
        scored = with_predictions(window, model, features)
        summary[name] = assess(scored)
        compare(scored, reference, ARTIFACTS / name)

    if not summary["degraded"]["f1"] < THRESHOLD < min(
        summary["normal"]["f1"], summary["drift"]["f1"]
    ):
        raise RuntimeError("The chosen windows do not cross the alert threshold")

    (ARTIFACTS / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps({name: round(window["f1"], 4) for name, window in summary.items()}))


if __name__ == "__main__":
    prepare()
