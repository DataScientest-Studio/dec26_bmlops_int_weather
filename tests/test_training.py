import numpy as np
from sklearn.metrics import roc_auc_score

from src.models.train_model import (
    make_train_test_split,
    register_and_maybe_promote_champion,
    train_model,
)


def test_split_is_chronological_and_has_both_classes(loaded_db):
    X_train, y_train, X_test, y_test = make_train_test_split()
    assert len(X_train) > len(X_test) > 0
    assert set(y_train) == {0, 1} and set(y_test) == {0, 1}
    assert "Date" not in X_train.columns and "RainTomorrow" not in X_train.columns


def test_first_model_becomes_champion(loaded_db, model_name):
    X_train, y_train, X_test, y_test = make_train_test_split()
    res = register_and_maybe_promote_champion(train_model(X_train, y_train, 30, 4), X_test, y_test)
    assert res["promoted"] is True and res["version"] == "1"
    assert res["reason"] == "no champion yet"


def test_weaker_model_is_not_promoted(loaded_db, model_name):
    X_train, y_train, X_test, y_test = make_train_test_split()
    register_and_maybe_promote_champion(train_model(X_train, y_train, 40, 4), X_test, y_test)
    weak = register_and_maybe_promote_champion(train_model(X_train, y_train, 1, 1), X_test, y_test)
    assert weak["promoted"] is False
    assert weak["candidate_metric"] < weak["champion_metric_same_test"]
    assert weak["champion_version"] == "1"


def test_champion_is_rescored_on_the_same_test_set(loaded_db, model_name):
    """The champion must be judged on the candidate's test data, not on its own old metric."""
    X_train, y_train, X_test, y_test = make_train_test_split()
    champ = train_model(X_train, y_train, 40, 4)
    register_and_maybe_promote_champion(champ, X_test, y_test)

    X_sub, y_sub = X_test.iloc[::2], y_test.iloc[::2]  # a different test set
    res = register_and_maybe_promote_champion(train_model(X_train, y_train, 1, 1), X_sub, y_sub)
    expected = roc_auc_score(y_sub, champ.predict_proba(X_sub)[:, 1])
    assert np.isclose(res["champion_metric_same_test"], expected)


def test_min_delta_blocks_marginal_gain(loaded_db, model_name):
    X_train, y_train, X_test, y_test = make_train_test_split()
    m = train_model(X_train, y_train, 30, 4)
    register_and_maybe_promote_champion(m, X_test, y_test)
    res = register_and_maybe_promote_champion(m, X_test, y_test, min_delta=0.05)  # identical model
    assert res["promoted"] is False


def test_served_probability_keeps_missing_values_like_training(loaded_db, model_name, monkeypatch):
    """Serving must not turn missing measurements into 0: that differs from how the model was trained."""
    import pandas as pd

    import src.models.predict_model as pm
    from src.features.build_features import load_db, preprocess_data

    X_train, y_train, X_test, y_test = make_train_test_split()
    model = train_model(X_train, y_train, 40, 4)
    monkeypatch.setattr(pm, "load_champion_or_local_model", lambda force_reload=False: (model, "local"))

    row = load_db().iloc[[10]].copy()
    row["Sunshine"] = float("nan")
    row["Humidity3pm"] = float("nan")
    record = {c.lower(): (None if pd.isna(v) else v) for c, v in row.iloc[0].items() if c != "RainTomorrow"}
    served = pm.predict_rain(record)["probabilities"][0]

    feats = preprocess_data(row.drop(columns=["RainTomorrow"])).reindex(columns=model.feature_names_in_, fill_value=0)
    assert abs(served - model.predict_proba(feats)[:, 1][0]) < 1e-6
