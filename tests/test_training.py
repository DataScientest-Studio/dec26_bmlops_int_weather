import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.config import TEMPORAL_GAP_DAYS_DEFAULT
from src.features.build_features import load_db
from src.models.train_model import (
    _score,
    make_train_val_split,
    prepare_training_data,
    register_and_maybe_promote_champion,
    run_training,
    train_model,
)


@pytest.fixture
def prepared_data(loaded_db):
    """Load and prepare training and validation data for testing."""
    df = load_db()
    return prepare_training_data(df)


def test_prepared_data_has_both_classes_and_expected_features(prepared_data):
    X_train, y_train, X_val, y_val = prepared_data

    assert len(X_train) > len(X_val) > 0
    assert set(y_train) == {0, 1}
    assert set(y_val) == {0, 1}
    assert "Date" not in X_train.columns
    assert "RainTomorrow" not in X_train.columns


def test_first_model_becomes_champion(prepared_data, model_name):
    X_train, y_train, X_val, y_val = prepared_data
    res = register_and_maybe_promote_champion(train_model(X_train, y_train, 30, 4), X_val, y_val)
    assert res["promoted"] is True and res["version"] == "1"
    assert res["reason"] == "no champion yet"


def test_weaker_model_is_not_promoted(prepared_data, model_name):
    X_train, y_train, X_val, y_val = prepared_data
    register_and_maybe_promote_champion(train_model(X_train, y_train, 40, 4), X_val, y_val)
    weak = register_and_maybe_promote_champion(train_model(X_train, y_train, 1, 1), X_val, y_val)
    assert weak["promoted"] is False
    assert weak["candidate_metric"] < weak["champion_metric_same_test"]
    assert weak["champion_version"] == "1"


def test_champion_is_rescored_on_the_same_test_set(prepared_data, model_name):
    """The champion must be judged on the candidate's test data, not on its own old metric."""
    X_train, y_train, X_val, y_val = prepared_data
    champ = train_model(X_train, y_train, 40, 4)
    register_and_maybe_promote_champion(champ, X_val, y_val)

    X_sub, y_sub = X_val.iloc[::2], y_val.iloc[::2]  # a different test set
    res = register_and_maybe_promote_champion(train_model(X_train, y_train, 1, 1), X_sub, y_sub)
    expected = roc_auc_score(y_sub, champ.predict_proba(X_sub)[:, 1])
    assert np.isclose(res["champion_metric_same_test"], expected)


def test_min_delta_blocks_marginal_gain(prepared_data, model_name):
    X_train, y_train, X_val, y_val = prepared_data
    m = train_model(X_train, y_train, 30, 4)
    register_and_maybe_promote_champion(m, X_val, y_val)
    res = register_and_maybe_promote_champion(m, X_val, y_val, min_delta=0.05)  # identical model
    assert res["promoted"] is False


def test_registered_model_predicts_on_input_example(loaded_db, model_name):
    """Check that the registered model can predict on its saved example."""

    # Train and register a new model
    result = run_training(n_estimators=20, max_depth=3)
    version = result["mlflow"]["version"]
    uri = f"models:/{model_name}/{version}"

    # Load model and metadata
    path = mlflow.artifacts.download_artifacts(artifact_uri=uri)
    metadata = mlflow.models.Model.load(path)
    model = mlflow.sklearn.load_model(path)

    # Check model signature
    assert metadata.signature is not None
    assert metadata.signature.outputs is not None

    features = metadata.signature.inputs.input_names()
    assert features == list(model.feature_names_in_)
    assert "RainTomorrow" not in features

    # Check input example
    X = metadata.load_input_example(path)
    assert X is not None and not X.empty
    assert list(X.columns) == features

    # Check predictions
    predictions = model.predict(X)
    assert len(predictions) == len(X)
    assert set(predictions) <= {0, 1}


def test_training_logs_mlflow_metadata(loaded_db, model_name):
    """Check that training logs parameters, metrics and datasets."""

    # Train a new model
    result = run_training(n_estimators=20, max_depth=3)

    # Retrieve the corresponding MLflow run
    run_id = result["mlflow"]["run_id"]
    run = mlflow.get_run(run_id)

    # Check run status
    assert run.info.status == "FINISHED"

    # Check hyperparameters
    assert run.data.params["n_estimators"] == "20"
    assert run.data.params["max_depth"] == "3"
    assert run.data.params["gap_days"] == str(TEMPORAL_GAP_DAYS_DEFAULT)

    # Check evaluation metrics
    expected_metrics = {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "log_loss",
    }

    assert expected_metrics.issubset(run.data.metrics)

    # Check dataset logging
    dataset_names = {
        item.dataset.name
        for item in run.inputs.dataset_inputs
    }

    assert "weather_training" in dataset_names
    assert "weather_validation" in dataset_names

    # Check chronological split metadata
    assert "train_start_date" in run.data.params
    assert "train_end_date" in run.data.params
    assert "validation_start_date" in run.data.params
    assert "validation_end_date" in run.data.params

    assert (
        run.data.params["train_end_date"]
        < run.data.params["validation_start_date"]
    )


@pytest.mark.parametrize("gap_days, train_days", [(0, 3), (1, 2), (2, 1)])
def test_split_keeps_dates_together_and_respects_gap(gap_days, train_days):
    """Check chronological splitting and exclusion of gap days."""

    # Create five observation days with two stations each
    dates = pd.date_range("2020-01-01", periods=5)

    df = pd.DataFrame({
        "Date": dates.repeat(2),
        "Location": ["Sydney", "Perth"] * 5,
    }).iloc[::-1]

    # Split observations chronologically
    train, val = make_train_val_split(
        df,
        train_ratio=0.7,
        gap_days=gap_days
    )

    # Check expected training and validation dates
    assert train["Date"].tolist() == dates[:train_days].repeat(2).tolist()
    assert val["Date"].tolist() == dates[3:].repeat(2).tolist()


def test_model_scores_unseen_validation_location(full_df):
    """Verify that the model can score observations from an unseen station."""

    # Prepare chronologically sorted observations
    df = full_df.dropna(subset=["RainTomorrow"]).sort_values("Date").copy()

    # Introduce a new location exclusively in the validation period
    df.loc[df.index[-1], "Location"] = "NewStation"

    # Prepare training and validation data
    X_train, y_train, X_val, y_val = prepare_training_data(df, gap_days=1)

    # Check that the new location only exists in validation features
    assert "Location_NewStation" not in X_train.columns
    assert X_val["Location_NewStation"].sum() == 1

    # Train model
    model = train_model(X_train, y_train, n_estimators=20, max_depth=3)

    # Evaluate model on validation data containing the unseen location
    metrics = _score(model, X_val, y_val)

    # Check evaluation results
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1


@pytest.mark.parametrize("ratio", [-0.1, 0, 1, 1.1])
def test_split_rejects_invalid_ratio(ratio):
    df = pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=5)
    })

    with pytest.raises(ValueError, match="train_ratio"):
        make_train_val_split(df, train_ratio=ratio, gap_days=0)


def test_split_rejects_negative_gap():
    df = pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=5)
    })

    with pytest.raises(ValueError, match="gap_days"):
        make_train_val_split(df, gap_days=-1)


def test_split_rejects_empty_data():
    df = pd.DataFrame(columns=["Date"])

    with pytest.raises(ValueError, match="Dataset must not be empty"):
        make_train_val_split(df, gap_days=0)


def test_split_rejects_gap_that_removes_all_training_rows():
    df = pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=3)
    })

    with pytest.raises(ValueError, match="Training and validation sets"):
        make_train_val_split(df, train_ratio=0.8, gap_days=2)


def test_prepare_rejects_unknown_target(full_df):
    df = full_df.copy()
    df.loc[df.index[0], "RainTomorrow"] = "Maybe"

    with pytest.raises(ValueError, match="Unexpected RainTomorrow label"):
        prepare_training_data(df)


def test_run_training_with_custom_gap(loaded_db, model_name):
    """Verify that a custom temporal gap is applied and logged."""

    # Define a gap different from the default
    gap_days = TEMPORAL_GAP_DAYS_DEFAULT + 1

    # Train model with custom temporal gap
    result = run_training(
        n_estimators=20,
        max_depth=3,
        gap_days=gap_days
    )

    # Retrieve MLflow run
    run = mlflow.get_run(result["mlflow"]["run_id"])

    # Check logged gap
    assert run.data.params["gap_days"] == str(gap_days)

    # Check actual temporal gap
    train_end = pd.Timestamp(run.data.params["train_end_date"])
    val_start = pd.Timestamp(run.data.params["validation_start_date"])

    assert (val_start - train_end).days == gap_days + 1
