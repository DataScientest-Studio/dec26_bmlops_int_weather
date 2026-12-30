import mlflow
import numpy as np
from sklearn.metrics import roc_auc_score

from src.models.train_model import (
    make_train_test_split,
    register_and_maybe_promote_champion,
    run_training,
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
    