"""Manage model selection and promotion in MLflow."""

from mlflow import MlflowClient

from src.config import MODEL_NAME, MLFLOW_TRACKING_URI, MODEL_SELECTION_METRIC
from src.models.predict_model import evaluate_with_mlflow


def get_model_version(run_id):
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    versions = client.search_model_versions(
        filter_string=f"name = '{MODEL_NAME}' AND run_id = '{run_id}'"
    )

    # Check
    if len(versions) != 1:
        raise ValueError(
            f"Expected exactly one model version, found {len(versions)}."
        )

    return versions[0]


def set_challenger(run_id):
    """Calls the model_version (integer) of this particular run_id"""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    # Get registered model version
    model_version = get_model_version(run_id)

    # Assign challenger alias
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="challenger",
        version=model_version.version
    )

    return model_version.version


def get_champion():
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    # Get registered model
    model = client.get_registered_model(MODEL_NAME)

    # Get champion version if available
    champion_version = model.aliases.get("champion")

    return champion_version


def compare_models(challenger_version, X_val, y_val):
    """Compares challenger and champion on same dataset. Regardless if champion was evaluated before on other data."""
    # Evaluate challenger
    challenger_uri = f"models:/{MODEL_NAME}/{challenger_version}"
    challenger_metrics = evaluate_with_mlflow(challenger_uri, X_val, y_val)
    challenger_score = challenger_metrics[MODEL_SELECTION_METRIC]

    # Check if champion exists
    champion_version = get_champion()

    if champion_version is None:
        print("No champion available.")
        return True

    # Evaluate champion
    champion_uri = f"models:/{MODEL_NAME}/{champion_version}"
    champion_metrics = evaluate_with_mlflow(champion_uri, X_val, y_val)
    champion_score = champion_metrics[MODEL_SELECTION_METRIC]

    # Compare performance
    print(f"Champion score:   {champion_score:.4f}")
    print(f"Challenger score: {challenger_score:.4f}")

    return challenger_score > champion_score


def promote_challenger(challenger_version):
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    # Assign champion alias to challenger
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=challenger_version
    )

    print(f"Model version {challenger_version} promoted to champion.")


def remove_challenger_alias():
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    client.delete_registered_model_alias(
        name=MODEL_NAME,
        alias="challenger"
    )


if __name__ == "__main__":
    run_id = "a7d504c9bd7a4923b3bd155e4734f84e"

    version = set_challenger(run_id)

    print(version)

    champion_version = get_champion()

    if champion_version is None:
        print("No champion available.")
    else:
        print(f"Current champion is version {champion_version}.")
