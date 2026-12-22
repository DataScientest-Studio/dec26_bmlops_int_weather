"Train a model."

from datetime import datetime, timezone

import joblib
import mlflow
import pandas as pd
from xgboost import XGBClassifier

from src.config import PATH_MODEL_DIR, EXPERIMENT_NAME, XGBOOST_PARAMS_DEFAULT, TRAIN_VAL_RATIO_DEFAULT, MLFLOW_TRACKING_URI, MODEL_NAME
from src.features.build_features import load_db, preprocess_data
from src.models.model_selection import set_challenger, get_champion, compare_models, promote_challenger, remove_challenger_alias


def training_pipeline(df, train_val_ratio=None, hyperparams=None):
    """Makes a chronological split.
    Starts a training of a model with given (optional) hyperparams and logs with MLflow.
    Makes the test the new challenger vs. the champion and promotes the challenger to champion if is better.
    """
    # Prepare training and validation data
    X_train, y_train, X_val, y_val = make_train_val_split(df, train_val_ratio)

    # Train and register new model
    run_id = train_with_mlflow(X_train, y_train, hyperparams)

    # Assign challenger alias
    challenger_version = set_challenger(run_id)

    # Compare challenger with champion
    should_promote = compare_models(
        challenger_version,
        X_val,
        y_val
    )

    # Promote challenger if superior
    if should_promote:
        promote_challenger(challenger_version)

    # Remove challenger alias
    remove_challenger_alias()

    results_dict = {
        "run_id": run_id,
        "challenger_version": challenger_version,
        "champion_version": get_champion(),
        "promoted": bool(should_promote)
    }

    return results_dict


def train_with_mlflow(X_train, y_train, hyperparams=None):  
    # Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Enable automatic tracking for XGBoost
    mlflow.xgboost.autolog(
        log_input_examples=True,
        log_model_signatures=True,
        silent=False,
        registered_model_name=MODEL_NAME
    )

    # Start an identified tracking session
    with mlflow.start_run(run_name="Model_Training") as run:
        train_model(X_train, y_train, hyperparams)

        mlflow.log_params({
            "train_size": len(X_train),
            "n_features": X_train.shape[1],
        })

        run_id = run.info.run_id
        print(f"Run saved with run_id {run_id}")

    return run_id


def train_model(X_train, y_train, hyperparams=None):
    # Merge default and custom hyperparameters
    hyperparams = XGBOOST_PARAMS_DEFAULT | (hyperparams or {})

    model = XGBClassifier(**hyperparams)
    model.fit(X_train, y_train)
    return model


def save_model(model):
    PATH_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    model_path = PATH_MODEL_DIR / f"model_{timestamp}.pkl"
    joblib.dump(model, model_path)
    return model_path


def make_train_val_split(df, train_val_ratio=None):
    """Preprocesses the data and makes a chronological split."""
    # train_val_ratio
    if train_val_ratio is None:
        train_val_ratio = TRAIN_VAL_RATIO_DEFAULT
    if not 0 < train_val_ratio < 1:
        raise ValueError("train_val_ratio must be between 0 and 1.")

    # Preprocess data
    df_pp = preprocess_data(df.copy())

    # Remove missing targets
    df_pp = df_pp.dropna(subset=["RainTomorrow"]).copy()
    df_pp["RainTomorrow"] = df_pp["RainTomorrow"].astype(int)

    # Sort data chronologically
    df_pp = df_pp.sort_values("Date")

    # Determine split date
    split_idx = int(len(df_pp) * train_val_ratio)
    split_date = df_pp.iloc[split_idx]["Date"]

    # Chronological split without overlapping dates
    # Exclude one day to account for the RainTomorrow forecast horizon
    train = df_pp[df_pp["Date"] < split_date - pd.Timedelta(days=1)]
    val = df_pp[df_pp["Date"] >= split_date]

    # Separate features and target
    X_train = train.drop(columns=["RainTomorrow", "Date"])
    y_train = train["RainTomorrow"]

    X_val = val.drop(columns=["RainTomorrow", "Date"])
    y_val = val["RainTomorrow"]

    return X_train, y_train, X_val, y_val


if __name__ == "__main__":
    # MLflow test with champion-challenger
    df = load_db()
    hyperparams = {
        "n_estimators": 200,
        "max_depth": 10,
        "learning_rate": 0.05
    }
    results_dict = training_pipeline(df, hyperparams)
    