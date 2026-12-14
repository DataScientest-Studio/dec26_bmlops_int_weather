import pandas as pd
import src.features.build_features
from xgboost import XGBClassifier


def train():
    df = src.features.build_features.load_db()
    df_pp = src.features.build_features.preprocess_data(df)

    # Remove missing targets
    df_pp = df_pp.dropna(subset=["RainTomorrow"]).copy()
    df_pp["RainTomorrow"] = df_pp["RainTomorrow"].astype(int)

    # Chronological split
    train = df_pp[df_pp["Date"] < "2016-01-01"]
    test = df_pp[df_pp["Date"] >= "2016-01-01"]

    # Separate features and target
    X_train = train.drop(columns=["RainTomorrow", "Date"])
    y_train = train["RainTomorrow"]

    X_test = test.drop(columns=["RainTomorrow", "Date"])
    y_test = test["RainTomorrow"]

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        random_state=42,
        n_jobs=-1
    )

    #Train model
    model.fit(X_train, y_train)

    return model


if __name__ == "__main__":
    model = train()
