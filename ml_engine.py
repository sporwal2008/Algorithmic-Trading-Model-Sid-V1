import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

import joblib


FEATURE_COLUMNS = [

    "momentum_score",
    "z_score",
    "vwap_deviation",

    "volume_ratio",
    "breakout_score",
    "sid_score",

    "rs_1m",
    "rs_3m"

]


def prepare_dataset(
    data,
    horizon=5
):

    df = data.copy()

    df["future_close"] = (
        df.groupby("symbol")["close"]
        .shift(-horizon)
    )

    df["future_return"] = (
        df["future_close"]
        /
        df["close"]
        - 1
    )

    print("\n==============================")
    print("DATASET DIAGNOSTICS")
    print("==============================")

    print(
        "Rows before cleaning:",
        len(df)
    )

    print("\nNaN Counts:")

    print(
        df[
            FEATURE_COLUMNS
            +
            ["future_return"]
        ]
        .isna()
        .sum()
    )

    df = df.dropna(
        subset=
        FEATURE_COLUMNS
        +
        ["future_return"]
    )

    print(
        "\nRows after cleaning:",
        len(df)
    )

    X = df[
        FEATURE_COLUMNS
    ]

    y = df[
        "future_return"
    ]

    return X, y


def train_model(data):

    X, y = prepare_dataset(
        data
    )

    if len(X) == 0:

        raise ValueError(
            "Dataset is empty after cleaning."
        )

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.20,

        shuffle=False

    )

    model = xgb.XGBRegressor(

        n_estimators=500,

        max_depth=5,

        learning_rate=0.03,

        subsample=0.8,

        colsample_bytree=0.8,

        random_state=42

    )

    model.fit(
        X_train,
        y_train
    )

    print("\n==============================")
    print("FEATURE IMPORTANCE")
    print("==============================")

    importance = pd.DataFrame({

        "feature":
            FEATURE_COLUMNS,

        "importance":
            model.feature_importances_

    })

    importance = (
        importance
        .sort_values(
            "importance",
            ascending=False
        )
    )

    print(
        importance
    )

    predictions = model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    print(
        "\nMean Absolute Error:",
        mae
    )

    joblib.dump(
        model,
        "trading_model.pkl"
    )

    return model


def load_model():

    return joblib.load(
        "trading_model.pkl"
    )


def predict_expected_return(
    model,
    latest_data
):

    X = latest_data[
        FEATURE_COLUMNS
    ]

    predictions = model.predict(
        X
    )

    # Prevent insane forecasts
    predictions = np.clip(
        predictions,
        -0.10,
         0.10
    )

    return predictions