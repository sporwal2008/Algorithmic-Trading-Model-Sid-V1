import pandas as pd
from ml_engine import load_model, predict_probability


TOP_N = 5


def select_portfolio(data):

    model = load_model()

    df = data.copy()

    df["probability"] = predict_probability(model, df)

    ranked = df.sort_values("probability", ascending=False)

    top = ranked.head(TOP_N)

    symbols = list(top["symbol"])

    return symbols