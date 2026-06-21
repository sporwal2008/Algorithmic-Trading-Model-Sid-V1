print("Running Buy Price Engine...")

import sys
import numpy as np

from data_engine import load_data

from signal_engine import (
    moving_average_momentum,
    volume_spike_signal,
    zscore_mean_reversion,
    rolling_vwap,
    donchian_breakout,
    sid_signal,
    relative_strength_signal
)

from ml_engine import (
    load_model,
    predict_expected_return
)


# =====================================
# RSI
# =====================================

def add_rsi(data, window=14):

    df = data.copy()

    delta = df["close"].diff()

    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()

    rs = avg_gain / avg_loss

    df["rsi"] = 100 - (100 / (1 + rs))

    return df


# =====================================
# BUILD FEATURES
# =====================================

def build_features(symbol):

    df = load_data(symbol)

    df = moving_average_momentum(df)
    df = volume_spike_signal(df)
    df = zscore_mean_reversion(df)
    df = rolling_vwap(df)
    df = donchian_breakout(df)
    df = sid_signal(df)
    df = relative_strength_signal(df)
    df = add_rsi(df)

    return df


# =====================================
# MARKET REGIME
# =====================================

def is_bull_market():

    spy = load_data("SPY")

    spy["ma200"] = (
        spy["close"]
        .rolling(200)
        .mean()
    )

    latest = spy.iloc[-1]

    return latest["close"] > latest["ma200"]


# =====================================
# ML SCORE
# =====================================

def get_ml_score(df):

    try:

        model = load_model()

        latest = df.tail(1)

        prediction = predict_expected_return(
            model,
            latest
        )[0]

        return prediction

    except Exception as e:

        print(
            f"ML prediction unavailable: {e}"
        )

        return 0


# =====================================
# BUY PRICE ENGINE
# =====================================

def calculate_buy_levels(df):

    latest = df.iloc[-1]

    current_price = latest["close"]

    ma20 = latest["MA_short"]
    ma50 = latest["MA_long"]

    vwap = latest["rolling_vwap"]

    zscore = latest["z_score"]

    rsi = latest["rsi"]

    ml_score = get_ml_score(df)

    support_price = (

        ma20 * 0.30 +

        ma50 * 0.40 +

        vwap * 0.30

    )

    # ==========================
    # Z SCORE ADJUSTMENT
    # ==========================

    if zscore > 2:

        support_price *= 0.97

    elif zscore > 1:

        support_price *= 0.985

    elif zscore < -2:

        support_price *= 1.02

    elif zscore < -1:

        support_price *= 1.01

    # ==========================
    # RSI ADJUSTMENT
    # ==========================

    if rsi > 70:

        support_price *= 0.98

    elif rsi > 60:

        support_price *= 0.99

    elif rsi < 30:

        support_price *= 1.02

    elif rsi < 40:

        support_price *= 1.01

    # ==========================
    # ML ADJUSTMENT
    # ==========================

    if ml_score > 0.05:

        support_price *= 1.01

    elif ml_score < 0:

        support_price *= 0.98

    # ==========================
    # PREVENT CRAZY TARGETS
    # ==========================

    max_discount = 0.08

    floor_price = (
        current_price
        * (1 - max_discount)
    )

    support_price = max(
        support_price,
        floor_price
    )

    strong_buy = support_price * 0.98

    buy_price = support_price

    chase_price = max(
        current_price,
        support_price * 1.03
    )

    return {

        "current_price":
            current_price,

        "strong_buy":
            strong_buy,

        "buy_price":
            buy_price,

        "chase_price":
            chase_price,

        "ml_score":
            ml_score,

        "zscore":
            zscore,

        "rsi":
            rsi,

        "momentum":
            latest["momentum_score"],

        "volume":
            latest["volume_ratio"],

        "breakout":
            latest["breakout_score"],

        "sid":
            latest["sid_score"],

        "rs_1m":
            latest["rs_1m"],

        "rs_3m":
            latest["rs_3m"]

    }


# =====================================
# RECOMMENDATION
# =====================================

def generate_recommendation(levels):

    current = levels["current_price"]

    buy = levels["buy_price"]

    strong_buy = levels["strong_buy"]

    if current <= strong_buy:

        return (
            "STRONG BUY"
        )

    elif current <= buy:

        return (
            "BUY NOW"
        )

    elif current <= levels["chase_price"]:

        return (
            "SMALL POSITION / ACCUMULATE"
        )

    else:

        return (
            "WAIT FOR PULLBACK"
        )


# =====================================
# REPORT
# =====================================

def analyze_buy_price(symbol):

    print("\n")
    print("=" * 60)

    print(
        f"BUY PRICE ANALYSIS - {symbol}"
    )

    print("=" * 60)

    bull_market = is_bull_market()

    if bull_market:

        print(
            "\nMarket Regime: BULLISH"
        )

    else:

        print(
            "\nMarket Regime: BEARISH"
        )

    df = build_features(symbol)

    levels = calculate_buy_levels(df)

    recommendation = (
        generate_recommendation(
            levels
        )
    )

    print(
        f"\nCurrent Price: "
        f"${levels['current_price']:.2f}"
    )

    print(
        f"Strong Buy Price: "
        f"${levels['strong_buy']:.2f}"
    )

    print(
        f"Buy Price: "
        f"${levels['buy_price']:.2f}"
    )

    print(
        f"Maximum Chase Price: "
        f"${levels['chase_price']:.2f}"
    )

    print("\n")

    print(
        f"ML Expected Return: "
        f"{levels['ml_score']:.2%}"
    )

    print(
        f"RSI: "
        f"{levels['rsi']:.2f}"
    )

    print(
        f"Z-Score: "
        f"{levels['zscore']:.2f}"
    )

    print(
        f"Momentum Score: "
        f"{levels['momentum']:.4f}"
    )

    print(
        f"Volume Ratio: "
        f"{levels['volume']:.2f}"
    )

    print(
        f"Breakout Score: "
        f"{levels['breakout']:.4f}"
    )

    print(
        f"SID Score: "
        f"{levels['sid']:.4f}"
    )

    print(
        f"1M Relative Strength: "
        f"{levels['rs_1m']:.2%}"
    )

    print(
        f"3M Relative Strength: "
        f"{levels['rs_3m']:.2%}"
    )

    print("\n")

    print(
        f"RECOMMENDATION: "
        f"{recommendation}"
    )

    print("=" * 60)


# =====================================
# MAIN
# =====================================
# =====================================
# MAIN
# =====================================
# =====================================
# MAIN
# =====================================

if __name__ == "__main__":

    print("\n")
    print("=" * 60)
    print("SID FUND BUY PRICE ENGINE")
    print("=" * 60)
    print("Type EXIT to quit.")
    print("=" * 60)

    while True:

        symbol = input(
            "\nTicker: "
        ).strip().upper()

        if symbol in [
            "EXIT",
            "QUIT",
            "Q"
        ]:
            print("\nExiting Buy Price Engine.")
            break

        try:

            analyze_buy_price(symbol)

        except Exception as e:

            print(
                f"\nError analyzing {symbol}"
            )

            print(e)