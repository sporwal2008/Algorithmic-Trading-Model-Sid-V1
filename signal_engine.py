print("we are running signal_engine.py")

import pandas as pd

# ==================================================
# Signal 1 --> Moving Average Momentum
# ==================================================

def moving_average_momentum(data, short_window=20, long_window=50):

    df = data.copy()

    df["MA_short"] = df["close"].rolling(window=short_window).mean()
    df["MA_long"] = df["close"].rolling(window=long_window).mean()

    df["momentum_raw"] = df["MA_short"] - df["MA_long"]

    df["momentum_score"] = (
        df["momentum_raw"] / df["MA_long"]
    )

    df["momentum_score"] = (
        df["momentum_score"].clip(-1, 1)
    )

    return df


# ==================================================
# Signal 2 --> Volume Spike
# ==================================================

def volume_spike_signal(data, window=20):

    df = data.copy()

    df["avg_volume"] = (
        df["volume"].rolling(window=window).mean()
    )

    df["volume_ratio"] = (
        df["volume"] / df["avg_volume"]
    )

    df["volume_ratio"] = (
        df["volume_ratio"].clip(0, 5)
    )

    return df


# ==================================================
# Signal 3 --> Z-Score Mean Reversion
# ==================================================

def zscore_mean_reversion(data, window=20):

    df = data.copy()

    df["price_mean"] = (
        df["close"].rolling(window=window).mean()
    )

    df["price_std"] = (
        df["close"].rolling(window=window).std()
    )

    df["z_score"] = (
        (df["close"] - df["price_mean"])
        / df["price_std"]
    )

    df["z_score"] = (
        df["z_score"].clip(-5, 5)
    )

    return df


# ==================================================
# Signal 4 --> Rolling VWAP
# ==================================================

def rolling_vwap(data, window=20):

    df = data.copy()

    df["pv"] = (
        df["close"] * df["volume"]
    )

    df["pv_sum"] = (
        df["pv"].rolling(window=window).sum()
    )

    df["volume_sum"] = (
        df["volume"].rolling(window=window).sum()
    )

    df["rolling_vwap"] = (
        df["pv_sum"] / df["volume_sum"]
    )

    df["vwap_deviation"] = (
        (df["close"] - df["rolling_vwap"])
        / df["rolling_vwap"]
    )

    df["vwap_deviation"] = (
        df["vwap_deviation"].clip(-1, 1)
    )

    return df


# ==================================================
# Signal 5 --> SID Signal (False Breakouts)
# ==================================================

def sid_signal(data, window=20):

    df = data.copy()

    df["donchian_upper"] = (
        df["high"]
        .rolling(window=window)
        .max()
        .shift(1)
    )

    df["donchian_lower"] = (
        df["low"]
        .rolling(window=window)
        .min()
        .shift(1)
    )

    df["sid_score"] = 0.0

    condition_up = (
        (df["high"] > df["donchian_upper"])
        &
        (df["close"] < df["donchian_upper"])
    )

    df.loc[
        condition_up,
        "sid_score"
    ] = (
        -(df["close"] - df["donchian_upper"])
        / df["donchian_upper"]
    )

    condition_down = (
        (df["low"] < df["donchian_lower"])
        &
        (df["close"] > df["donchian_lower"])
    )

    df.loc[
        condition_down,
        "sid_score"
    ] = (
        (df["donchian_lower"] - df["close"])
        / df["donchian_lower"]
    )

    df["sid_score"] = (
        df["sid_score"].clip(-1, 1)
    )

    return df


# ==================================================
# Signal 6 --> Donchian Breakout
# ==================================================

def donchian_breakout(data, window=20):

    df = data.copy()

    df["donchian_upper"] = (
        df["high"]
        .rolling(window)
        .max()
        .shift(1)
    )

    df["donchian_lower"] = (
        df["low"]
        .rolling(window)
        .min()
        .shift(1)
    )

    df["breakout_score"] = 0.0

    condition_up = (
        df["close"] > df["donchian_upper"]
    )

    df.loc[
        condition_up,
        "breakout_score"
    ] = (
        (df["close"] - df["donchian_upper"])
        / df["donchian_upper"]
    )

    condition_down = (
        df["close"] < df["donchian_lower"]
    )

    df.loc[
        condition_down,
        "breakout_score"
    ] = (
        (df["close"] - df["donchian_lower"])
        / df["donchian_lower"]
    )

    df["breakout_score"] = (
        df["breakout_score"].clip(-1, 1)
    )

    return df


# ==================================================
# Signal 7 --> Relative Strength
# ==================================================
# ==================================================
# Signal 7 --> Relative Strength
# ==================================================

def relative_strength_signal(data):

    df = data.copy()

    # 1 month (~21 trading days)
    df["rs_1m"] = (
        df["close"]
        / df["close"].shift(21)
        - 1
    )

    # 3 months (~63 trading days)
    df["rs_3m"] = (
        df["close"]
        / df["close"].shift(63)
        - 1
    )

    df["rs_1m"] = (
        df["rs_1m"].clip(-2, 2)
    )

    df["rs_3m"] = (
        df["rs_3m"].clip(-2, 2)
    )

    return df