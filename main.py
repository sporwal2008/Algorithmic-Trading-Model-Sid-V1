print("we are running main.py")

import pandas as pd
import matplotlib.pyplot as plt

from data_engine import load_data

from signal_engine import (
    moving_average_momentum,
    relative_strength_signal,
    volume_spike_signal,
    zscore_mean_reversion,
    rolling_vwap,
    donchian_breakout,
    sid_signal
)

from ml_engine import train_model
from backtest_engine import run_backtest
from performance_engine import (
    calculate_metrics,
    benchmark_return
)

from backtest_engine import MIN_EXPECTED_RETURN
print(
    f"\nMinimum Expected Return Threshold: "
    f"{MIN_EXPECTED_RETURN:.2%}"
)


# =====================================
# STOCK UNIVERSE
# =====================================

symbols = [

    # Mega Cap Tech
    "AAPL","MSFT","NVDA","AMZN","META","GOOGL","TSLA",

    # Semiconductors
    "AMD","AVGO","QCOM","AMAT","LRCX","KLAC","MU","MRVL",
    "NXPI","ON","MCHP","ADI","TXN","INTC","TSM",

    # Software / AI
    "PLTR","CRM","ORCL","ADBE","SNOW","PANW","CRWD",
    "DDOG","ZS","NET","MDB","SHOP","UBER",

    # Financials
    "JPM","GS","MS","BAC","C","WFC","BLK","SCHW",
    "AXP","SPGI","ICE","CME",

    # Industrials
    "CAT","DE","GE","GEV","ETN","PH","EMR","HON",
    "TT","PCAR","URI","PWR",

    # Defense
    "LMT","RTX","NOC","GD","LHX","HII",

    # Energy
    "XOM","CVX","COP","SLB","EOG","MPC","VLO","OXY",

    # Consumer
    "WMT","COST","TGT","HD","LOW","MCD","SBUX",
    "NKE","TJX","ROST",

    # Healthcare
    "UNH","LLY","JNJ","ABBV","MRK","ISRG","TMO",
    "ABT","DHR","VRTX","REGN",

    # Communication
    "NFLX","DIS","TMUS","CMCSA","CHTR",

    # Materials
    "LIN","APD","ECL","NEM","FCX",

    # Utilities / Infrastructure
    "NEE","SO","DUK","AEP","EXC",

    # ETFs
    "SPY","QQQ","IWM","SMH","XLF","XLV","XLE","IBIT"
]


# =====================================
# LOAD DATA
# =====================================

all_data = []

for symbol in symbols:

    print(f"Loading {symbol}...")

    data = load_data(symbol)

    data = moving_average_momentum(data)
    data = volume_spike_signal(data)
    data = zscore_mean_reversion(data)
    data = rolling_vwap(data)
    data = donchian_breakout(data)
    data = sid_signal(data)

    # currently unused by ML
    data = relative_strength_signal(data)

    data["symbol"] = symbol

    all_data.append(data)


# =====================================
# BUILD DATASET
# =====================================

dataset = pd.concat(all_data)

dataset = dataset.sort_values(
    ["symbol", "timestamp"]
)

dataset = dataset.reset_index(
    drop=True
)

print(
    "Combined dataset size:",
    dataset.shape
)

print(
    "Dataset date range:",
    dataset["timestamp"].min(),
    "→",
    dataset["timestamp"].max()
)

dataset["year"] = (
    dataset["timestamp"].dt.year
)

# =====================================
# MARKET REGIME FILTER
# =====================================

spy_data = (
    dataset[
        dataset["symbol"] == "SPY"
    ][
        ["timestamp", "close"]
    ]
    .copy()
)

spy_data["spy_200ma"] = (
    spy_data["close"]
    .rolling(200)
    .mean()
)

spy_data["market_regime"] = (
    spy_data["close"]
    >
    spy_data["spy_200ma"]
).astype(int)

dataset = dataset.merge(

    spy_data[
        [
            "timestamp",
            "market_regime"
        ]
    ],

    on="timestamp",

    how="left"

)

dataset["market_regime"] = (
    dataset["market_regime"]
    .fillna(0)
)
# =====================================
# WALK FORWARD BACKTEST
# =====================================

years = sorted(
    dataset["year"].unique()
)

results_by_year = []

all_results = []
all_trades = []
current_capital = 100000

for test_year in years:

    if test_year < 2018:
        continue

    print("\n==============================")
    print("Testing Year:", test_year)
    print("==============================")

    train_data = dataset[
        dataset["year"] < test_year
    ]

    test_data = dataset[
        dataset["year"] == test_year
    ]

    if len(train_data) < 1000:

        print(
            "Skipping year (not enough training data)"
        )

        continue

    print(
        "Train Period:",
        train_data["timestamp"].min(),
        "→",
        train_data["timestamp"].max()
    )

    print(
        "Test Period:",
        test_data["timestamp"].min(),
        "→",
        test_data["timestamp"].max()
    )

    # ==============================
    # TRAIN MODEL
    # ==============================

    model = train_model(
        train_data
    )

    print("Model trained.")

    # ==============================
    # BACKTEST
    # ==============================

    results, trade_log = run_backtest(
        test_data,
        current_capital
    )

    all_results.append(
        results
    )

    all_trades.append(
        trade_log
    )

    year_start_capital = current_capital

    final_capital = (
    results["capital"].iloc[-1]
)

    yearly_return = (
    final_capital
    /
    year_start_capital
    - 1
)

    current_capital = final_capital

    print(
        "Strategy Return:",
        yearly_return
    )

    spy_return = benchmark_return(
        "SPY",
        test_year
    )

    qqq_return = benchmark_return(
        "QQQ",
        test_year
    )

    print(
        "SPY Return:",
        spy_return
    )

    print(
        "QQQ Return:",
        qqq_return
    )

    results_by_year.append({

        "year": test_year,
        "strategy": yearly_return,
        "SPY": spy_return,
        "QQQ": qqq_return

    })


# =====================================
# SUMMARY TABLE
# =====================================

summary = pd.DataFrame(
    results_by_year
)

print("\n==============================")
print("STRATEGY VS BENCHMARK")
print("==============================")

print(summary)

print(
    "\nAverage Sid Fund Return:",
    summary["strategy"].mean()
)

print(
    "Average SPY Return:",
    summary["SPY"].mean()
)

print(
    "Alpha:",
    summary["strategy"].mean()
    -
    summary["SPY"].mean()
)


# =====================================
# COMBINE ALL YEARS
# =====================================

combined_results = pd.concat(
    all_results
)

combined_results = (
    combined_results
    .sort_values("date")
    .reset_index(drop=True)
)

combined_trades = pd.concat(
    all_trades
)

combined_trades = (
    combined_trades
    .reset_index(drop=True)
)


# =====================================
# TRUE WALK-FORWARD METRICS
# =====================================

metrics = calculate_metrics(
    combined_results
)

print("\n==============================")
print("FULL WALK-FORWARD METRICS")
print("==============================")

for k, v in metrics.items():

    print(
        f"{k}: {v:.4f}"
    )

print()

print(
    "Total Trades:",
    len(combined_trades)
)

if len(combined_trades) > 0:

    print(
        "Average Trade PnL:",
        combined_trades["pnl"].mean()
    )

    print(
        "Win Rate:",
        (
            combined_trades["pnl"] > 0
        ).mean()
    )

    winning_trades = (
        combined_trades[
            combined_trades["pnl"] > 0
        ]
    )

    losing_trades = (
        combined_trades[
            combined_trades["pnl"] <= 0
        ]
    )

    print(
        "Average Winner:",
        winning_trades["pnl"].mean()
    )

    print(
        "Average Loser:",
        losing_trades["pnl"].mean()
    )

    profit_factor = (
        winning_trades["pnl"].sum()
        /
        abs(
            losing_trades["pnl"].sum()
        )
    )

    print(
        "Profit Factor:",
        profit_factor
    )


print(len(combined_trades))
print(
    combined_trades
    .sort_values("pnl")
    .head(10)
)

# =====================================
# EQUITY CURVE
# =====================================

print("\nPlotting equity curve...")

strategy_equity = (
    combined_results
    .sort_values("date")
)

spy_data = load_data(
    "SPY"
)

spy_data = spy_data[
    spy_data["timestamp"]
    >=
    strategy_equity["date"].min()
]

spy_data = (
    spy_data
    .sort_values("timestamp")
)

spy_data["spy_equity"] = (
    100000
    *
    (
        spy_data["close"]
        /
        spy_data["close"].iloc[0]
    )
)

plt.figure(
    figsize=(12,6)
)

plt.plot(
    strategy_equity["date"],
    strategy_equity["capital"],
    label="Sid Fund Strategy"
)

plt.plot(
    spy_data["timestamp"],
    spy_data["spy_equity"],
    label="SPY Buy & Hold"
)

plt.title(
    "Walk Forward Equity Curve"
)

plt.xlabel("Date")
plt.ylabel("Portfolio Value")

plt.legend()
plt.grid(True)

plt.show()

spy_data = (
    spy_data
    .sort_values("timestamp")
)

spy_data["spy_equity"] = (
    100000
    *
    (
        spy_data["close"]
        /
        spy_data["close"].iloc[0]
    )
)

plt.figure(
    figsize=(12,6)
)

plt.plot(
    strategy_equity["date"],
    strategy_equity["capital"],
    label="Sid Fund Strategy"
)

plt.plot(
    spy_data["timestamp"],
    spy_data["spy_equity"],
    label="SPY Buy & Hold"
)

plt.title(
    "Walk Forward Equity Curve"
)

plt.xlabel("Date")
plt.ylabel("Portfolio Value")

plt.legend()
plt.grid(True)

plt.show()