from data_engine import load_data
from signal_engine import (
    moving_average_momentum,
    volume_spike_signal,
    zscore_mean_reversion,
    rolling_vwap,
    donchian_breakout,
    sid_signal
)

from portfolio_engine import select_portfolio
from execution_engine import buy_stock, sell_stock, get_positions

import pandas as pd
symbols = [
    "AAPL","NVDA","MSFT","AMD","PLTR","TSLA","LMT","TSM","JPM","IBIT",
    "AMZN","META","GOOGL",
    "AVGO","QCOM","AMAT","LRCX",
    "RTX","NOC","GD",
    "GS","MS","BAC",
    "WMT","COST",
    "CAT","XOM","CVX",
    "SPY","QQQ"
]


all_data = []


print("Loading market data...")

for symbol in symbols:

    data = load_data(symbol)

    data = moving_average_momentum(data)
    data = volume_spike_signal(data)
    data = zscore_mean_reversion(data)
    data = rolling_vwap(data)
    data = donchian_breakout(data)
    data = sid_signal(data)

    data["symbol"] = symbol

    latest_row = data.tail(1)

    all_data.append(latest_row)


dataset = pd.concat(all_data)


print("Selecting portfolio...")

target_symbols = select_portfolio(dataset)

print("Target Portfolio:", target_symbols)


current_positions = get_positions()


# SELL stocks not in portfolio

for symbol in current_positions:

    if symbol not in target_symbols:

        sell_stock(symbol, current_positions[symbol])


# BUY new stocks

capital_per_trade = 20000


for symbol in target_symbols:

    if symbol not in current_positions:

        buy_stock(symbol, capital_per_trade)