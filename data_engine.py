print("we are running data_engine.py")



import alpaca_trade_api as tradeapi
from datetime import datetime, timedelta
import pandas as pd

from config import API_KEY, SECRET_KEY, BASE_URL


# connect to Alpaca
api = tradeapi.REST(API_KEY, SECRET_KEY, BASE_URL)


def load_data(symbol):
    """
    Load historical OHLCV data from Alpaca
    """

    start = "2000-01-01"
    bars = api.get_bars(
        symbol,
        tradeapi.TimeFrame.Day,
        start=start,
        feed="iex"
    ).df

    # Reset index so timestamp becomes column
    bars = bars.reset_index()

    return bars