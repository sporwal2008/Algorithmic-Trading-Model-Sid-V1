import alpaca_trade_api as tradeapi
from config import API_KEY, SECRET_KEY, BASE_URL


api = tradeapi.REST(API_KEY, SECRET_KEY, BASE_URL)


def get_positions():

    positions = api.list_positions()

    current_positions = {}

    for p in positions:
        current_positions[p.symbol] = float(p.qty)

    return current_positions


def buy_stock(symbol, dollar_amount):

    latest_trade = api.get_latest_trade(symbol)
    price = latest_trade.price

    qty = int(dollar_amount / price)

    if qty <= 0:
        return

    print(f"BUY {symbol} qty={qty}")

    api.submit_order(
        symbol=symbol,
        qty=qty,
        side="buy",
        type="market",
        time_in_force="day"
    )


def sell_stock(symbol, qty):

    print(f"SELL {symbol} qty={qty}")

    api.submit_order(
        symbol=symbol,
        qty=qty,
        side="sell",
        type="market",
        time_in_force="day"
    )