import numpy as np



def calculate_metrics(results, target_annual=0.0):

    equity = results["capital"]

    returns = equity.pct_change().dropna()

    # total return
    total_return = equity.iloc[-1] / equity.iloc[0] - 1

    # annualized return
    annual_return = (1 + total_return) ** (252 / len(returns)) - 1

    # volatility
    volatility = returns.std() * np.sqrt(252)

    # sharpe ratio
    sharpe = annual_return / volatility if volatility != 0 else 0

    # Sortino ratio (uses downside deviation relative to a target annual return)
    target_daily = target_annual / 252
    excess = returns - target_daily
    negative_exc = excess[excess < 0]
    if len(negative_exc) > 0:
        downside_std = np.sqrt((negative_exc ** 2).mean()) * np.sqrt(252)
    else:
        downside_std = 0.0

    sortino = (annual_return - target_annual) / downside_std if downside_std != 0 else 0

    # max drawdown
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1
    max_drawdown = drawdown.min()

    metrics = {
        "Total Return": total_return,
        "Annual Return": annual_return,
        "Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Max Drawdown": max_drawdown
    }

    return metrics




from data_engine import load_data


def benchmark_return(symbol, year):

    data = load_data(symbol)

    data["year"] = data["timestamp"].dt.year

    year_data = data[data["year"] == year]

    if len(year_data) == 0:
        return None

    start_price = year_data.iloc[0]["close"]
    end_price = year_data.iloc[-1]["close"]

    return end_price / start_price - 1