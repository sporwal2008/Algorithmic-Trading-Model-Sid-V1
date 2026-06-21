import math
from scipy.stats import norm

def black_scholes_call(S, K, T, r, sigma):
    """
    S = Stock Price
    K = Strike Price
    T = Time to Expiry (years)
    r = Risk-Free Rate (decimal)
    sigma = Volatility (decimal)
    """

    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    call_price = (
        S * norm.cdf(d1)
        - K * math.exp(-r * T) * norm.cdf(d2)
    )

    return call_price


def black_scholes_put(S, K, T, r, sigma):

    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    put_price = (
        K * math.exp(-r * T) * norm.cdf(-d2)
        - S * norm.cdf(-d1)
    )

    return put_price


def analyze_option(
    option_type,
    stock_price,
    strike,
    years_to_expiry,
    risk_free_rate,
    volatility,
    market_option_price
):

    if option_type.lower() == "call":
        fair_value = black_scholes_call(
            stock_price,
            strike,
            years_to_expiry,
            risk_free_rate,
            volatility
        )

    elif option_type.lower() == "put":
        fair_value = black_scholes_put(
            stock_price,
            strike,
            years_to_expiry,
            risk_free_rate,
            volatility
        )

    else:
        raise ValueError("option_type must be call or put")

    print(f"Black-Scholes Fair Value: ${fair_value:.2f}")
    print(f"Market Price: ${market_option_price:.2f}")

    diff = market_option_price - fair_value

    if diff > 0:
        print(f"Option appears OVERPRICED by ${diff:.2f}")

    elif diff < 0:
        print(f"Option appears UNDERPRICED by ${abs(diff):.2f}")

    else:
        print("Option appears fairly priced.")


# Example
analyze_option(
    option_type="call",
    stock_price=100,
    strike=110,
    years_to_expiry=1,
    risk_free_rate=0.05,
    volatility=0.30,
    market_option_price=12
)