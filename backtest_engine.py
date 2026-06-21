import pandas as pd

from ml_engine import (
    load_model,
    predict_expected_return
)

HOLD_DAYS = 5
MAX_HOLD_DAYS = 20

TOP_N = 5

INITIAL_CAPITAL = 100000

COMMISSION_RATE = 0.001
SLIPPAGE_RATE = 0.001

STOP_LOSS = 0.08

MIN_EXPECTED_RETURN = 0.01


def run_backtest(
    dataset,
    starting_capital=100000
):

    model = load_model()

    df = dataset.copy()

    df["expected_return"] = (
        predict_expected_return(
            model,
            df
        )
    )

    df["expected_return"] = (
        df.groupby("symbol")["expected_return"]
        .shift(1)
    )

    df = df.dropna(
        subset=["expected_return"]
    )

    print("\nExpected Return Distribution")
    print(
        df["expected_return"]
        .describe()
    )

    df = df.sort_values(
        "timestamp"
    )

    cash = starting_capital

    equity_curve = []
    trade_log = []
    open_positions = []

    unique_dates = sorted(
        df["timestamp"].unique()
    )

    for date in unique_dates:

        today_data = df[
            df["timestamp"] == date
        ]

        remaining_positions = []

        for pos in open_positions:

            symbol = pos["symbol"]

            price_row = today_data[
                today_data["symbol"] == symbol
            ]

            if price_row.empty:
                remaining_positions.append(pos)
                continue

            market_price = (
                price_row["close"]
                .values[0]
            )

            hold_period = (
                date - pos["entry_date"]
            ).days

            stop_hit = (
                market_price
                <=
                pos["stop_price"]
            )

            max_hold_reached = (
                hold_period
                >=
                MAX_HOLD_DAYS
            )

            if stop_hit or max_hold_reached:

                exit_price = (
                    market_price
                    * (1 - SLIPPAGE_RATE)
                )

                gross_sale = (
                    exit_price
                    * pos["shares"]
                )

                commission = (
                    gross_sale
                    * COMMISSION_RATE
                )

                net_sale = (
                    gross_sale
                    - commission
                )

                cash += net_sale

                pnl = (
                    net_sale
                    - pos["cost_basis"]
                )

                trade_log.append({

                    "symbol":
                        symbol,

                    "entry_date":
                        pos["entry_date"],

                    "exit_date":
                        date,

                    "entry_price":
                        pos["entry_price"],

                    "exit_price":
                        exit_price,

                    "shares":
                        pos["shares"],

                    "pnl":
                        pnl,

                    "expected_return":
                        pos["expected_return"],

                    "exit_reason":
                        (
                            "STOP_LOSS"
                            if stop_hit
                            else "MAX_HOLD"
                        )

                })

            else:

                remaining_positions.append(
                    pos
                )

        open_positions = (
            remaining_positions
        )

        available_slots = (
            TOP_N
            - len(open_positions)
        )

        if (
            available_slots > 0
            and cash > 0
        ):

            ranked = (
                today_data[
                    today_data[
                        "expected_return"
                    ]
                    >=
                    MIN_EXPECTED_RETURN
                ]
                .sort_values(
                    "expected_return",
                    ascending=False
                )
            )

            candidates = ranked.head(
                available_slots
            )

            if len(candidates) > 0:

                allocation = (
                    cash
                    / len(candidates)
                )

                for _, row in (
                    candidates.iterrows()
                ):

                    symbol = row["symbol"]

                    if any(
                        p["symbol"] == symbol
                        for p in open_positions
                    ):
                        continue

                    market_price = (
                        row["close"]
                    )

                    entry_price = (
                        market_price
                        * (
                            1
                            + SLIPPAGE_RATE
                        )
                    )

                    shares = (
                        allocation
                        / entry_price
                    )

                    gross_cost = (
                        shares
                        * entry_price
                    )

                    commission = (
                        gross_cost
                        * COMMISSION_RATE
                    )

                    total_cost = (
                        gross_cost
                        + commission
                    )

                    if total_cost > cash:
                        continue

                    cash -= total_cost

                    open_positions.append({

                        "symbol":
                            symbol,

                        "entry_date":
                            date,

                        "entry_price":
                            entry_price,

                        "shares":
                            shares,

                        "cost_basis":
                            total_cost,

                        "expected_return":
                            row[
                                "expected_return"
                            ],

                        "stop_price":
                            (
                                entry_price
                                *
                                (
                                    1
                                    - STOP_LOSS
                                )
                            )

                    })

        portfolio_value = cash

        for pos in open_positions:

            symbol = pos["symbol"]

            price_row = today_data[
                today_data["symbol"]
                == symbol
            ]

            if not price_row.empty:

                current_price = (
                    price_row["close"]
                    .values[0]
                )

                portfolio_value += (
                    current_price
                    * pos["shares"]
                )

        equity_curve.append({

            "date":
                date,

            "capital":
                portfolio_value,

            "cash":
                cash,

            "open_positions":
                len(open_positions)

        })

    equity_curve = pd.DataFrame(
        equity_curve
    )

    trade_log = pd.DataFrame(
        trade_log
    )

    return (
        equity_curve,
        trade_log
    )