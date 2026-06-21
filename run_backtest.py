'''
import pandas as pd
from backtest_engine import BacktestEngine

# load data
data = pd.read_csv("feature_data.csv")

# format dates
data["date"] = pd.to_datetime(data["date"])

# create index
data.set_index(["date", "stock"], inplace=True)

# run backtest
engine = BacktestEngine(data)

results = engine.run()

print(results)
'''