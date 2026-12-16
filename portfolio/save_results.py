import json

import pandas as pd
import quantstats as qs

from paths import RESULTS


def save_results(returns: pd.DataFrame, strategy_name: str, config: dict, benchmark: pd.Series | None = None):
    """
    Save a strategy's results to results/<strategy_name>/:
      strategy_returns.parquet  daily returns: net (after costs) and each leg (before costs)
      config.json               the settings that produced them
      report.html               QuantStats performance report of the net returns

    returns: the DataFrame from run_backtest, with a "net" column.
    """
    path = RESULTS / strategy_name
    path.mkdir(parents=True, exist_ok=True)

    returns.to_parquet(path / "strategy_returns.parquet")

    with open(path / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    net = returns["net"].rename(strategy_name)
    qs.reports.html(net, benchmark, output=str(path / "report.html"), title=strategy_name)
    print(f"Results saved to {path}")
