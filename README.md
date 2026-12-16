# Factor Research

A small Python framework for backtesting systematic equity factor strategies on any market that EODHD covers.
The first factor is momentum, and the same code runs on the US market or on Nasdaq Helsinki by changing one line of config.

The project aims to be simple and to avoid common backtest biases:

- **No survivorship bias:** the ticker list includes delisted stocks, not just today's survivors.
- **No look-ahead bias:** the universe is decided point-in-time from information available the day before, and factor scores use only past prices.
- **Weights drift realistically:** between rebalances, weights drift with prices instead of being reset every day.

## Workflow

```text
config/settings.yaml
   │  strategy: market, universe rules, factor, portfolio settings
   ▼
1. Market data      data/<market>/        downloaded once, then loaded from disk
2. Universe         build_universe()      which stocks were tradable on each date
3. Factor scores    calculate_momentum()  computed in memory, only for eligible stocks
4. Backtest         run_backtest()        top-N portfolio, periodic rebalance
5. Results          results/<strategy>/   returns, config snapshot, QuantStats report
```

All of this runs with one command:

```bash
python run_pipeline.py momentum_fi
```

## Project structure

```text
FactorResearch/
├── run_pipeline.py          entry point: runs one strategy end to end
├── paths.py                 every file location in one place
├── config/settings.yaml     markets and strategies
├── data/
│   ├── loader.py            EODHD downloads + cache (ticker lists, prices, volume)
│   ├── universe.py          point-in-time universe rules
│   └── <market>/            cached data, e.g. data/HE/, data/US/ (not in git)
├── factors/
│   └── momentum.py          factor scores
├── portfolio/
│   ├── construction.py      weighting schemes and drifting-weight returns
│   ├── backtest.py          rebalancing loop
│   └── save_results.py      writes results/<strategy>/
└── results/<strategy>/      strategy_returns.parquet, config.json, report.html
```

## Setup

1. Create a virtual environment and install the dependencies (Windows):
   ```bash
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
2. Put your EODHD API key in `~/.secrets/api_keys.env`, outside the project, so it can never be committed:
   ```text
   EODHD_API_TOKEN=your_key_here
   ```

## Running

```bash
python run_pipeline.py momentum_fi            # uses cached data if present, downloads it otherwise
python run_pipeline.py momentum_us --refresh  # re-downloads the market's data first
```

The first run for a market downloads the full price history of every stock ever listed there. For the US that is a large, slow download; Helsinki is quick.
Later runs read from `data/<market>/`. Use `--refresh` after changing a market's `exchanges` rule or when you want newer prices.

## Configuration

`config/settings.yaml` has two sections.

**`markets`** define *which instruments to download* for each EODHD exchange code. These are static filters only:

```yaml
markets:
  US:
    exchanges: ["NYSE", "NASDAQ", "NYSE MKT"]   # drops OTC stocks
  HE:
    exchanges: null                             # keep everything
```

All markets also keep only rows with `Type == "Common Stock"` and an ISIN.

**`strategies`** define *what to test*:

```yaml
strategies:
  momentum_fi:
    market: HE
    universe: {top_n: 50, min_traded_value: 1000000, min_price: 5, min_history: 252}
    factor: momentum
    n_positions: 10
    weighting: rank          # equal | rank
    rebalance_freq: ME        # pandas frequency, ME = month end
    side: long_only           # long_only | long_short | short_only
    cost_bps: 25              # one-way trading cost in basis points, 0 = none
    start_date: "2016-01-01"
    benchmark: "OMXHGI.INDX"  # EODHD supported ticker 
```

The universe rules are re-checked every day using the previous day's data:

| Rule | Meaning |
|---|---|
| `top_n` | keep the N most traded stocks that pass the other rules (`null` = no limit) |
| `min_traded_value` | median daily close × volume over ~3 months, in local currency |
| `min_price` | minimum raw close, in local currency |
| `min_history` | trading days of history required, so the factor can be computed |

To add a strategy, add a block under `strategies`. To add a market, add its EODHD exchange code under `markets`.

## Method

**Momentum score:** the return from 12 months ago to 1 month ago (the last month is skipped because short-term returns tend to reverse), divided by the stock's daily volatility over the past year. Scores are then standardised across the eligible stocks on each date.

**Portfolio:** on the last trading day of each period, buy the `n_positions` highest-scoring stocks at the close, weighted equally or by rank (where `rank` gives the best stock the largest weight). Hold them without rebalancing until the next rebalance date. A stock with no price on a day contributes a 0% return, so its position keeps its last value.

**Long, short or both (`side`):** `long_only` buys the best stocks. `short_only` shorts the `n_positions` worst stocks, using the same weighting on the negated scores (with `rank`, the worst stock gets the largest short). `long_short` holds both: 100% long and 100% short per unit of capital, so the return is roughly long-leg return minus short-leg return and the market's direction mostly cancels out. If fewer than 2 × `n_positions` stocks are eligible, both sides are cut to half of the eligible stocks so no stock is held long and short at once. The results file has the net return (after costs) and each leg on its own (before costs), which shows whether the return comes from the winners, the losers, or both.

**Transaction costs:** at each rebalance, turnover is the sum of absolute differences between the drifted weights just before the rebalance and the new target weights (buying a full portfolio from cash = 100%). The cost is turnover × `cost_bps` and is deducted from the first day's return of the period. A stock that stays in the portfolio only pays for its small top-up or trim. The run prints the yearly turnover and the yearly cost drag.

## Results

Each run writes `results/<strategy>/`:

- `strategy_returns.parquet`: daily returns. Column `net` is the strategy after costs; `long` and `short` are each leg on its own, before costs
- `config.json`: the exact strategy and market settings used
- `report.html`: QuantStats performance report

### Example results

- Above configurated startegy produced equity curve shown below

![Momentum FI equity curve.png](docs/equity_curve_example.png)
- This strategy backtest with Finnish stock data produced CAGR of 11.05% vs. 9.15% for benchmark before trading costs.
- Returns came with higher volatility of 18.48 % vs. 16.63 % and bigger max drawdown of 41.2 % vs. 36.04 % compared to benchmark
- Because of smallish excess return compared to volatility and missing trading costs this is not strong proof for strategy yet. 

## Known limitations

- **Simple cost model:** one flat cost rate per strategy. Real costs vary with stock liquidity, trade size and time; small, thinly traded stocks cost more than the average rate.
- **No data cleaning** beyond the universe filters. Extreme returns from bad ticks or split errors are not removed.
- **Delistings are treated as 0% returns** after the last price. A bankruptcy, which in reality is close to −100%, is therefore treated too kindly for longs, and too harshly for shorts (the short's best outcome is missed).
- **Shorting is idealised:** no borrow fees, no margin, no interest on cash, and every stock is assumed shortable. In practice many small Finnish stocks are expensive or impossible to borrow, so short-side results are optimistic.
- **Momentum crashes:** long-short momentum can lose heavily in sharp market rebounds, when the beaten-down losers it is short rise the most.
- **Reused tickers:** when an old and a new company share a ticker, EODHD has only one price series, and only one listing row is kept.
- **Downloads that fail are skipped** (listed in `data/<market>/failed_tickers.json`). If many delisted stocks fail, some survivorship bias remains.

## Ideas for later

- More factors (value, quality, low volatility) and multi-factor portfolios
- Benchmark comparison (an equal-weight universe portfolio, or a market index)
- Cost per stock based on its liquidity, instead of one flat rate
- Portfolio size as a fraction of the universe, for fairer comparisons between markets
- A few `pytest` tests for the weighting and universe functions
