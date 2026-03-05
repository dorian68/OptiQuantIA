# Backtester

**Text‑to‑strategy backtesting platform.** Describe a trading idea in natural language, generate a Strategy Wizard‑style JSON config, and run a custom backtest engine that outputs metrics, trades, and equity curves.

If you only care about the engine, you can still run it directly with a JSON file. But the differentiator here is the text‑to‑strategy workflow that turns plain English into a runnable backtest.

## Business Overview (What This Project Does)

This project is a strategy research and validation platform. It turns a strategy description (JSON) into a reproducible backtest, then outputs standardized performance and risk metrics that can be reviewed by decision‑makers. It is designed for fast iteration: define rules, run tests, review results, and refine the strategy before any live deployment.

In practice, it helps teams answer business questions like:

- Does this trading idea have a positive edge after costs?
- What is the risk profile (drawdown, volatility, profit factor)?
- How does performance change across timeframes, assets, and regimes?
- Can we communicate the results clearly to stakeholders?

### Typical Users And Use Cases

- **Quant researchers / analysts:** validate hypotheses, compare rule sets, and document results.
- **Portfolio managers / traders:** evaluate strategy viability and risk constraints before live trading.
- **Product teams / client demos:** power interactive strategy builders and showcase results via the playground.
- **Engineering teams:** integrate the backtest engine into automated research workflows.

### Business Outcomes

- Faster research cycles with consistent metrics across strategies.
- Clear, auditable reports for decision‑making and communication.
- Reduced risk of deploying untested strategies.

Note: This is a research and decision‑support tool, not a live trading system.

### Business Workflow (End‑to‑End)

```text
Market Data (CSV / CCXT / yfinance)
          |
          v
Strategy Definition (JSON)
          |
          v
Backtest Engine
          |
          v
Metrics + Trades + Equity Curve
          |
          v
Decision & Iteration (Refine rules, risk, timeframe, assets)
```

This project implements its own backtest engine and signal system. It is not built on top of external backtesting frameworks like Backtrader or Zipline. The core logic lives in `engine/backtest_engine.py`.

## What Libraries Are Used

Backtest logic is custom, but the project uses these libraries:

- `pandas` for data frames and time series.
- `numpy` for numerical operations.
- `pandas-ta` (optional) for indicator calculation.
- `yfinance` for equities/forex data.
- `ccxt` for crypto data.
- `matplotlib` for the equity curve plot.

If `pandas-ta` is not available, the engine uses built-in indicator fallbacks.

## Strategy Universe You Can Trade

Your universe is defined by the data source:

- Crypto via `ccxt` when `market.assetClass` is `crypto`. Default exchange is Binance.
- Equities/forex via `yfinance` when `assetClass` is not `crypto`.
- CSV files for any asset class by passing file paths in `market.assets` or by using `--data` with filenames.

In short, you can backtest any symbol supported by the chosen data source, plus any custom CSV you provide.

Supported timeframes for `yfinance` are:

- `1m`, `5m`, `15m`, `1h`, `4h`, `1d`, `1w`

For `ccxt`, the timeframe string is passed directly to the exchange. Use a timeframe supported by the exchange.

## Execution Model

Understanding how signals become trades is essential for building strategies:

- Indicators and signals are computed on each bar.
- Entry and exit signals are executed on the next bar open. This is done with a one‑bar shift.
- Stop loss and take profit are checked intrabar using `high` and `low`.
- Slippage and spread are applied to entry and exit prices.
- Commission is applied per trade on notional value.

## How To Create A Strategy

A strategy is defined in a JSON config. The main sections are:

- `market`
- `indicators`
- `rules`
- `risk`
- `backtest`
- `objectives`

### Minimal Working Skeleton

```json
{
  "market": {
    "assetClass": "crypto",
    "assets": ["BTC/USDT"],
    "timeframe": "1h"
  },
  "indicators": {
    "indicators": [
      { "name": "MA/EMA", "enabled": true, "params": { "fastPeriod": 20, "slowPeriod": 50 } }
    ]
  },
  "rules": {
    "entryConditions": [
      { "indicator": "MA(20)", "operator": "crosses above", "value": "MA(50)", "logic": "AND" }
    ],
    "exitConditions": [
      { "indicator": "MA(20)", "operator": "crosses below", "value": "MA(50)", "logic": "AND" }
    ],
    "allowShortSelling": false,
    "allowHedging": false
  },
  "risk": {
    "positionSizing": "fixed_percent",
    "maxRiskPerTrade": 2,
    "stopLossType": "percentage",
    "stopLossValue": 5,
    "takeProfitRatio": 2,
    "maxOpenPositions": 3,
    "maxLeverage": 1,
    "maxCorrelation": 0.7
  },
  "backtest": {
    "startDate": "2023-01-01",
    "endDate": "2024-12-31",
    "initialCapital": 10000,
    "commissionPct": 0.1,
    "slippagePct": 0.05,
    "spreadBps": 2
  }
}
```

Run it from the project root:

```bash
python backtest.py --config config/strategy_example.json --output reports
```

**Text To JSON (LangGraph)**
You can generate a strategy JSON from a natural-language description using the LangGraph agent.

```bash
python scripts/text_to_strategy.py --text "Trend following on BTC/USDT 1h using MA 20/50 with 2% risk per trade" --output config/generated_strategy.json
```

Notes:
- Requires `OPENAI_API_KEY` in your environment and the LangGraph dependencies installed.
- The agent fills missing fields with defaults and validates the config before writing.

**Conversational Strategy Builder**
For a multi-turn chat that collects inputs step by step:

```bash
python scripts/strategy_chat.py --output config/generated_strategy.json
```

The agent will ask questions until the strategy is complete (with short pedagogic hints when needed).
Type `generate` to write the JSON.

You can also embed the prompt session in your own code:

```python
from utils.strategy_prompt import StrategyPromptSession

session = StrategyPromptSession()
result = session.step("I want a trend following strategy on BTC/USDT using 1h candles")
print(result.reply)

if session.ready():
    strategy_json = session.to_json()
    print(strategy_json)
```

## Parlant Strategy Playground

This repo includes a FastAPI service that talks to a Parlant agent, extracts a strategy JSON, runs the backtester, and exposes a web playground (chat + JSON + metrics + equity curve).

**Tool Overview**
The flow is:
1. The user chats with the Parlant agent.
2. The API mirrors the conversation into the internal strategy extractor.
3. The extractor produces a valid JSON config for the backtester.
4. The backtester runs and returns performance metrics and the equity curve.
5. The playground UI renders the JSON and results.

**Skills Used**
No Codex skills were required for this module. It was implemented with the repository’s existing code and standard libraries.

**Technical Stack And Methods**
- Parlant SDK for creating the agent and guidelines (`scripts/parlant_server.py`).
- Parlant client for session events and message polling (`api/app.py`).
- FastAPI for the HTTP API and static playground hosting.
- `StrategyPromptSession` for stateful JSON extraction.
- `run_from_config` for synchronous backtest execution inside the API.
- Lightweight SVG chart rendering for the equity curve in the browser.

**How To Get `PARLANT_AGENT_ID`**
Run the Parlant server bootstrap and copy the printed ID:

```bash
python scripts/parlant_server.py
```

The console will print a line like `PARLANT_AGENT_ID=...`. The script starts the Parlant HTTP server on port `8800` by default.

**Installation**
1. Create and activate a virtual environment.
2. Install dependencies.
3. Set environment variables.
4. Start Parlant.
5. Start the API.
6. Open the playground.

Example (Windows PowerShell):
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:OPENAI_API_KEY="YOUR_OPENAI_KEY"
python scripts/parlant_server.py
$env:PARLANT_AGENT_ID="YOUR_AGENT_ID"
uvicorn api.app:app --reload --port 8000
```

Open:
```text
http://localhost:8000
```

**Environment Variables**
- `OPENAI_API_KEY` for JSON extraction and the Parlant OpenAI provider.
- `PARLANT_AGENT_ID` for the Parlant agent.
- `PARLANT_BASE_URL` optional, defaults to `http://localhost:8800`.
- `PARLANT_HOST` optional, defaults to `0.0.0.0` for the Parlant server.
- `PARLANT_PORT` optional, defaults to `8800` for the Parlant server.

**API Endpoints**
`POST /api/sessions` -> create a Parlant session.

`POST /api/sessions/{session_id}/message` -> send a chat message and receive reply + strategy draft.

`POST /api/sessions/{session_id}/backtest` -> run the backtest for the current strategy.

**Command Examples**
Backtest a config:
```bash
python backtest.py --config config/strategy_example.json --output reports
```

Generate JSON from a single prompt:
```bash
python scripts/text_to_strategy.py --text "Trend following on BTC/USDT 1h using MA 20/50 with 2% risk" --output config/generated_strategy.json
```

Interactive strategy chat:
```bash
python scripts/strategy_chat.py --output config/generated_strategy.json
```

Start Parlant + API:
```bash
python scripts/parlant_server.py
uvicorn api.app:app --reload --port 8000
```

**Troubleshooting: Connection Failed**
If the playground shows `Parlant session create failed: All connection attempts failed`, verify:
1. The Parlant server is running and listening on `http://localhost:8800`.
2. If you changed the port, set `PARLANT_BASE_URL` accordingly before starting the API.
3. Confirm the health endpoint:
```bash
curl http://localhost:8800/healthz
```

Sample API call:
```bash
curl -X POST http://localhost:8000/api/sessions
```

## Rules And Conditions

Rules are defined as arrays of conditions. Each condition has:

- `indicator`: left operand, like `MA(20)` or `close`.
- `operator`: one of `crosses above`, `crosses below`, `>`, `<`, `==`.
- `value`: right operand, like `MA(50)` or `50`.
- `logic`: `AND` or `OR` for combining conditions.

You can reference:

- OHLCV columns: `open`, `high`, `low`, `close`, `volume`.
- Indicator shorthand like `MA(20)`, `EMA(50)`, `RSI(14)`, `ATR(14)`, `ADX(14)`, `BBU(20)`, `BBL(20)`, `BBM(20)`.
- Raw column names if you compute them directly.
- Numeric values like `70` or `30`.

### Example Rule Types

Trend following:

```json
"entryConditions": [
  { "indicator": "MA(20)", "operator": "crosses above", "value": "MA(50)", "logic": "AND" }
],
"exitConditions": [
  { "indicator": "MA(20)", "operator": "crosses below", "value": "MA(50)", "logic": "AND" }
]
```

Mean reversion:

```json
"entryConditions": [
  { "indicator": "RSI(14)", "operator": "<", "value": 30, "logic": "AND" }
],
"exitConditions": [
  { "indicator": "RSI(14)", "operator": ">", "value": 50, "logic": "AND" }
]
```

Breakout:

```json
"entryConditions": [
  { "indicator": "close", "operator": ">", "value": "BBU(20)", "logic": "AND" }
],
"exitConditions": [
  { "indicator": "close", "operator": "<", "value": "BBM(20)", "logic": "AND" }
]
```

## Indicators You Can Use

Supported indicator names in config:

- `MA/EMA`, `MA`, `EMA`
- `RSI`
- `MACD`
- `Bollinger Bands`
- `ATR`
- `Stochastic`
- `ADX`
- `VWAP`
- `OBV`

Columns generated by the indicator engine:

- `MA_20`, `MA_50`, `EMA_20`, `EMA_50` for moving averages.
- `RSI_14`
- `MACD_12_26`, `MACD_SIGNAL_12_26`, `MACD_HIST_12_26`
- `BBL_20`, `BBM_20`, `BBU_20`
- `ATR_14`
- `STOCH_K_14`, `STOCH_D_3`
- `ADX_14`
- `VWAP`
- `OBV`

You can reference these columns directly in rules if you want.

## Filters

Filters are optional and applied to signal series:

- `indicators.minVolume` blocks signals when volume is below a threshold.
- `indicators.adxThreshold` blocks signals when `ADX` is below a threshold.

## Short Selling And Hedging

Enable shorts in `rules`:

```json
"allowShortSelling": true,
"shortEntryConditions": [
  { "indicator": "MA(20)", "operator": "crosses below", "value": "MA(50)", "logic": "AND" }
],
"shortExitConditions": [
  { "indicator": "MA(20)", "operator": "crosses above", "value": "MA(50)", "logic": "AND" }
]
```

Hedging controls multiple positions on the same asset:

- `allowHedging: false` means only one open position per asset.
- `allowHedging: true` allows multiple positions on the same asset.

## Risk And Position Sizing

Supported sizing methods:

- `fixed_percent` uses `maxRiskPerTrade` and stop distance.
- `volatility_based` uses rolling return volatility.
- `atr_based` uses ATR when available.
- `kelly_criterion` uses historical trade outcomes.

Stop loss:

- `stopLossType: "percentage"` uses `stopLossValue` as a percent.
- `stopLossType: "atr_multiple"` uses `stopLossValue` as an ATR multiple.

Take profit:

- `takeProfitRatio` is a multiple of the stop distance.

Other controls:

- `maxOpenPositions`
- `maxLeverage`
- `maxCorrelation` compares recent returns between assets to avoid highly correlated entries.

## Backtest Settings

Key fields:

- `startDate`, `endDate`
- `initialCapital`
- `commissionPct`
- `slippagePct`
- `spreadBps`
- `regimes` for regime metrics.
- `minWinRate`, `minProfitFactor`, `minSortinoRatio` to evaluate thresholds.

## Outputs

Outputs are written to the `--output` folder:

- `results.json` with full metrics and trades.
- `equity_curve.csv`
- `trades.csv` if any trades exist.
- `equity_curve.png` if `--plot` is used.

Report fields inside `results.json`:

- `performance` includes returns, drawdown, Sharpe, Sortino, profit factor, win rate.
- `objectives` and `backtestThresholds` show pass/fail based on config.
- `regimeMetrics` if regimes are defined.
- `monteCarlo` is a bootstrap analysis of trade PnL if trades exist.

## Logging

Logging is built in:

```bash
python backtest.py --config config/strategy_example.json --output reports --log-level INFO --log-file reports/backtest.log
```

## CSV Input

You can use CSV files for any asset:

- Put file paths directly in `market.assets`.
- Or pass `--data path/to/csv_folder` and use filenames in `market.assets`.

Expected CSV columns:

- `timestamp` (or a datetime index)
- `open`, `high`, `low`, `close`, `volume`

Common alternative column names are accepted, such as `Date`, `Open`, `High`, `Low`, `Close`, `Volume`.

## Examples: What Strategies Are Possible

This engine can express:

- Trend following using moving averages.
- Mean reversion using RSI or Bollinger bands.
- Breakout strategies with Bollinger bands or price thresholds.
- Momentum and volatility filters using ADX and ATR.
- Long‑only, short‑only, or long/short.
- Multi‑asset portfolios with correlation limits and max positions.

Because rules are based on indicator comparisons, anything that can be expressed as boolean conditions on time series is possible.

## Extending The Engine

To add a new indicator:

- Update `indicators/compute.py` to compute the series.
- Ensure it creates a clear column name.
- Reference it in rules using that column name.

To add a new operator:

- Update `_build_condition` in `signals/rules.py`.
- Implement the logic using pandas Series.

## Development And Tests

Run unit tests:

```bash
python -m unittest discover -s tests
```

## Notes And Limitations

- No partial fills or order types beyond simple market entries/exits.
- No funding rates, borrowing costs, or margin interest.
- Performance metrics are computed from the equity curve without benchmark comparison.
- Regimes are computed from the first asset only.
- The engine assumes clean OHLCV data; data quality issues can impact results.
