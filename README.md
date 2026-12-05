# Grid Trading Bot V1 — Backtest

Minimal research baseline for a neutral grid on OKX USDT perpetual swaps. It simulates virtual positions only: there is no authentication, private API, WebSocket, or live order placement.

## Run

Docker is the supported runtime; Python 3.13 is installed in the image. From the project root:

```bash
docker compose build
docker compose run --rm backtest download
docker compose run --rm backtest run
docker compose run --rm backtest test
```

Use a different YAML file or instrument/model with:

```bash
docker compose run --rm backtest download --config /app/configs/default.yaml --instrument ETH-USDT-SWAP
docker compose run --rm backtest run --config /app/configs/default.yaml --instrument ETH-USDT-SWAP
docker compose run --rm backtest run --config /app/configs/default.yaml --instrument BTC-USDT-SWAP --model low_first
```

`download` also runs automatically when required cache files are missing. Compose persists `data/`, `results/`, and `configs/` on the host. A run writes per-instrument/per-model folders under `results/`, plus a comparison JSON/CSV.

## Algorithm and timing

The grid is built once at a cycle start from the last `lookback_candles` completed 5-minute bars strictly earlier than the current 1-minute bar. The high and low define `grid_count` intervals and `grid_count + 1` tick-rounded levels. Grid bounds stay fixed until a strict range breakout. Resting long entries are below the cycle-start price and short entries above it. A fill creates a neighboring-level maker exit; closing restores that level's entry. A level cannot open a second position before its position is closed. Positions can coexist on both sides. Position quantities are rounded down to the current public instrument lot/minimum size and grid prices to its current tick size.

All 1-minute bars are processed sequentially. The two explicit OHLC path assumptions are Open→High→Low→Close and Open→Low→High→Close. `conservative` visits the adverse extreme first based on the currently larger side of the open book (ties choose high first); this is a reproducible stress convention, not a reconstruction of actual trades. Orders that existed before a gap and are crossed by the new open are filled at that open. Orders created during a minute can only fill at later path events, never on a segment that has already passed their price. A touch is treated as a fill, without queue position or volume modeling; therefore actual maker fill probability can be lower. A breakout at the open closes at the open; an intrabar breakout closes at the crossed boundary. Taker close fees and adverse configured slippage are applied to liquidation. Open positions are force-closed on the final bar.

Funding settles only at timestamps represented in the funding file. Positive rates are charged to longs and credited to shorts. The application prefers OKX module-3 historical funding archives and falls back to the public funding history endpoint. It warns when the range is incomplete; missing rates are assumed zero, which can materially distort results. The regular funding history endpoint only provides up to three months, while archive availability varies by instrument and date.

Cash/equity carry across cycles; margin is reserved against notional/leverage and new entries are rejected when available equity cannot cover margin plus entry fee. Fees in YAML are research assumptions and are not represented as current OKX fee tiers. Contract multiplier/value, lot/minimum size, and tick size come from the current public instrument specification; historical changes to these rules are not modeled. Initial capital is USDT, and this baseline is intended for linear USDT swaps.

Because OHLC data lacks trade-level sequencing, intrabar order is ambiguous. Results from the two path modes are bounds under the stated assumptions, not exchange-replay results. The event loop is designed to avoid look-ahead: grid construction uses completed past 5-minute candles, while execution only uses the current and prior 1-minute bars. Missing candles are reported on download; the simulator does not synthesize replacement bars.

## Configuration

`configs/default.yaml` contains the initial research parameters. `start_date` is inclusive and `end_date` exclusive. A lookback warm-up is fetched before the configured start date. All fees, funding toggle, execution models, capital, leverage, notional, grid range and cooldown are configurable. Defaults are not optimized or recommended trading settings.

## Outputs

Each model directory includes `summary.json`, `trades.csv`, `grid_cycles.csv`, `equity.csv`, `config_used.yaml`, and PNG charts for equity, drawdown, price/grid/fills, cumulative PnL, and cycle PnL distribution. Summary metrics separate in-grid realized PnL from forced breakout liquidation PnL and include capital, fees, funding, drawdown, daily Sharpe, trade/cycle win rates, counts, cycle duration, position count, and capital utilization.

## Data source and known limits

The downloader uses the public OKX V5 `GET /api/v5/market/history-candles`, `GET /api/v5/public/market-data-history` module 3 for funding archives, `GET /api/v5/public/funding-rate-history` fallback, and `GET /api/v5/public/instruments`. It filters to confirmed bars, sorts UTC timestamps, drops duplicates, retries transient HTTP/API failures, paginates at documented limits, and caches CSVs. The official candle API returns up to 300 records per request and documents completed-candle `confirm=1`; the ordinary funding history endpoint covers only up to three months. See [OKX V5 API documentation](https://www.okx.com/docs-v5/en/) and [OKX historical data](https://www.okx.com/historical-data).

Backtest results are sensitive to fill-at-touch assumptions, no queue/volume model, intrabar path ambiguity, current rather than historical contract specifications, and funding archive coverage. Inspect warnings and cached CSV coverage before comparing instruments.
