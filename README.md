# Grid Trading Bot V1 — Backtest

Minimal research baseline for a neutral grid on OKX USDT perpetual swaps. It simulates virtual positions only: there is no authentication, private API, WebSocket, or live order placement.

## Run

Docker is the supported runtime; Python 3.13 is installed in the image. From the project root:

```bash
docker compose build
docker compose run --rm backtest download
docker compose run --rm backtest run
docker compose run --rm backtest study
docker compose run --rm backtest monthly --months 3
docker compose run --rm backtest compound --months 6
docker compose run --rm backtest test
```

## График, ZigZag, трендовый канал и веб-интерфейс

### Торговый бэктест каналов

Команда `python -m src.main trade-backtest --config configs/chart.atom-1h.yaml --start-date 2025-11-24 --end-date 2026-11-24` рассчитывает сделки по уже сформированным сигналам. Вход происходит по открытию следующей свечи; SL и TP рассчитываются по версии канала на момент сигнала и фиксируются при входе. Одновременное касание SL и TP трактуется в пользу SL. Гэп через SL исполняется по открытию свечи с заданным проскальзыванием. Ограничение удержания по умолчанию — 72 свечи.

Три модели TP (`RISK_REWARD`, `CHANNEL_WIDTH`, `OPPOSITE_ZONE`) имеют отдельный капитал и состояние позиции. Параметры находятся в секции `trade_backtest` файла [`configs/chart.atom-1h.yaml`](configs/chart.atom-1h.yaml); в веб-форме есть секция «Торговый бэктест». Выходы по состоянию канала и Trend Health по умолчанию выключены. Ползунок ограничивает и торговый расчёт: будущие сделки после его позиции не показываются.

Результаты сохраняются в `results/charts/<запуск>/trade_backtest/`: общие `backtest_comparison.csv`, `trade_exit_comparison.csv`, `backtest_config.yaml`, а для каждой TP-модели — `trades.csv`, `trades.json`, `skipped_signals.csv`, `equity_curve.csv`, `drawdown.csv`, `backtest_summary.json`, `performance.png`. Конфигурация сохраняет фактически применённую спецификацию инструмента. `instrument_spec: AUTO` запрашивает текущие публичные `tickSz`, `lotSz`, `minSz`, `ctVal` OKX; исторические изменения спецификации не моделируются. Комиссии и проскальзывание в конфиге условные; funding учитывается только при наличии файла с колонками `timestamp,fundingRate` и включённом `enable_funding`. Ликвидация по марже не моделируется.

### Исследование времени удержания

`python -m src.main holding-study --config configs/chart.atom-1h.yaml --start-date 2025-11-24 --end-date 2026-11-24` сравнивает OPPOSITE_ZONE с лимитами 72, 120, 168 и 336 свечей и без временного лимита. У каждого варианта собственный капитал и собственные открытые позиции; остальные параметры одинаковы. Вариант 72 свечи проверяется на точное совпадение сделок с обычным бэктестом. Исследование можно также включить в форме. Переключатель «Продолжения TIMEOUT на графике» показывает гипотетическое продолжение отдельным пунктиром; оно не участвует в расчёте капитала.

Папка `holding_research/` содержит `holding_period_comparison.csv` и JSON, сравнение сделок по `signal_id`, анализ пяти базовых TIMEOUT, кривые капитала, пропущенные сигналы, использованный конфиг и `holding_period_charts.png`. Для сигналов, пропущенных из-за открытой позиции, независимый гипотетический результат вычисляется отдельно и не прибавляется к прибыли стратегии. На последней свече открытая позиция закрывается как `END_OF_DATA` и учитывается отдельно от SL, TP и TIMEOUT. При одновременном касании SL и TP применяется `STOP_FIRST`; на свече выхода неизвестные экстремумы после исполнения не включаются в MFE/MAE. Funding и ликвидация имеют те же ограничения, что в обычном бэктесте.

### Сравнение риска на сделку

`python -m src.main risk-study --config configs/chart.atom-1h.yaml --start-date 2025-11-24 --end-date 2026-11-24` сравнивает риск 1%, 2%, 3%, 4% и 5% для OPPOSITE_ZONE при плече 3× и лимите удержания 72 свечи. Варианты используют одни и те же сигналы и торговые расходы, но ведут независимый капитал. В `risk_research/` сохраняются таблица результатов, сравнение сделок по `signal_id`, кривые капитала, использованные параметры и график. Отчёт показывает фактический начальный риск после округления до контракта и ограничения маржи; он может быть ниже заданного процента. Проскальзывание и гэп способны увеличить реализованный убыток сверх начального риска. Funding и модель ликвидации имеют ограничения, описанные выше.

Канал проходит состояния `SEARCHING → FORMING → CONFIRMED → BREAKOUT_PENDING → COMPLETED`. Пробой и пересечение границ не завершают предварительный канал: его экстремумы продолжают накапливаться, а невалидная геометрия временно скрывается. При переходе в `CONFIRMED` коэффициенты пересчитываются обычной WLS; затем применяется `STABLE_WLS`. Подтверждённый пробой остаётся в `BREAKOUT_PENDING`: новые подтверждённые точки ZigZag продолжают поступать, а возврат цены в канал отменяет пробой. Завершение происходит лишь после устойчивого пробоя вместе с разрушением структуры либо с появлением нового валидного канала, в том числе того же направления. Проверки геометрии настраиваются через `geometry_horizon_bars`, `min_channel_width_atr` и `max_channel_slope_ratio`. Режим `ALL_CHANNELS` показывает сохранённые версии без соединения разных каналов. Ползунок ограничивает расчёт жизненного цикла; будущие свечи используются только для оценки прогноза.

Направление канала теперь проверяется по обеим регрессиям: DOWN не строится при заметном положительном наклоне любой границы, UP — при отрицательном. Небольшой допуск зависит от ATR и длины структуры. При противоречивых экстремумах состояние остаётся SEARCHING; завершённые каналы можно посмотреть в ALL_CHANNELS.

`STABLE_WLS` использует обычную WLS для первой версии канала, затем добавляет штраф за смещение относительно предыдущей версии в контрольных точках от начала структуры до прошлого обновления. Старые точки получают больший вес. Ограничения на сдвиг начала, всего исторического участка и изменение наклона входят в расчёт коэффициентов и нормализуются по ATR на момент обновления. При новой структуре ограничения сбрасываются. В CURRENT отображается одна линия последней версии через всю структуру; её ретроспективный участок отмечен фоном, а прогноз пунктиром. Коэффициенты и метрики каждого обновления сохраняются отдельно. Установите `stability_lambda: 0` и `enable_geometry_constraints: false`, чтобы получить обычную WLS.

Границы канала теперь представлены зонами регрессии. Центральные линии строятся взвешенной регрессией WLS; внутренняя и внешняя границы отстоят от них на толщину, рассчитанную по ATR, остаткам регрессии или максимуму этих величин (`HYBRID`). Толщина фиксируется при создании каждой версии канала. Параметры `zone_mode`, `zone_atr_multiplier`, `residual_metric`, `residual_scale`, `touch_mode` и переключатели отображения находятся в [`configs/chart.yaml`](configs/chart.yaml) и в веб-форме. `channel_versions.json` содержит геометрию, покрытие использованных экстремумов и метрики взаимодействий во время актуальности версии; `forecast_evaluation.csv` содержит метрики замороженных зон после ползунка для всех настроенных горизонтов.

Канал строится по подтверждённым точкам ZigZag. WLS придаёт более новым экстремумам вес `weight_decay ** (N-1-i)`; при `weight_decay: 1` все веса равны. Предварительный канал появляется от 2 максимумов и 2 минимумов (`FORMING`), подтверждённый — от 3+3 (`CONFIRMED`). При каждом новом подтверждении создаётся новая версия; в `channel_versions.json` хранятся коэффициенты, R², взвешенный R², RMSE, точки и веса. Жизненный цикл канала записывается в `channels.json`. Прогноз после позиции ползунка оценивается без обновления коэффициентов на заданных горизонтах; метрики находятся под графиком и в `forecast_evaluation.csv`.

```bash
docker compose run --rm backtest chart --weight-decay 0.9 --build-period-candles 500

Секция `signals` в `configs/chart.yaml` управляет сигналами от Regression Zones. `REJECTION_INNER` подтверждает отскок по внутренней границе зоны, `REJECTION_MID` использует её центр, `REJECTION_CANDLE` проверяет реакцию свечи. Для `CONFIRMED` каналов UP доступны LONG от нижней зоны, для DOWN — SHORT от верхней. По умолчанию касание фиксирует версию канала, доступную до открытия свечи. Сигнал доступен после закрытия свечи подтверждения. Будущие свечи используются только при оценке уже сформированных сигналов.

Под графиком можно сравнить режимы на общей истории каналов и выбрать горизонт оценки. Выгрузки рядом с графиком: `signals.csv`, `signals.json`, `touch_events.csv`, `signal_evaluation.csv`, `signal_comparison.csv` и `signal_comparison.json`. Исследовательский пресет для ATOM 1H запускается командой `python -m src.main chart --config configs/chart.atom-1h.yaml`.

Trend Health и Adaptive Rearm включаются независимо. Health Score объединяет силу структуры, закрытия относительно внешних границ, геометрию и долю успешных завершённых реакций. Для реакции после касания глубина измеряется по закрытию свечи относительно полезной ширины. Закрытие за рабочей зоной имеет приоритет, а истёкшие и незавершённые реакции исключаются из доли успеха. Adaptive Rearm фиксирует дистанцию и версию на свече сигнала, затем проверяет движение от проекции зоны и от цены сигнала. Отчёт сопоставляет четыре варианта по каналу, стороне и свече подтверждения. `filtered_signals.csv` оценивает входы базового варианта, отсутствующие в выбранном сценарии, на тех же горизонтах. `filter_comparison.csv` содержит разбивку по Health-состояниям, `trend_health.csv`, `health_bounces.csv` и `rearm_events.csv` — исходные события и метрики.

Параллельный поиск оценивает допустимые разворотные начала обоих направлений. Сначала проверяются структура, минимумы экстремумов и геометрия. Среди пригодных кандидатов приоритет получает готовый к подтверждению. Внутри одной стадии применяется взвешенная оценка из `channel.candidate_weights`: доля направленных экстремумов, `1/(1+средняя RMSE в ATR)`, доля от целевого числа экстремумов с насыщением, `1/(1+удаление закрытия за зоной в ATR)` и обратное отношение наклонов. R² сохраняется в диагностике. Подтверждённый канал сохраняет своё начало и ранее принятые экстремумы. Пунктир до версии на графике показывает её ретроспективную геометрию, а исторический режим отображает периоды доступности версий.

Команды исследования используют сохранённые свечи и сохраняют конфигурацию каждого прогона рядом с отчётом:

```powershell
python -m src.main discover --config configs/chart.atom-1h.yaml --discovery-mode matrix
python -m src.main discover --config configs/chart.atom-1h.yaml --discovery-mode one_at_a_time
python -m src.main discover --config configs/chart.atom-1h.yaml --discovery-mode combinations --discovery-factors deviation depth
```

`matrix` запускает четыре согласованных варианта допуска сигналов. `one_at_a_time` меняет по одному параметру, `combinations` перебирает сочетания выбранных факторов. `channel_walk_forward.csv` начинается со свечи после формирования каждой версии. `late_confirmation_bars` задаёт окно оценки подтверждений перед завершением. `max_breakout_pending_bars` задаёт необязательный лимит после устойчивого пробоя.
docker compose run --rm backtest compare --evaluation-horizon 24
```

`compare` проверяет 360 сочетаний ATR deviation, depth, WLS/STABLE_WLS, decay и допустимых нарушений на хронологическом потоке подтверждений. Оценка использует только последующие свечи и штрафует ширину канала, отклонение цены и пробои; результаты сохраняются в `results/charts/parameter_comparison.csv`. Строки без достаточного числа завершённых прогнозов оставляются без оценки. Все параметры находятся в [`configs/chart.yaml`](configs/chart.yaml) и доступны через CLI или форму.

Параметры находятся в [`configs/chart.yaml`](configs/chart.yaml): инструмент, даты (конец периода не включается), таймфрейм, отклонение ZigZag (проценты или множитель ATR), период ATR, минимальное число свечей между экстремумами и количество максимумов/минимумов для регрессий. Команда сохраняет свечи в `data/*.csv`, график в `results/charts/*/chart.png`, подтверждённые точки в `pivots.csv`, неизменяемую историю канала по свечам в `channel_history.csv` и сводку в `summary.json`.

```bash
docker compose run --rm backtest chart
docker compose run --rm backtest chart --instrument ETH-USDT-SWAP --timeframe 15m --start-date 2025-01-01 --end-date 2025-02-01 --deviation-mode percent --deviation 3 --depth 2 --min-bars-between-pivots 5 --min-high-pivots 3 --min-low-pivots 3 --build-period-candles 200
docker compose up -d web
```

После запуска откройте [http://localhost:8000](http://localhost:8000). Страница показывает один график, соответствующий текущей форме. Ползунок под ним задаёт число свечей от начала графика для расчёта ZigZag и канала; при перемещении выполняется пересчёт. Более поздние свечи остаются видимыми, а последняя версия канала продолжается до конца без обновления коэффициентов. Пустое значение `build_period_candles` в YAML означает весь график; в CLI задайте `--build-period-candles N`. `depth` — минимум свечей от экстремума до его подтверждения; `min_bars_between_pivots` — расстояние между соседними экстремумами. Без Docker: `python -m src.main chart` и `python -m src.main serve`; установите зависимости из `requirements.txt`.

Канал использует все подтверждённые экстремумы в актуальной структуре: предварительный от двух максимумов и двух минимумов, подтверждённый от трёх и трёх. Метки HH/HL/LH/LL/EQH/EQL относительно предыдущей точки того же типа записываются в `classified_pivots.csv`; равенство определяется допуском в долях ATR на свече подтверждения. Начало восходящей структуры — разворотный LOW, за которым подтверждены HH и HL; для нисходящей структуры используется зеркальная последовательность HIGH → LL → LH. Первый доступный экстремум не принимается автоматически за начало. `max_structure_violations` действует только после подтверждения направления, `max_lookback_bars` при необходимости ограничивает поиск. При новом подтверждении обе регрессии пересчитываются по всем точкам структуры. Версии с началом структуры, направлением, коэффициентами, R², RMSE, количеством и списками точек сохраняются в `channel_versions.json`; история значений по свечам — в `channel_history.csv`. `--channel-view CURRENT` показывает последнюю актуальную версию от начала структуры до последней свечи; `--channel-view HISTORICAL` показывает версии отдельными отрезками только на интервалах их актуальности. Режим и параметры доступны также на веб-странице.

ZigZag, как в первоначальном варианте, ищет экстремумы по ценам закрытия и подтверждает разворот закрытием текущей свечи. Начальная конфигурация графика использует ATR-отклонение 5, depth=10 и расстояние между экстремумами 5 свечей. ATR — простое среднее истинного диапазона за последние `atr_period` свечей, доступное только после прогрева. Точка появляется лишь при подтверждении, а `confirmed_at` в CSV показывает его время. Регрессии строятся независимо по всем подтверждённым точкам актуальной структуры каждого типа; X — индекс свечи экстремума. Каждая строка истории канала рассчитана только из доступных на тот момент точек. Если верхняя граница ниже нижней, строка помечается невалидной и границы не выводятся. На итоговом историческом графике ZigZag соединяет свечи экстремумов; это ретроспективное отображение подтверждённых точек, а не их доступность в момент экстремума. График также показывает свечи, обе границы канала, заливку валидной области и последние наклоны/R². Торговых сигналов здесь нет.

Use a different YAML file or instrument/model with:

```bash
docker compose run --rm backtest download --config /app/configs/default.yaml --instrument ETH-USDT-SWAP
docker compose run --rm backtest run --config /app/configs/default.yaml --instrument ETH-USDT-SWAP
docker compose run --rm backtest run --config /app/configs/default.yaml --instrument BTC-USDT-SWAP --model low_first
docker compose run --rm backtest study --config /app/configs/default.yaml --instrument BTC-USDT-SWAP --factor lookback_hours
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

Each model directory includes `summary.json`, `trades.csv`, `grid_cycles.csv`, `equity.csv`, `config_used.yaml`, and PNG charts for equity, drawdown, price/grid/fills, cumulative PnL, and cycle PnL distribution. Summary metrics separate gross and net in-grid PnL from forced breakout liquidation PnL, including the total negative forced-close PnL, fees, funding, average grid duration, mean count of profitable in-grid closes per breakout cycle, cycle win rate, and the other standard backtest metrics.

`study` runs an initial one-factor-at-a-time parameter sensitivity matrix. It varies the configured lookback hours, interval count, boundary extension percentage, cooldown minutes, and analysis timeframe independently from the baseline; all execution-path models are included. Results go to `results/<instrument>/parameter_study/parameter_study.csv` and `.json`; `parameter_study_summary.csv` groups each setting and shows mean/min/max across the three execution models. `study_design.json` describes the baseline and method. Use `--factor` or `--model` to limit the run. The matrix is a sensitivity study, not a jointly optimized parameter search.

`monthly --months 3` runs January, February, and March 2025 independently with fresh initial capital each month, then runs the full three-month period continuously with capital carried between months. It compares the baseline against the January research candidate configured per instrument in `research.monthly_candidates`, using all three execution models. Detailed, model-aggregated, and continuous-period CSV files are written under `results/<instrument>/monthly_2025-01_to_2025-03*.csv`.

`compound --months 6` runs January through June 2025 continuously. Reinvestment scales each new cycle's target order notional by current realized capital / initial capital; the target remains fixed within the cycle and the exchange lot size still rounds the actual contract count. Monthly returns are calculated from month-end marked equity without closing positions at month boundaries. Monthly trade PnL is attributed to the exit month; fees and funding are attributed to their actual event month, so these components need not add to a month's equity change when a position crosses a month boundary. It writes monthly equity, trade metrics, and overall strategy metrics to `results/<instrument>/compound_2025-01_to_2025-06*.csv`.

## Data source and known limits

The downloader uses the public OKX V5 `GET /api/v5/market/history-candles`, `GET /api/v5/public/market-data-history` module 3 for funding archives, `GET /api/v5/public/funding-rate-history` fallback, and `GET /api/v5/public/instruments`. It filters to confirmed bars, sorts UTC timestamps, drops duplicates, retries transient HTTP/API failures, paginates at documented limits, and caches CSVs. The official candle API returns up to 300 records per request and documents completed-candle `confirm=1`; the ordinary funding history endpoint covers only up to three months. See [OKX V5 API documentation](https://www.okx.com/docs-v5/en/) and [OKX historical data](https://www.okx.com/historical-data).

Backtest results are sensitive to fill-at-touch assumptions, no queue/volume model, intrabar path ambiguity, current rather than historical contract specifications, and funding archive coverage. Inspect warnings and cached CSV coverage before comparing instruments.


