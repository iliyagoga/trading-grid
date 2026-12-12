import json
from pathlib import Path

import pandas as pd
import pytest

from src.charting import validate_chart_config
from src.web import create_app


def test_slider_recalculates_from_prefix_and_extends_channel(tmp_path):
    prices = [100, 120, 105, 125, 110, 130, 115, 135, 120, 140, 125, 145,
              50, 200, 40, 210]
    frame = pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=len(prices), freq="h", tz="UTC"),
                          "open": prices, "high": [p + 1 for p in prices], "low": [p - 1 for p in prices], "close": prices})
    cache = tmp_path / "data"
    cache.mkdir()
    frame.to_csv(cache / "BTC-USDT-SWAP_1H_2025-01-01_2025-01-02.csv", index=False)
    cfg = validate_chart_config({
        "data": {"instrument": "BTC-USDT-SWAP", "timeframe": "1H", "start_date": "2025-01-01",
                 "end_date": "2025-01-02", "cache_dir": str(cache), "results_dir": str(tmp_path / "results")},
        "zigzag": {"deviation_mode": "percent", "deviation": 10, "atr_period": 2,
                    "min_bars_between_pivots": 1, "depth": 1},
        "channel": {"min_high_pivots": 3, "min_low_pivots": 3, "max_structure_violations": 1,
                    "equal_pivot_atr_tolerance": 0.2, "max_lookback_bars": None, "view_mode": "CURRENT"},
    })
    client = create_app(cfg).test_client()
    page = client.get("/")
    assert page.status_code == 200
    assert page.text.count('id="selected-chart"') == 1
    assert 'id="build-slider"' in page.text
    assert 'id="forecast-table"' in page.text
    assert 'name="trade_backtest_enabled"' in page.text
    assert 'id="trade-results"' in page.text
    assert 'name="weight_decay"' in page.text
    assert 'name="evaluation_horizon"' in page.text
    assert 'name="depth"' not in page.text
    assert 'name="stability_anchor_count"' not in page.text
    assert 'name="health_healthy_threshold"' not in page.text
    values = {"instrument": "BTC-USDT-SWAP", "timeframe": "1H", "start_date": "2025-01-01",
              "end_date": "2025-01-02", "deviation_mode": "ATR", "deviation": "10", "atr_period": "99",
              "min_bars_between_pivots": "99", "depth": "99", "stability_anchor_count": "99",
              "min_high_pivots": "3", "min_low_pivots": "3",
              "max_structure_violations": "1", "equal_pivot_atr_tolerance": "0.2", "max_lookback_bars": "",
              "view_mode": "CURRENT", "build_period_candles": "12"}
    response = client.post("/recalculate", json=values)
    assert response.status_code == 200
    result = response.json
    assert result["used_candles"] == 12
    assert result["candles"] == 16
    assert result["deviation_mode"] == "percent"
    assert result["atr_period"] == 2
    assert result["depth"] == 1
    assert result["stability_anchor_count"] == 30
    assert len(result["evaluation"]) == 5
    assert result["trade_backtest"]["enabled"]
    for mode in ("risk_reward", "channel_width", "opposite_zone"):
        trades = pd.read_csv(Path(result["chart_png"]).parent / "trade_backtest" / mode / "trades.csv")
        assert trades.empty or trades.entry_index.max() < 12
    assert result["evaluation"][0]["horizon"] == 12
    pivots = pd.read_csv(result["pivot_csv"])
    history = pd.read_csv(result["channel_csv"])
    versions = json.loads(open(result["versions_json"], encoding="utf-8").read())
    assert pivots.confirmed_index.max() < 12
    assert versions and all(v["formed_index"] < 12 for v in versions)
    assert versions[-1]["active_until_index"] == 16
    assert len(history) == 16
    assert history.loc[15, "k_high"] == pytest.approx(history.loc[11, "k_high"])
    assert history.loc[15, "k_low"] == pytest.approx(history.loc[11, "k_low"])
    holding = client.post("/recalculate", json={**values, "trade_holding_study_enabled": "true"})
    assert holding.status_code == 200
    assert holding.json["holding_research"]["enabled"]
    assert len(holding.json["holding_research"]["comparison"]) == 5
    assert Path(holding.json["chart_png"]).parent.joinpath(
        "holding_research", "holding_period_comparison.csv").exists()
    holding_page = client.post("/", data={**values, "trade_holding_study_enabled": "true",
                                           "action": "calculate"})
    assert holding_page.status_code == 200
    assert 'id="holding-results"' in holding_page.text
