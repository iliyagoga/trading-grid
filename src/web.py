"""Local chart browser and data/calculation controls."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from flask import Flask, render_template_string, request, send_from_directory, url_for

from .charting import TIMEFRAMES, create_chart, download_chart_data, validate_chart_config

PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Grid Charts</title>
<style>body{font:16px system-ui,sans-serif;background:#f5f7fb;color:#182235;margin:0}main{max-width:1150px;margin:35px auto;padding:0 18px}h1{font-size:30px}form,.card{background:white;border:1px solid #dfe5ec;border-radius:12px;padding:20px;margin:18px 0;box-shadow:0 2px 12px #14233a0a}.fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:13px}label{display:flex;flex-direction:column;gap:6px;font-weight:600}input,select{padding:9px;border:1px solid #bec9d6;border-radius:6px;font:inherit}button{background:#1769aa;color:#fff;border:0;border-radius:7px;padding:11px 18px;margin:16px 8px 0 0;font:inherit;cursor:pointer}button.secondary{background:#177e67}.msg{padding:12px;border-radius:8px;background:#dff5e9}.error{background:#ffe5e5}.chart{width:100%;height:auto}a{color:#1769aa}small{color:#526174}</style></head><body><main>
<h1>Графики, ZigZag и трендовый канал</h1><p>Исторические свечи OKX сохраняются в CSV. Расчёт строит канал по подтверждённым экстремумам и сохраняет его историю.</p>
<form method="post"><div class="fields">
<label>Инструмент<input name="instrument" value="{{ cfg.data.instrument }}" required></label>
<label>Таймфрейм<select name="timeframe">{% for tf in timeframes %}<option value="{{tf}}" {% if cfg.data.timeframe==tf %}selected{% endif %}>{{tf}}</option>{% endfor %}</select></label>
<label>Начало (UTC)<input type="date" name="start_date" value="{{cfg.data.start_date}}" required></label>
<label>Конец, не включая (UTC)<input type="date" name="end_date" value="{{cfg.data.end_date}}" required></label>
<label>ZigZag · режим отклонения<select name="deviation_mode"><option value="ATR" {% if cfg.zigzag.deviation_mode=='ATR' %}selected{% endif %}>ATR</option><option value="percent" {% if cfg.zigzag.deviation_mode=='percent' %}selected{% endif %}>Проценты</option></select></label>
<label>ZigZag · deviation (ATR или %)<input type="number" min="0.01" step="0.01" name="deviation" value="{{cfg.zigzag.deviation}}" required></label>
<label>ZigZag · depth, свечей<input type="number" min="1" step="1" name="depth" value="{{cfg.zigzag.depth}}" required></label>
<label>ZigZag · период ATR<input type="number" min="1" step="1" name="atr_period" value="{{cfg.zigzag.atr_period}}" required></label>
<label>ZigZag · свечей между экстремумами<input type="number" min="1" step="1" name="min_bars_between_pivots" value="{{cfg.zigzag.min_bars_between_pivots}}" required></label>
<label>Минимум максимумов<input type="number" min="3" step="1" name="min_high_pivots" value="{{cfg.channel.min_high_pivots}}" required></label>
<label>Минимум минимумов<input type="number" min="3" step="1" name="min_low_pivots" value="{{cfg.channel.min_low_pivots}}" required></label>
<label>Допустимых нарушений структуры<input type="number" min="0" step="1" name="max_structure_violations" value="{{cfg.channel.max_structure_violations}}" required></label>
<label>Допуск равенства, ATR<input type="number" min="0" step="0.01" name="equal_pivot_atr_tolerance" value="{{cfg.channel.equal_pivot_atr_tolerance}}" required></label>
<label>Макс. глубина истории, свечей (пусто — без лимита)<input type="number" min="1" step="1" name="max_lookback_bars" value="{{cfg.channel.max_lookback_bars if cfg.channel.max_lookback_bars is not none else ''}}"></label>
<label>Отображение канала<select name="view_mode"><option value="CURRENT" {% if cfg.channel.view_mode=='CURRENT' %}selected{% endif %}>CURRENT — последняя версия</option><option value="HISTORICAL" {% if cfg.channel.view_mode=='HISTORICAL' %}selected{% endif %}>HISTORICAL — история версий</option></select></label></div>
<button name="action" value="download">Загрузить CSV</button><button class="secondary" name="action" value="calculate">Рассчитать и построить график</button></form>
{% if message %}<p class="msg {% if error %}error{% endif %}">{{message}}{% if csv_link %} <a href="{{csv_link}}">Скачать CSV</a>{% endif %}</p>{% endif %}
<h2>Построенные графики</h2>{% if charts %}{% for chart in charts %}<article class="card"><h3>{{chart.instrument}} · {{chart.timeframe}} · {{chart.start_date}} — {{chart.end_date}}</h3><small>{{chart.deviation_mode|default('percent')}} {{chart.deviation|default(chart.reversal_pct)}} · {{chart.view_mode|default('старый')}} · {{chart.direction|default('', true)}} · свечей: {{chart.candles}} · точек: {{chart.confirmed_pivots}} · версий канала: {{chart.channel_versions|default(0)}}</small><p><a href="{{chart.data_url}}">Данные CSV</a> · <a href="{{chart.pivot_url}}">Точки ZigZag CSV</a>{% if chart.classified_url %} · <a href="{{chart.classified_url}}">Структура CSV</a>{% endif %}{% if chart.channel_url %} · <a href="{{chart.channel_url}}">История канала CSV</a>{% endif %}{% if chart.versions_url %} · <a href="{{chart.versions_url}}">Версии канала JSON</a>{% endif %} · <a href="{{chart.image_url}}">PNG</a></p><img class="chart" src="{{chart.image_url}}" alt="График {{chart.instrument}}"></article>{% endfor %}{% else %}<p>Пока нет графиков. Нажмите «Рассчитать и построить график».</p>{% endif %}
</main></body></html>"""


def create_app(base_cfg: dict) -> Flask:
    app = Flask(__name__)
    cache_dir = Path(base_cfg["data"]["cache_dir"]).resolve()
    charts_dir = (Path(base_cfg["data"]["results_dir"]) / "charts").resolve()

    @app.route("/", methods=["GET", "POST"])
    def index():
        cfg = deepcopy(base_cfg)
        message = None
        error = False
        csv_link = None
        if request.method == "POST":
            try:
                for field in ("instrument", "timeframe", "start_date", "end_date"):
                    cfg["data"][field] = request.form[field].strip()
                cfg["zigzag"]["deviation_mode"] = request.form["deviation_mode"]
                for field in ("deviation", "atr_period", "min_bars_between_pivots", "depth"):
                    cfg["zigzag"][field] = request.form[field]
                for field in ("min_high_pivots", "min_low_pivots", "max_structure_violations", "equal_pivot_atr_tolerance", "max_lookback_bars"):
                    cfg["channel"][field] = request.form[field]
                cfg["channel"]["view_mode"] = request.form["view_mode"]
                validate_chart_config(cfg)
                action = request.form.get("action")
                if action == "download":
                    frame, csv_path = download_chart_data(cfg)
                    message = f"Сохранено {len(frame)} свечей: {csv_path.name}"
                elif action == "calculate":
                    result = create_chart(cfg)
                    csv_path = Path(result["data_csv"])
                    message = f"График построен. Точек ZigZag: {result['confirmed_pivots']}."
                else:
                    raise ValueError("Неизвестная команда")
                csv_link = url_for("data_file", filename=csv_path.name)
            except (ValueError, KeyError, OSError, RuntimeError) as exc:
                message, error = str(exc), True
        charts = []
        for summary_path in sorted(charts_dir.glob("*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                chart = json.loads(summary_path.read_text(encoding="utf-8"))
                folder = summary_path.parent.name
                chart["image_url"] = url_for("chart_file", filename=f"{folder}/chart.png", v=int((summary_path.parent / "chart.png").stat().st_mtime))
                chart["pivot_url"] = url_for("chart_file", filename=f"{folder}/pivots.csv")
                if chart.get("classified_csv"):
                    chart["classified_url"] = url_for("chart_file", filename=f"{folder}/classified_pivots.csv")
                if chart.get("channel_csv"):
                    chart["channel_url"] = url_for("chart_file", filename=f"{folder}/channel_history.csv")
                if chart.get("versions_json"):
                    chart["versions_url"] = url_for("chart_file", filename=f"{folder}/channel_versions.json")
                chart["data_url"] = url_for("data_file", filename=Path(chart["data_csv"]).name)
                charts.append(chart)
            except (ValueError, KeyError, OSError):
                continue
        return render_template_string(PAGE, cfg=cfg, timeframes=TIMEFRAMES, message=message, error=error, csv_link=csv_link, charts=charts)

    @app.get("/data/<path:filename>")
    def data_file(filename: str):
        return send_from_directory(cache_dir, filename, as_attachment=True)

    @app.get("/charts/<path:filename>")
    def chart_file(filename: str):
        return send_from_directory(charts_dir, filename)

    return app
