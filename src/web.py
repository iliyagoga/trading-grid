"""Local UI showing one chart chosen by the current form."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_from_directory, url_for

from .charting import TIMEFRAMES, create_chart, download_chart_data, validate_chart_config

PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Grid Charts</title>
<style>body{font:16px system-ui,sans-serif;background:#f5f7fb;color:#182235;margin:0}main{max-width:1150px;margin:35px auto;padding:0 18px}h1{font-size:30px}form,.card{background:white;border:1px solid #dfe5ec;border-radius:12px;padding:20px;margin:18px 0;box-shadow:0 2px 12px #14233a0a}.fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:13px}label{display:flex;flex-direction:column;gap:6px;font-weight:600}input,select{padding:9px;border:1px solid #bec9d6;border-radius:6px;font:inherit}button{background:#1769aa;color:#fff;border:0;border-radius:7px;padding:11px 18px;margin:16px 8px 0 0;font:inherit;cursor:pointer}button.secondary{background:#177e67}.msg{padding:12px;border-radius:8px;background:#dff5e9}.error{background:#ffe5e5}.chart{width:100%;height:auto}a{color:#1769aa}small{color:#526174}.slider{width:100%;box-sizing:border-box}.sliderrow{display:flex;justify-content:space-between;align-items:center;gap:12px}</style></head><body><main>
<h1>График, ZigZag и трендовый канал</h1><p>Расчёт использует свечи от начала графика до позиции ползунка. Остальные свечи видны; границы канала продолжаются по последним коэффициентам.</p>
<form id="chart-form" method="post"><input type="hidden" name="build_period_candles" id="build-period-field" value="{{cfg.channel.build_period_candles or ''}}"><div class="fields">
<label>Инструмент<input name="instrument" value="{{cfg.data.instrument}}" required></label>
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
<label>Макс. глубина истории, свечей<input type="number" min="1" step="1" name="max_lookback_bars" value="{{cfg.channel.max_lookback_bars if cfg.channel.max_lookback_bars is not none else ''}}"></label>
<label>Отображение канала<select name="view_mode"><option value="CURRENT" {% if cfg.channel.view_mode=='CURRENT' %}selected{% endif %}>CURRENT — последняя версия</option><option value="HISTORICAL" {% if cfg.channel.view_mode=='HISTORICAL' %}selected{% endif %}>HISTORICAL — история версий</option></select></label></div>
<button name="action" value="download">Загрузить CSV</button><button class="secondary" name="action" value="calculate">Рассчитать и построить график</button></form>
{% if message %}<p class="msg {% if error %}error{% endif %}">{{message}}{% if csv_link %} <a href="{{csv_link}}">Скачать CSV</a>{% endif %}</p>{% endif %}
{% if chart %}<article class="card" id="selected-chart"><h2>{{chart.instrument}} · {{chart.timeframe}} · {{chart.start_date}} — {{chart.end_date}}</h2><p><a id="data-link" href="{{chart.data_url}}">Данные CSV</a> · <a id="pivot-link" href="{{chart.pivot_url}}">ZigZag CSV</a> · <a id="channel-link" href="{{chart.channel_url}}">История канала CSV</a> · <a id="versions-link" href="{{chart.versions_url}}">Версии JSON</a> · <a id="image-link" href="{{chart.image_url}}">PNG</a></p><img id="chart-image" class="chart" src="{{chart.image_url}}" alt="График {{chart.instrument}}">
<div class="sliderrow"><strong>Период построения: <span id="candle-count">{{chart.used_candles}}</span> из {{chart.candles}} свечей</strong><small id="slider-status"></small></div>
<input class="slider" id="build-slider" type="range" min="1" max="{{chart.candles}}" value="{{chart.used_candles}}" aria-label="Количество свечей для расчёта"></article>
<script>const slider=document.getElementById('build-slider'),hidden=document.getElementById('build-period-field'),count=document.getElementById('candle-count'),status=document.getElementById('slider-status'),form=document.getElementById('chart-form');let timer=null,busy=false,pending=false;
async function recalculate(){if(busy){pending=true;return}busy=true;const wanted=slider.value;status.textContent='Пересчёт…';try{const payload=Object.fromEntries(new FormData(form));payload.build_period_candles=wanted;const response=await fetch('/recalculate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const result=await response.json();if(!response.ok)throw Error(result.error||'Ошибка расчёта');if(slider.value===wanted){document.getElementById('chart-image').src=result.image_url;document.getElementById('image-link').href=result.image_url;document.getElementById('pivot-link').href=result.pivot_url;document.getElementById('channel-link').href=result.channel_url;document.getElementById('versions-link').href=result.versions_url;status.textContent='Готово'}}catch(error){status.textContent=error.message}finally{busy=false;if(pending){pending=false;recalculate()}}}
slider.addEventListener('input',()=>{hidden.value=slider.value;count.textContent=slider.value;clearTimeout(timer);timer=setTimeout(recalculate,300)});</script>{% endif %}
</main></body></html>"""


def create_app(base_cfg: dict) -> Flask:
    app = Flask(__name__)
    cache_dir = Path(base_cfg["data"]["cache_dir"]).resolve()
    charts_dir = (Path(base_cfg["data"]["results_dir"]) / "charts").resolve()

    def config_from(values) -> dict:
        cfg = deepcopy(base_cfg)
        for field in ("instrument", "timeframe", "start_date", "end_date"):
            cfg["data"][field] = str(values[field]).strip()
        for field in ("deviation_mode", "deviation", "atr_period", "min_bars_between_pivots", "depth"):
            cfg["zigzag"][field] = values[field]
        for field in ("min_high_pivots", "min_low_pivots", "max_structure_violations", "equal_pivot_atr_tolerance", "max_lookback_bars", "view_mode", "build_period_candles"):
            cfg["channel"][field] = values.get(field, "")
        return validate_chart_config(cfg)

    def chart_payload(result: dict) -> dict:
        folder = Path(result["chart_png"]).parent.name
        return {**result,
                "image_url": url_for("chart_file", filename=f"{folder}/chart.png", v=Path(result["chart_png"]).stat().st_mtime_ns),
                "data_url": url_for("data_file", filename=Path(result["data_csv"]).name),
                "pivot_url": url_for("chart_file", filename=f"{folder}/pivots.csv"),
                "channel_url": url_for("chart_file", filename=f"{folder}/channel_history.csv"),
                "versions_url": url_for("chart_file", filename=f"{folder}/channel_versions.json")}

    @app.route("/", methods=["GET", "POST"])
    def index():
        cfg = deepcopy(base_cfg)
        chart = None
        message = None
        error = False
        csv_link = None
        if request.method == "POST":
            try:
                cfg = config_from(request.form)
                action = request.form.get("action")
                if action == "download":
                    frame, csv_path = download_chart_data(cfg)
                    message = f"Сохранено {len(frame)} свечей: {csv_path.name}"
                    csv_link = url_for("data_file", filename=csv_path.name)
                elif action == "calculate":
                    chart = chart_payload(create_chart(cfg))
                else:
                    raise ValueError("Неизвестная команда")
            except (ValueError, KeyError, OSError, RuntimeError) as exc:
                message, error = str(exc), True
        else:
            try:
                chart = chart_payload(create_chart(cfg))
            except (ValueError, OSError, RuntimeError) as exc:
                message, error = str(exc), True
        return render_template_string(PAGE, cfg=cfg, timeframes=TIMEFRAMES, chart=chart, message=message, error=error, csv_link=csv_link)

    @app.post("/recalculate")
    def recalculate():
        try:
            cfg = config_from(request.get_json(force=True))
            return jsonify(chart_payload(create_chart(cfg)))
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/data/<path:filename>")
    def data_file(filename: str):
        return send_from_directory(cache_dir, filename, as_attachment=True)

    @app.get("/charts/<path:filename>")
    def chart_file(filename: str):
        return send_from_directory(charts_dir, filename)

    return app
