"""Local UI showing one chart chosen by the current form."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_from_directory, url_for

from .charting import TIMEFRAMES, create_chart, download_chart_data, validate_chart_config

PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Grid Charts</title>
<style>body{font:16px system-ui,sans-serif;background:#f5f7fb;color:#182235;margin:0}main{max-width:1150px;margin:35px auto;padding:0 18px}h1{font-size:30px}form,.card{background:white;border:1px solid #dfe5ec;border-radius:12px;padding:20px;margin:18px 0;box-shadow:0 2px 12px #14233a0a}.fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:13px}label{display:flex;flex-direction:column;gap:6px;font-weight:600}[hidden]{display:none!important}input,select{padding:9px;border:1px solid #bec9d6;border-radius:6px;font:inherit}button{background:#1769aa;color:#fff;border:0;border-radius:7px;padding:11px 18px;margin:16px 8px 0 0;font:inherit;cursor:pointer}button.secondary{background:#177e67}.msg{padding:12px;border-radius:8px;background:#dff5e9}.error{background:#ffe5e5}.chart{width:100%;height:auto}a{color:#1769aa}small{color:#526174}.slider{width:100%;box-sizing:border-box}.sliderrow{display:flex;justify-content:space-between;align-items:center;gap:12px}.chart-wrap{position:relative}.chart-wrap img{display:block}.chart-markers{position:absolute;inset:0;pointer-events:none}.chart-point{position:absolute;transform:translate(-50%,-50%);border:0;background:transparent;padding:0;margin:0;width:16px;height:16px;pointer-events:auto}.chart-tip{position:absolute;z-index:10;min-width:195px;max-width:330px;background:#172b3b;color:white;padding:8px 10px;border-radius:6px;white-space:pre-line;font-size:12px;line-height:1.35;pointer-events:none}.chart-point:focus-visible{outline:2px solid #1769aa}
</style></head><body><main>
<h1>График, ZigZag и трендовый канал</h1><p>Расчёт использует свечи от начала графика до позиции ползунка. Остальные свечи видны; границы канала продолжаются по последним коэффициентам.</p>
<form id="chart-form" method="post"><input type="hidden" name="build_period_candles" id="build-period-field" value="{{cfg.channel.build_period_candles or ''}}"><div class="fields">
<label>Инструмент<input name="instrument" value="{{cfg.data.instrument}}" required></label>
<label>Таймфрейм<select name="timeframe">{% for tf in timeframes %}<option value="{{tf}}" {% if cfg.data.timeframe==tf %}selected{% endif %}>{{tf}}</option>{% endfor %}</select></label>
<label>Начало (UTC)<input type="date" name="start_date" value="{{cfg.data.start_date}}" required></label>
<label>Конец, не включая (UTC)<input type="date" name="end_date" value="{{cfg.data.end_date}}" required></label>
<label>ZigZag · deviation ({{cfg.zigzag.deviation_mode}})<input type="number" min="0.01" step="0.01" name="deviation" value="{{cfg.zigzag.deviation}}" required></label>
<label>Вес старых экстремумов · decay<input type="number" min="0.01" max="1" step="0.01" name="weight_decay" value="{{cfg.channel.weight_decay}}" required></label>
<label>Штраф стабильности λ<input type="number" min="0" step="0.01" name="stability_lambda" value="{{cfg.channel.stability_lambda}}" required></label>
<label>Макс. отношение наклонов<input type="number" min="1" step="0.1" name="max_channel_slope_ratio" value="{{cfg.channel.max_channel_slope_ratio}}" required></label>
<label>Подтверждение пробоя, свечей<input type="number" min="1" step="1" name="breakout_confirmation_bars" value="{{cfg.channel.breakout_confirmation_bars}}" required></label>
<label>Удаление для пробоя, ATR<input type="number" min="0" step="0.01" name="breakout_distance_atr" value="{{cfg.channel.breakout_distance_atr}}" required></label>
<label>Режим зон<select name="zone_mode">{% for mode in ('ATR','RESIDUAL','HYBRID') %}<option value="{{mode}}" {% if cfg.channel.zone_mode==mode %}selected{% endif %}>{{mode}}</option>{% endfor %}</select></label>
<label data-zone-field="atr">Толщина зоны, ATR<input type="number" min="0" step="0.01" name="zone_atr_multiplier" value="{{cfg.channel.zone_atr_multiplier}}" required></label>
<label data-zone-field="residual">Масштаб остатков<input type="number" min="0" step="0.01" name="residual_scale" value="{{cfg.channel.residual_scale}}" required></label>
<label>FORMING · максимумов<input type="number" min="2" step="1" name="forming_min_high_pivots" value="{{cfg.channel.forming_min_high_pivots}}" required></label>
<label>FORMING · минимумов<input type="number" min="2" step="1" name="forming_min_low_pivots" value="{{cfg.channel.forming_min_low_pivots}}" required></label>
<label>CONFIRMED · максимумов<input type="number" min="3" step="1" name="confirmed_min_high_pivots" value="{{cfg.channel.confirmed_min_high_pivots}}" required></label>
<label>CONFIRMED · минимумов<input type="number" min="3" step="1" name="confirmed_min_low_pivots" value="{{cfg.channel.confirmed_min_low_pivots}}" required></label>
<label>Допустимых нарушений структуры<input type="number" min="0" step="1" name="max_structure_violations" value="{{cfg.channel.max_structure_violations}}" required></label>
<label>Горизонт оценки, свечей<select name="evaluation_horizon">{% for h in cfg.channel.evaluation_horizons %}<option value="{{h}}" {% if cfg.channel.evaluation_horizon==h %}selected{% endif %}>{{h}}</option>{% endfor %}</select></label>
<label>Отображение канала<select name="view_mode"><option value="CURRENT" {% if cfg.channel.view_mode=='CURRENT' %}selected{% endif %}>CURRENT — последняя версия</option><option value="HISTORICAL" {% if cfg.channel.view_mode=='HISTORICAL' %}selected{% endif %}>HISTORICAL — история версий</option><option value="ALL_CHANNELS" {% if cfg.channel.view_mode=='ALL_CHANNELS' %}selected{% endif %}>ALL_CHANNELS — все каналы</option></select></label></div>
<fieldset><legend>Торговые сигналы</legend><div class="fields">
<label>Режим подтверждения<select name="signal_mode">
{% for mode in ('REJECTION_INNER', 'REJECTION_MID', 'REJECTION_CANDLE') %}
<option {% if cfg.signals.signal_mode==mode %}selected{% endif %}>{{mode}}</option>
{% endfor %}</select></label>
<label>Состояния для сигналов<select name="signal_allowed_states">{% for value in ('CONFIRMED','FORMING','FORMING,CONFIRMED') %}
<option value="{{value}}" {% if cfg.signals.signal_allowed_states|join(',') == value %}selected{% endif %}>{{value}}</option>{% endfor %}</select></label>
<label>Макс. ожидание отскока, свечей<input type="number" min="0" step="1" name="max_rejection_bars" value="{{cfg.signals.max_rejection_bars}}"></label>
<label>Минимальный отскок, ATR<input type="number" min="0" step="0.01" name="min_rejection_distance_atr" value="{{cfg.signals.min_rejection_distance_atr}}"></label>
{% for field,caption in [('enable_trend_health_filter','Фильтр Trend Health'),('enable_adaptive_rearm','Adaptive Rearm')] %}
<label>{{caption}}<select name="{{field}}"><option value="true" {% if cfg.signals[field] %}selected{% endif %}>Да</option><option value="false" {% if not cfg.signals[field] %}selected{% endif %}>Нет</option></select></label>
{% endfor %}
<label data-rearm-field>Удаление для нового касания, ATR<input type="number" min="0" step="0.01" name="rearm_distance_atr" value="{{cfg.signals.rearm_distance_atr}}"></label>
</div></fieldset>
<fieldset><legend>Торговый бэктест</legend><div class="fields">
{% for field,caption in [('backtest_enabled','Включить бэктест'),('holding_study_enabled','Исследование удержания'),('show_timeout_extensions','Продолжения TIMEOUT на графике'),('enable_min_risk_reward','Мин. Risk/Reward'),('enable_funding','Учитывать funding'),('show_trades','Сделки на графике'),('enable_health_exit','Выход по Trend Health'),('enable_channel_completed_exit','Выход при завершении канала'),('enable_channel_breakout_exit','Выход при пробое канала')] %}
<label>{{caption}}<select name="trade_{{field}}"><option value="true" {% if cfg.trade_backtest[field] %}selected{% endif %}>Да</option><option value="false" {% if not cfg.trade_backtest[field] %}selected{% endif %}>Нет</option></select></label>
{% endfor %}
<label>TP для графика<select name="trade_tp_mode">{% for mode in ('RISK_REWARD','CHANNEL_WIDTH','OPPOSITE_ZONE') %}<option {% if cfg.trade_backtest.tp_mode==mode %}selected{% endif %}>{{mode}}</option>{% endfor %}</select></label>
<label>Размер позиции<select name="trade_position_sizing_mode">{% for mode in ('FIXED_RISK','FIXED_MARGIN') %}<option {% if cfg.trade_backtest.position_sizing_mode==mode %}selected{% endif %}>{{mode}}</option>{% endfor %}</select></label>
{% for field,caption in [('sl_buffer_atr','Запас SL, ATR'),('risk_reward','TP Risk/Reward'),('tp_channel_fraction','TP доля ширины'),('min_risk_reward','Минимальный Risk/Reward'),('max_holding_bars','Макс. свечей удержания'),('initial_capital','Начальный капитал, USDT'),('leverage','Плечо'),('risk_per_trade','Риск на сделку'),('margin_fraction','Доля маржи'),('max_margin_fraction','Макс. доля маржи'),('entry_fee_rate','Комиссия входа'),('exit_fee_rate','Комиссия выхода'),('slippage_bps','Проскальзывание, bps'),('min_sl_distance_atr','Мин. расстояние SL, ATR'),('max_sl_distance_atr','Макс. расстояние SL, ATR')] %}
<label>{{caption}}<input type="number" step="any" min="0" name="trade_{{field}}" value="{{cfg.trade_backtest[field] if cfg.trade_backtest[field] is not none else ''}}"></label>
{% endfor %}
</div><small>Пустые поля лимитов SL и длительности отключают ограничения. Сравнение всегда рассчитывает все три TP-модели независимо.</small></fieldset>
<button name="action" value="download">Загрузить CSV</button><button class="secondary" name="action" value="calculate">Рассчитать и построить график</button></form>
<script>
const researchForm=document.getElementById('chart-form');
function updateResearchFields(){
    const mode=researchForm.elements.zone_mode.value;
    researchForm.querySelector('[data-zone-field="atr"]').hidden=mode==='RESIDUAL';
    researchForm.querySelector('[data-zone-field="residual"]').hidden=mode==='ATR';
    researchForm.querySelector('[data-rearm-field]').hidden=researchForm.elements.enable_adaptive_rearm.value!=='true';
}
researchForm.elements.zone_mode.addEventListener('change',updateResearchFields);
researchForm.elements.enable_adaptive_rearm.addEventListener('change',updateResearchFields);
updateResearchFields();
</script>
{% if message %}<p class="msg {% if error %}error{% endif %}">{{message}}{% if csv_link %} <a href="{{csv_link}}">Скачать CSV</a>{% endif %}</p>{% endif %}
{% if chart %}<article class="card" id="selected-chart"><h2>{{chart.instrument}} · {{chart.timeframe}} · {{chart.start_date}} — {{chart.end_date}}</h2><p><a id="data-link" href="{{chart.data_url}}">Данные CSV</a> · <a id="pivot-link" href="{{chart.pivot_url}}">ZigZag CSV</a> · <a id="channel-link" href="{{chart.channel_url}}">История канала CSV</a> · <a id="versions-link" href="{{chart.versions_url}}">Версии JSON</a> · <a id="lifecycle-link" href="{{chart.lifecycle_url}}">Жизненный цикл JSON</a> · <a id="evaluation-link" href="{{chart.evaluation_url}}">Оценка CSV</a> · <a id="image-link" href="{{chart.image_url}}">PNG</a></p><div class="chart-wrap" id="chart-wrap"><img id="chart-image" class="chart" src="{{chart.image_url}}" alt="График {{chart.instrument}}">
<div id="chart-markers" class="chart-markers"></div><div id="chart-tip" class="chart-tip" role="tooltip" hidden></div></div>
<div class="sliderrow"><strong>Период построения: <span id="candle-count">{{chart.used_candles}}</span> из {{chart.candles}} свечей</strong><small id="slider-status"></small></div>
<p><a id="signals-link" href="{{chart.signals_url}}">Сигналы CSV</a> · <a id="signal-eval-link" href="{{chart.signal_evaluation_url}}">Оценка сигналов CSV</a> · <a id="touch-events-link" href="{{chart.touch_events_url}}">Касания и отмены CSV</a> · <a id="signals-json-link" href="{{chart.signals_json_url}}">Сигналы JSON</a></p>
{% if chart.trade_backtest.enabled %}<h3>Торговый бэктест</h3>
<p><a id="trade-comparison-link" href="{{chart.trade_comparison_url}}">Сравнение TP CSV</a> · <a id="trade-exits-link" href="{{chart.trade_exits_url}}">Совпадающие сигналы CSV</a> · <a id="trade-config-link" href="{{chart.trade_config_url}}">Конфиг YAML</a></p>
<div style="overflow-x:auto"><table border="1" cellpadding="6"><thead><tr><th>TP</th><th>Сделок</th><th>Прибыль, USDT</th><th>Win Rate, %</th><th>Profit Factor</th><th>Макс. просадка, %</th><th>Пропущено</th><th>Сделки / капитал / графики</th></tr></thead><tbody id="trade-results">
{% for row in chart.trade_backtest.comparison %}<tr><td>{{row.tp_mode}}</td><td>{{row.closed_trades}}</td><td>{{'%.2f'|format(row.net_profit)}}</td><td>{{row.win_rate_pct if row.win_rate_pct is not none else '—'}}</td><td>{{row.profit_factor if row.profit_factor is not none else '—'}}</td><td>{{row.max_drawdown_pct}}</td><td>{{row.skipped_signals}}</td><td><a href="{{chart.trade_urls[row.tp_mode].trades}}">CSV</a> · <a href="{{chart.trade_urls[row.tp_mode].equity}}">Equity</a> · <a href="{{chart.trade_urls[row.tp_mode].performance}}">PNG</a></td></tr>{% endfor %}
</tbody></table></div>{% endif %}
{% if chart.holding_research.enabled %}<h3>Сравнение длительности удержания · OPPOSITE_ZONE</h3>
<p><a id="holding-comparison-link" href="{{chart.holding_urls.comparison}}">Сравнение CSV</a> · <a id="holding-timeouts-link" href="{{chart.holding_urls.timeouts}}">TIMEOUT CSV</a> · <a id="holding-trades-link" href="{{chart.holding_urls.trades}}">Сделки CSV</a> · <a id="holding-skipped-link" href="{{chart.holding_urls.skipped}}">Пропущенные сигналы CSV</a> · <a id="holding-equity-link" href="{{chart.holding_urls.equity}}">Equity CSV</a> · <a id="holding-chart-link" href="{{chart.holding_urls.chart}}">Графики PNG</a></p>
<div style="overflow-x:auto"><table border="1" cellpadding="6"><thead><tr><th>Свечей</th><th>Сделок</th><th>Доходность, %</th><th>Win Rate, %</th><th>Profit Factor</th><th>Просадка, %</th><th>TIMEOUT</th><th>SL</th><th>TP</th><th>Пропущено</th></tr></thead><tbody id="holding-results">{% for row in chart.holding_research.comparison %}<tr><td>{{row.holding_period}}</td><td>{{row.opened_trades}}</td><td>{{'%.2f'|format(row.net_profit_pct)}}</td><td>{{row.win_rate_pct}}</td><td>{{row.profit_factor}}</td><td>{{row.max_drawdown_pct}}</td><td>{{row.exit_TIMEOUT}}</td><td>{{row.exit_STOP_LOSS}}</td><td>{{row.exit_TAKE_PROFIT}}</td><td>{{row.skipped_position_open}}</td></tr>{% endfor %}</tbody></table></div>{% endif %}
<input class="slider" id="build-slider" type="range" min="1" max="{{chart.candles}}" value="{{chart.used_candles}}" aria-label="Количество свечей для расчёта"><h3>Сравнение режимов отскока</h3>
<p><a id="comparison-csv" href="{{chart.comparison_csv_url}}">Сравнение CSV</a> ·
<a id="comparison-json" href="{{chart.comparison_json_url}}">Сравнение JSON</a></p>
<label>Горизонт сравнения, свечей<select id="signal-horizon">
{% for horizon in cfg.signals.evaluation_horizons %}
<option {% if chart.signal_statistics[0].horizon==horizon %}selected{% endif %}>{{horizon}}</option>
{% endfor %}
</select></label>
<div style="overflow-x:auto"><table border="1" cellpadding="6">
<thead><tr><th>Режим</th><th>Сторона</th><th>Сигналы</th><th>Касания</th><th>Отмены</th><th>Сигналы / касания, %</th>
<th>Вход, ATR</th><th>Задержка, свечей</th><th>Полных оценок</th>
<th>MFE среднее / медиана / P25 / P75</th><th>MAE среднее / медиана / P25 / P75</th>
<th>Центр, %</th><th>Противоположная зона, %</th><th>Пробой входа, %</th><th>Свечей до центра / зоны</th></tr></thead>
<tbody id="signal-stats"></tbody></table></div>
<h3>Сравнение фильтров</h3>
<p><a id="health-download" href="{{chart.health_url}}">Trend Health CSV</a> ·
<a id="bounces-download" href="{{chart.bounces_url}}">Реакции на касания CSV</a> ·
<a id="rearm-download" href="{{chart.rearm_url}}">Rearm CSV</a> ·
<a id="filtered-download" href="{{chart.filtered_url}}">Исключённые входы CSV</a> ·
<a id="filter-comparison-download" href="{{chart.filter_comparison_url}}">Сравнение фильтров CSV</a></p>
<div style="overflow-x:auto"><table border="1" cellpadding="6">
<thead><tr><th>Фильтры</th><th>Выборка</th><th>Сигналы</th><th>LONG / SHORT</th><th>Полных оценок</th>
<th>Свечей между сигналами</th><th>Trend Health / Rearm исключено</th>
<th>MFE среднее / медиана / P25 / P75</th><th>MAE среднее / медиана / P25 / P75</th>
<th>Пробой входа, %</th><th>Центр, %</th><th>Противоположная зона, %</th></tr></thead>
<tbody id="filter-stats"></tbody></table></div>
<h3>История обнаружения каналов</h3>
<p>{% for name,caption in discovery_downloads %}<a id="download-{{name}}" href="{{chart.discovery_urls[name]}}">{{caption}}</a>{% if not loop.last %} · {% endif %}{% endfor %}</p>
<h3>Оценка замороженных зон после ползунка</h3><div style="overflow-x:auto"><table id="forecast-table" border="1" cellpadding="6"><thead><tr><th>Горизонт</th><th>Статус</th><th>Свечей</th><th>Касание верх/низ, %</th><th>Close между зонами, %</th><th>Пробой верх/низ, %</th><th>Заход, ATR</th><th>Пробой, ATR</th><th>События касания верх/низ</th><th>Первое касание верх/низ</th><th>Первый пробой</th><th>Ширина зон верх/низ, ATR</th></tr></thead><tbody></tbody></table></div></article>
<script>const slider=document.getElementById('build-slider'),hidden=document.getElementById('build-period-field'),count=document.getElementById('candle-count'),status=document.getElementById('slider-status'),form=document.getElementById('chart-form');let timer=null,busy=false,pending=false;
async function recalculate(){if(busy){pending=true;return}busy=true;const wanted=slider.value;status.textContent='Пересчёт…';try{const payload=Object.fromEntries(new FormData(form));payload.build_period_candles=wanted;const response=await fetch('/recalculate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const result=await response.json();if(!response.ok)throw Error(result.error||'Ошибка расчёта');if(slider.value===wanted){document.getElementById('chart-image').src=result.image_url;document.getElementById('image-link').href=result.image_url;document.getElementById('pivot-link').href=result.pivot_url;document.getElementById('channel-link').href=result.channel_url;document.getElementById('versions-link').href=result.versions_url;document.getElementById('lifecycle-link').href=result.lifecycle_url;document.getElementById('evaluation-link').href=result.evaluation_url;for(const [id,url] of [['signals-link',result.signals_url],['signal-eval-link',result.signal_evaluation_url],['touch-events-link',result.touch_events_url],['signals-json-link',result.signals_json_url],['comparison-csv',result.comparison_csv_url],['comparison-json',result.comparison_json_url]])document.getElementById(id).href=url;renderMetrics(result.evaluation);renderTradeResults(result);renderHoldingResults(result);signalComparison=result.signal_comparison;filterComparison=result.filter_comparison;renderSignalStats();renderMarkers(result.signal_markers);updateFilterLinks(result);for(const [name,url] of Object.entries(result.discovery_urls))document.getElementById("download-"+name).href=url;status.textContent='Готово'}}catch(error){status.textContent=error.message}finally{busy=false;if(pending){pending=false;recalculate()}}}
function renderHoldingResults(result){const body=document.getElementById('holding-results');if(!body||!result.holding_research.enabled)return;body.replaceChildren();for(const [name,url] of Object.entries(result.holding_urls)){const link=document.getElementById('holding-'+name+'-link');if(link)link.href=url}for(const row of result.holding_research.comparison){const tr=document.createElement('tr');for(const value of [row.holding_period,row.opened_trades,row.net_profit_pct,row.win_rate_pct,row.profit_factor,row.max_drawdown_pct,row.exit_TIMEOUT,row.exit_STOP_LOSS,row.exit_TAKE_PROFIT,row.skipped_position_open]){const td=document.createElement('td');td.textContent=fmt(value);tr.appendChild(td)}body.appendChild(tr)}}
function renderTradeResults(result){const body=document.getElementById('trade-results');if(!body||!result.trade_backtest.enabled)return;body.replaceChildren();for(const [id,url] of [['trade-comparison-link',result.trade_comparison_url],['trade-exits-link',result.trade_exits_url],['trade-config-link',result.trade_config_url]])document.getElementById(id).href=url;for(const row of result.trade_backtest.comparison){const tr=document.createElement('tr');for(const value of [row.tp_mode,row.closed_trades,row.net_profit,row.win_rate_pct,row.profit_factor,row.max_drawdown_pct,row.skipped_signals]){const td=document.createElement('td');td.textContent=fmt(value);tr.appendChild(td)}const links=document.createElement('td');for(const [label,url] of [['CSV',result.trade_urls[row.tp_mode].trades],['Equity',result.trade_urls[row.tp_mode].equity],['PNG',result.trade_urls[row.tp_mode].performance]]){const a=document.createElement('a');a.textContent=label;a.href=url;links.append(a,document.createTextNode(' '))}tr.appendChild(links);body.appendChild(tr)}}
function renderMetrics(rows){const body=document.querySelector('#forecast-table tbody');body.replaceChildren();for(const row of rows){const tr=document.createElement('tr');for(const value of [row.horizon,row.status,row.evaluated_candles,`${fmt(row.upper_zone_touch_pct)}/${fmt(row.lower_zone_touch_pct)}`,row.inner_channel_close_pct,`${fmt(row.upper_zone_breakout_pct)}/${fmt(row.lower_zone_breakout_pct)}`,row.mean_zone_penetration_atr,row.mean_zone_breakout_depth_atr,`${row.upper_zone_touch_events}/${row.lower_zone_touch_events}`,`${fmt(row.bars_to_first_upper_zone_touch)}/${fmt(row.bars_to_first_lower_zone_touch)}`,row.bars_to_first_zone_breakout,`${fmt(row.upper_zone_width_atr)}/${fmt(row.lower_zone_width_atr)}`]){const td=document.createElement('td');td.textContent=fmt(value);tr.appendChild(td)}body.appendChild(tr)}}function fmt(value){return value==null?'—':typeof value==='number'?Number(value.toFixed(2)):value}
let signalComparison = {{chart.signal_comparison|tojson}};
let filterComparison = {{chart.filter_comparison|tojson}};
function updateFilterLinks(result) {
    for (const [id, key] of Object.entries({
        'health-download': 'health_url', 'bounces-download': 'bounces_url', 'rearm-download': 'rearm_url',
        'filtered-download': 'filtered_url', 'filter-comparison-download': 'filter_comparison_url'
    })) document.getElementById(id).href = result[key];
}
function renderMarkers(markers) {
    const layer = document.getElementById('chart-markers');
    const tip = document.getElementById('chart-tip');
    tip.hidden = true;
    layer.replaceChildren();
    for (const marker of markers) {
        const point = document.createElement('button');
        point.type = 'button';
        point.className = 'chart-point';
        point.style.left = marker.x + '%';
        point.style.top = marker.y + '%';
        const content = [
            marker.side + ' · ' + marker.reason + ' · ' + marker.signal_mode + (marker.channel_state ? ' · ' + marker.channel_state : ''),
            'Канал ' + marker.channel_id + ' · версия ' + marker.version_id,
            'Trend Health ' + fmt(marker.health_state) + ' · ' + fmt(marker.health_score),
            'Структура / цена / геометрия / отскоки: ' + [marker.structure_score, marker.price_behavior_score, marker.geometry_score, marker.bounce_score].map(fmt).join(' / '),
            'Сила структуры ' + fmt(marker.structure_strength) + ' · нарушений подряд ' + fmt(marker.consecutive_structure_violations),
            'От прошлого сигнала: ' + fmt(marker.bars_since_previous_signal) + ' свечей · ' + fmt(marker.price_distance) + ' по цене'
        ].join(String.fromCharCode(10));
        point.setAttribute('aria-label', content);
        point.addEventListener('mouseenter', show);
        point.addEventListener('focus', show);
        point.addEventListener('mouseleave', hide);
        point.addEventListener('blur', hide);
        function show() {
            tip.textContent = content;
            tip.hidden = false;
            const maxLeft = Math.max(0, layer.clientWidth - tip.offsetWidth);
            tip.style.left = Math.min(maxLeft, point.offsetLeft + 10) + 'px';
            tip.style.top = Math.max(0, point.offsetTop - tip.offsetHeight - 8) + 'px';
        }
        function hide() { tip.hidden = true; }
        layer.appendChild(point);
    }
}
renderMarkers({{chart.signal_markers|tojson}});
const signalHorizon = document.getElementById('signal-horizon');
function renderSignalStats() {
    const body = document.getElementById('signal-stats');
    body.replaceChildren();
    const selected = Number(signalHorizon.value);
    const horizons = [...new Set(signalComparison.map(row => row.horizon))];
    if (horizons.join() !== Array.from(signalHorizon.options, option => option.value).join()) {
        signalHorizon.replaceChildren(...horizons.map(horizon => new Option(horizon, horizon)));
        signalHorizon.value = horizons.includes(selected) ? selected : horizons.includes(24) ? 24 : horizons[0];
    }
    const metrics = (row, metric) => ['mean', 'median', 'p25', 'p75'].map(key => fmt(row[metric+'_'+key])).join(' / ');
    for (const row of signalComparison.filter(row => row.horizon === Number(signalHorizon.value))) {
        const tr = body.insertRow();
        for (const value of [
            row.signal_mode, row.side, row.signals, row.touches, row.cancelled, row.touch_to_signal_pct,
            row.mean_entry_distance_atr, row.mean_confirmation_bars, row.complete_evaluations,
            metrics(row, 'mfe'), metrics(row, 'mae'), row.mid_reached_pct, row.opposite_reached_pct,
            row.entry_breakout_pct, [row.mean_bars_to_mid, row.mean_bars_to_opposite].map(fmt).join(' / ')
        ]) tr.insertCell().textContent = fmt(value);
    }
    const filterBody = document.getElementById('filter-stats');
    filterBody.replaceChildren();
    for (const row of filterComparison.filter(row => row.horizon === Number(signalHorizon.value))) {
        const tr = filterBody.insertRow();
        for (const value of [
            row.configuration, row.cohort === 'ACCEPTED' ? 'Допущены' : 'Исключены из базы',
            row.signals, row.long + ' / ' + row.short, row.complete_evaluations, row.mean_bars_between_signals,
            [row.health_failed, row.adaptive_rearm_excluded].map(fmt).join(' / '),
            metrics(row, 'mfe'), metrics(row, 'mae'), row.entry_breakout_pct,
            row.mid_reached_pct, row.opposite_reached_pct
        ]) tr.insertCell().textContent = fmt(value);
    }
}
signalHorizon.addEventListener('change', renderSignalStats);
renderSignalStats();
renderMetrics({{chart.evaluation|tojson}});slider.addEventListener('input',()=>{hidden.value=slider.value;count.textContent=slider.value;clearTimeout(timer);timer=setTimeout(recalculate,300)});</script>{% endif %}
</main></body></html>"""


DISCOVERY_DOWNLOADS = (
    ("channel_candidates", "Кандидаты"), ("candidate_rejections", "Причины отказа"),
    ("channel_detection_metrics", "Метрики обнаружения"), ("channel_walk_forward", "Прогнозы версий"),
    ("forming_signal_evaluation", "Оценка FORMING"), ("confirmed_signal_evaluation", "Оценка CONFIRMED"),
    ("breakout_diagnostics", "Диагностика пробоев"),
)


def create_app(base_cfg: dict) -> Flask:
    app = Flask(__name__)
    cache_dir = Path(base_cfg["data"]["cache_dir"]).resolve()
    charts_dir = (Path(base_cfg["data"]["results_dir"]) / "charts").resolve()

    def config_from(values) -> dict:
        cfg = deepcopy(base_cfg)
        for field in ("instrument", "timeframe", "start_date", "end_date"):
            cfg["data"][field] = str(values[field]).strip()
        if "deviation" in values:
            cfg["zigzag"]["deviation"] = values["deviation"]
        for field in ("weight_decay", "stability_lambda", "max_channel_slope_ratio",
                      "breakout_confirmation_bars", "breakout_distance_atr", "zone_mode",
                      "zone_atr_multiplier", "residual_scale", "forming_min_high_pivots",
                      "forming_min_low_pivots", "confirmed_min_high_pivots",
                      "confirmed_min_low_pivots", "max_structure_violations",
                      "evaluation_horizon", "view_mode", "build_period_candles"):
            if field in values:
                cfg["channel"][field] = values[field]
        for field in ("signal_mode", "signal_allowed_states", "max_rejection_bars",
                      "min_rejection_distance_atr", "enable_trend_health_filter",
                      "enable_adaptive_rearm", "rearm_distance_atr"):
            if field in values:
                cfg["signals"][field] = values[field]
        if cfg["channel"]["zone_mode"] == "ATR":
            cfg["channel"]["residual_scale"] = base_cfg["channel"]["residual_scale"]
        elif cfg["channel"]["zone_mode"] == "RESIDUAL":
            cfg["channel"]["zone_atr_multiplier"] = base_cfg["channel"]["zone_atr_multiplier"]
        if str(cfg["signals"]["enable_adaptive_rearm"]).lower() in ("false", "0", "off"):
            cfg["signals"]["rearm_distance_atr"] = base_cfg["signals"]["rearm_distance_atr"]
        for field in ("backtest_enabled", "tp_mode", "sl_buffer_atr", "risk_reward",
                      "tp_channel_fraction", "enable_min_risk_reward", "min_risk_reward",
                      "max_holding_bars", "initial_capital", "leverage", "position_sizing_mode",
                      "risk_per_trade", "margin_fraction", "max_margin_fraction", "entry_fee_rate",
                      "exit_fee_rate", "slippage_bps", "enable_funding", "show_trades",
                      "enable_health_exit", "enable_channel_completed_exit",
                      "enable_channel_breakout_exit", "min_sl_distance_atr", "max_sl_distance_atr",
                      "holding_study_enabled", "show_timeout_extensions"):
            key = f"trade_{field}"
            if key in values:
                value = values[key]
                cfg["trade_backtest"][field] = None if value == "" and field in (
                    "max_holding_bars", "min_sl_distance_atr", "max_sl_distance_atr") else value
        return validate_chart_config(cfg)

    def chart_payload(result: dict) -> dict:
        folder = Path(result["chart_png"]).parent.name
        trade_urls = {
            mode: {"trades": url_for("chart_file", filename=f"{folder}/trade_backtest/{mode.lower()}/trades.csv"),
                   "equity": url_for("chart_file", filename=f"{folder}/trade_backtest/{mode.lower()}/equity_curve.csv"),
                   "performance": url_for("chart_file", filename=f"{folder}/trade_backtest/{mode.lower()}/performance.png")}
            for mode in ("RISK_REWARD", "CHANNEL_WIDTH", "OPPOSITE_ZONE")}
        return {**result,
                "image_url": url_for("chart_file", filename=f"{folder}/chart.png", v=Path(result["chart_png"]).stat().st_mtime_ns),
                "data_url": url_for("data_file", filename=Path(result["data_csv"]).name),
                "pivot_url": url_for("chart_file", filename=f"{folder}/pivots.csv"),
                "channel_url": url_for("chart_file", filename=f"{folder}/channel_history.csv"),
                "versions_url": url_for("chart_file", filename=f"{folder}/channel_versions.json"),
                "lifecycle_url": url_for("chart_file", filename=f"{folder}/channels.json"),
                "evaluation_url": url_for("chart_file", filename=f"{folder}/forecast_evaluation.csv"),
                "signals_url": url_for("chart_file", filename=f"{folder}/signals.csv"),
                "signal_evaluation_url": url_for("chart_file", filename=f"{folder}/signal_evaluation.csv"),
                "touch_events_url": url_for("chart_file", filename=f"{folder}/touch_events.csv"),
                "comparison_csv_url": url_for("chart_file", filename=f"{folder}/signal_comparison.csv"),
                "comparison_json_url": url_for("chart_file", filename=f"{folder}/signal_comparison.json"),
                **{f"{key}_url": url_for("chart_file", filename=f"{folder}/{name}.csv") for key, name in (
                    ("health", "trend_health"), ("bounces", "health_bounces"), ("rearm", "rearm_events"),
                    ("filtered", "filtered_signals"), ("filter_comparison", "filter_comparison"))},
                "discovery_urls": {name: url_for("chart_file", filename=f"{folder}/{name}.csv")
                                   for name, _ in DISCOVERY_DOWNLOADS},
                "signals_json_url": url_for("chart_file", filename=f"{folder}/signals.json"),
                "trade_comparison_url": url_for("chart_file", filename=f"{folder}/trade_backtest/backtest_comparison.csv"),
                "trade_exits_url": url_for("chart_file", filename=f"{folder}/trade_backtest/trade_exit_comparison.csv"),
                "trade_config_url": url_for("chart_file", filename=f"{folder}/trade_backtest/backtest_config.yaml"),
                "trade_urls": trade_urls,
                "holding_urls": {name: url_for("chart_file", filename=f"{folder}/holding_research/{file}")
                                 for name, file in (("comparison", "holding_period_comparison.csv"),
                                                    ("timeouts", "timeout_trade_analysis.csv"),
                                                    ("trades", "holding_period_trade_comparison.csv"),
                                                    ("skipped", "holding_period_skipped_signals.csv"),
                                                    ("equity", "holding_period_equity_curves.csv"),
                                                    ("chart", "holding_period_charts.png"))}}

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
        return render_template_string(PAGE, cfg=cfg, timeframes=TIMEFRAMES, chart=chart, message=message, error=error, csv_link=csv_link,
                                      discovery_downloads=DISCOVERY_DOWNLOADS)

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
