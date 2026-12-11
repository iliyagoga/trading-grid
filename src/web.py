"""Local UI showing one chart chosen by the current form."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_from_directory, url_for

from .channel_signals import DEFAULTS as SIGNAL_DEFAULTS, REARM_MODES
from .trend_health import HEALTH_INTS, HEALTH_RATIOS
from .charting import TIMEFRAMES, create_chart, download_chart_data, validate_chart_config

PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Grid Charts</title>
<style>body{font:16px system-ui,sans-serif;background:#f5f7fb;color:#182235;margin:0}main{max-width:1150px;margin:35px auto;padding:0 18px}h1{font-size:30px}form,.card{background:white;border:1px solid #dfe5ec;border-radius:12px;padding:20px;margin:18px 0;box-shadow:0 2px 12px #14233a0a}.fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:13px}label{display:flex;flex-direction:column;gap:6px;font-weight:600}input,select{padding:9px;border:1px solid #bec9d6;border-radius:6px;font:inherit}button{background:#1769aa;color:#fff;border:0;border-radius:7px;padding:11px 18px;margin:16px 8px 0 0;font:inherit;cursor:pointer}button.secondary{background:#177e67}.msg{padding:12px;border-radius:8px;background:#dff5e9}.error{background:#ffe5e5}.chart{width:100%;height:auto}a{color:#1769aa}small{color:#526174}.slider{width:100%;box-sizing:border-box}.sliderrow{display:flex;justify-content:space-between;align-items:center;gap:12px}.chart-wrap{position:relative}.chart-wrap img{display:block}.chart-markers{position:absolute;inset:0;pointer-events:none}.chart-point{position:absolute;transform:translate(-50%,-50%);border:0;background:transparent;padding:0;margin:0;width:16px;height:16px;pointer-events:auto}.chart-tip{position:absolute;z-index:10;min-width:195px;max-width:330px;background:#172b3b;color:white;padding:8px 10px;border-radius:6px;white-space:pre-line;font-size:12px;line-height:1.35;pointer-events:none}.chart-point:focus-visible{outline:2px solid #1769aa}
</style></head><body><main>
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
<label>Вес старых экстремумов · decay<input type="number" min="0.01" max="1" step="0.01" name="weight_decay" value="{{cfg.channel.weight_decay}}" required></label>
<label>Регрессия<select name="regression_mode"><option value="STABLE_WLS" {% if cfg.channel.regression_mode=='STABLE_WLS' %}selected{% endif %}>STABLE_WLS</option><option value="WLS" {% if cfg.channel.regression_mode=='WLS' %}selected{% endif %}>WLS</option></select></label>
<label>Штраф стабильности λ<input type="number" min="0" step="0.01" name="stability_lambda" value="{{cfg.channel.stability_lambda}}" required></label>
<label>Контрольных точек<input type="number" min="2" step="1" name="stability_anchor_count" value="{{cfg.channel.stability_anchor_count}}" required></label>
<label>Вес старой точки<input type="number" min="0.01" step="0.01" name="stability_anchor_weight_start" value="{{cfg.channel.stability_anchor_weight_start}}" required></label>
<label>Вес новой точки<input type="number" min="0.01" step="0.01" name="stability_anchor_weight_end" value="{{cfg.channel.stability_anchor_weight_end}}" required></label>
<label>Сдвиг начала, ATR<input type="number" min="0" step="0.01" name="max_origin_shift_atr" value="{{cfg.channel.max_origin_shift_atr}}" required></label>
<label>Сдвиг истории, ATR<input type="number" min="0" step="0.01" name="max_historical_shift_atr" value="{{cfg.channel.max_historical_shift_atr}}" required></label>
<label>Изменение наклона, ATR<input type="number" min="0" step="0.01" name="max_slope_change_atr" value="{{cfg.channel.max_slope_change_atr if cfg.channel.max_slope_change_atr is not none else ''}}"></label>
<label>Горизонт проверки геометрии, свечей<input type="number" min="0" step="1" name="geometry_horizon_bars" value="{{cfg.channel.geometry_horizon_bars}}" required></label>
<label>Мин. ширина канала, ATR<input type="number" min="0" step="0.01" name="min_channel_width_atr" value="{{cfg.channel.min_channel_width_atr}}" required></label>
<label>Макс. отношение наклонов<input type="number" min="1" step="0.1" name="max_channel_slope_ratio" value="{{cfg.channel.max_channel_slope_ratio}}" required></label>
<label>Подтверждение пробоя, свечей<input type="number" min="1" step="1" name="breakout_confirmation_bars" value="{{cfg.channel.breakout_confirmation_bars}}" required></label>
<label>Удаление для пробоя, ATR<input type="number" min="0" step="0.01" name="breakout_distance_atr" value="{{cfg.channel.breakout_distance_atr}}" required></label>
<label>Фиксировать опорную версию при пробое<select name="freeze_channel_during_breakout"><option value="true" {% if cfg.channel.freeze_channel_during_breakout %}selected{% endif %}>Да</option><option value="false" {% if not cfg.channel.freeze_channel_during_breakout %}selected{% endif %}>Нет</option></select></label>
{% for field,caption in [('enable_geometry_constraints','Ограничения геометрии'),('show_previous_version','Предыдущая версия'),('show_unstabilized_wls','Обычная WLS'),('show_stability_anchors','Контрольные точки'),('show_stability_metrics','Метрики стабильности')] %}<label>{{caption}}<select name="{{field}}"><option value="true" {% if cfg.channel[field] %}selected{% endif %}>Показать / включить</option><option value="false" {% if not cfg.channel[field] %}selected{% endif %}>Скрыть / выключить</option></select></label>{% endfor %}
<label>Режим зон<select name="zone_mode">{% for mode in ('ATR','RESIDUAL','HYBRID') %}<option value="{{mode}}" {% if cfg.channel.zone_mode==mode %}selected{% endif %}>{{mode}}</option>{% endfor %}</select></label>
<label>Толщина зоны, ATR<input type="number" min="0" step="0.01" name="zone_atr_multiplier" value="{{cfg.channel.zone_atr_multiplier}}" required></label>
<label>Метрика остатков<select name="residual_metric">{% for mode in ('MAE','MEDIAN_ABS','RMSE') %}<option value="{{mode}}" {% if cfg.channel.residual_metric==mode %}selected{% endif %}>{{mode}}</option>{% endfor %}</select></label>
<label>Масштаб остатков<input type="number" min="0" step="0.01" name="residual_scale" value="{{cfg.channel.residual_scale}}" required></label>
<label>Касание зоны<select name="touch_mode"><option value="wick_touch" {% if cfg.channel.touch_mode=='wick_touch' %}selected{% endif %}>wick_touch</option><option value="close_touch" {% if cfg.channel.touch_mode=='close_touch' %}selected{% endif %}>close_touch</option></select></label>
<label>FORMING · максимумов<input type="number" min="2" step="1" name="forming_min_high_pivots" value="{{cfg.channel.forming_min_high_pivots}}" required></label>
<label>FORMING · минимумов<input type="number" min="2" step="1" name="forming_min_low_pivots" value="{{cfg.channel.forming_min_low_pivots}}" required></label>
<label>CONFIRMED · максимумов<input type="number" min="3" step="1" name="confirmed_min_high_pivots" value="{{cfg.channel.confirmed_min_high_pivots}}" required></label>
<label>CONFIRMED · минимумов<input type="number" min="3" step="1" name="confirmed_min_low_pivots" value="{{cfg.channel.confirmed_min_low_pivots}}" required></label>
<label>Допустимых нарушений структуры<input type="number" min="0" step="1" name="max_structure_violations" value="{{cfg.channel.max_structure_violations}}" required></label>
<label>Допуск равенства, ATR<input type="number" min="0" step="0.01" name="equal_pivot_atr_tolerance" value="{{cfg.channel.equal_pivot_atr_tolerance}}" required></label>
<label>Зона касания, ATR<input type="number" min="0" step="0.01" name="touch_atr_tolerance" value="{{cfg.channel.touch_atr_tolerance}}" required></label>
<label>Порог пробоя, ATR<input type="number" min="0" step="0.01" name="breakout_atr_tolerance" value="{{cfg.channel.breakout_atr_tolerance}}" required></label>
{% for field,caption in [('show_zone_mid','Центральные линии'),('show_zone_inner','Внутренние границы'),('show_zone_outer','Внешние границы'),('show_zone_fill','Заливка зон'),('show_zone_width_labels','Подписи ширины')] %}<label>{{caption}}<select name="{{field}}"><option value="true" {% if cfg.channel[field] %}selected{% endif %}>Показать</option><option value="false" {% if not cfg.channel[field] %}selected{% endif %}>Скрыть</option></select></label>{% endfor %}
<label>Горизонт оценки, свечей<select name="evaluation_horizon">{% for h in cfg.channel.evaluation_horizons %}<option value="{{h}}" {% if cfg.channel.evaluation_horizon==h %}selected{% endif %}>{{h}}</option>{% endfor %}</select></label>
<label>Макс. глубина истории, свечей<input type="number" min="1" step="1" name="max_lookback_bars" value="{{cfg.channel.max_lookback_bars if cfg.channel.max_lookback_bars is not none else ''}}"></label>
<label>Отображение канала<select name="view_mode"><option value="CURRENT" {% if cfg.channel.view_mode=='CURRENT' %}selected{% endif %}>CURRENT — последняя версия</option><option value="HISTORICAL" {% if cfg.channel.view_mode=='HISTORICAL' %}selected{% endif %}>HISTORICAL — история версий</option><option value="ALL_CHANNELS" {% if cfg.channel.view_mode=='ALL_CHANNELS' %}selected{% endif %}>ALL_CHANNELS — все каналы</option></select></label></div>
<fieldset><legend>Торговые сигналы</legend><div class="fields">
<label>Режим подтверждения<select name="signal_mode">
{% for mode in ('REJECTION_INNER', 'REJECTION_MID', 'REJECTION_CANDLE') %}
<option {% if cfg.signals.signal_mode==mode %}selected{% endif %}>{{mode}}</option>
{% endfor %}</select></label>
{% for field,caption in [('signal_enabled','Включить сигналы'),('require_directional_candle','Свеча по направлению тренда'),('allow_same_candle_rejection','Отскок на свече касания'),('cancel_on_zone_breakout','Отмена при пробое зоны'),('freeze_signal_channel_version','Фиксировать версию при касании'),('one_signal_per_touch','Один сигнал на касание'),('show_signals','Показывать сигналы'),('show_touches','Показывать касания'),('show_cancellations','Показывать отмены'),('show_signal_snapshots','Исторические зоны сигналов'),('enable_max_entry_distance','Ограничить удаление входа')] %}<label>{{caption}}<select name="{{field}}"><option value="true" {% if cfg.signals[field] %}selected{% endif %}>Да</option><option value="false" {% if not cfg.signals[field] %}selected{% endif %}>Нет</option></select></label>{% endfor %}
<label>Макс. ожидание отскока, свечей<input type="number" min="0" step="1" name="max_rejection_bars" value="{{cfg.signals.max_rejection_bars}}"></label>
<label>Минимальный отскок, ATR<input type="number" min="0" step="0.01" name="min_rejection_distance_atr" value="{{cfg.signals.min_rejection_distance_atr}}"></label>
<label>Удаление для нового касания, ATR<input type="number" min="0" step="0.01" name="rearm_distance_atr" value="{{cfg.signals.rearm_distance_atr}}"></label>
{% for field,caption,maximum in [
('mid_touch_tolerance_atr','Допуск касания центра зоны, ATR',none),
('max_entry_distance_atr','Макс. удаление входа, ATR',none),
('min_shadow_to_range','Мин. тень / диапазон',1),
('min_shadow_to_body','Мин. тень / тело',none),
('short_max_close_position','SHORT · макс. позиция закрытия',1),
('long_min_close_position','LONG · мин. позиция закрытия',1),
('min_candle_range_atr','Мин. диапазон свечи, ATR',none)] %}
<label>{{caption}}<input type="number" min="0" {% if maximum is not none %}max="{{maximum}}"{% endif %}
step="any" name="{{field}}" value="{{cfg.signals[field] if cfg.signals[field] is not none else ''}}"></label>
{% endfor %}
<label>Историческая зона, свечей по краям<input type="number" min="1" step="1" name="signal_snapshot_display_bars" value="{{cfg.signals.signal_snapshot_display_bars}}"></label>
<small>Пустое поле свечного фильтра отключает его.</small>
<label>Горизонты оценки, свечей<input name="signal_evaluation_horizons" value="{{cfg.signals.evaluation_horizons|join(', ')}}"></label>
</div></fieldset>
<fieldset><legend>Ранние каналы</legend><div class="fields">
<label>Состояния для сигналов<select name="signal_allowed_states">{% for value in ('CONFIRMED','FORMING','FORMING,CONFIRMED') %}
<option value="{{value}}" {% if cfg.signals.signal_allowed_states|join(',') == value %}selected{% endif %}>{{value}}</option>{% endfor %}</select></label>
<label>Trend Health для FORMING<input name="allowed_forming_health_states" value="{{cfg.signals.allowed_forming_health_states|join(', ')}}"></label>
<label>Лимит BREAKOUT_PENDING, свечей<input type="number" min="1" step="1" name="max_breakout_pending_bars" value="{{cfg.channel.max_breakout_pending_bars or ''}}"></label>
{% for field, caption in discovery_switches %}
<label>{{caption}}<select name="{{field}}"><option value="true" {% if cfg.channel[field] %}selected{% endif %}>Да</option><option value="false" {% if not cfg.channel[field] %}selected{% endif %}>Нет</option></select></label>
{% endfor %}
</div></fieldset>
<fieldset><legend>Trend Health и Adaptive Rearm</legend><div class="fields">
{% for field,caption in [('enable_trend_health_filter','Фильтр Trend Health'),
('enable_adaptive_rearm','Adaptive Rearm'),('require_new_correction','Требовать новую коррекцию'),
('show_rearm_points','Показывать точки Rearm'),('show_rearm_level','Показывать уровень Rearm'),
('show_trend_health','Показывать Health Score')] %}
<label>{{caption}}<select name="{{field}}"><option value="true" {% if cfg.signals[field] %}selected{% endif %}>Да</option><option value="false" {% if not cfg.signals[field] %}selected{% endif %}>Нет</option></select></label>
{% endfor %}
<label>Допустимые состояния через запятую<input name="allowed_health_states" value="{{cfg.signals.allowed_health_states|join(', ')}}"></label>
<label>Режим Rearm<select name="rearm_mode">{% for mode in rearm_modes %}
<option {% if cfg.signals.rearm_mode==mode %}selected{% endif %}>{{mode}}</option>{% endfor %}</select></label>
{% for field,caption,minimum,maximum,step in health_fields %}
<label>{{caption}}<input type="number" min="{{minimum}}" {% if maximum is not none %}max="{{maximum}}"{% endif %}
step="{{step}}" name="{{field}}" value="{{cfg.signals[field]}}" required></label>
{% endfor %}
</div></fieldset><button name="action" value="download">Загрузить CSV</button><button class="secondary" name="action" value="calculate">Рассчитать и построить график</button></form>
{% if message %}<p class="msg {% if error %}error{% endif %}">{{message}}{% if csv_link %} <a href="{{csv_link}}">Скачать CSV</a>{% endif %}</p>{% endif %}
{% if chart %}<article class="card" id="selected-chart"><h2>{{chart.instrument}} · {{chart.timeframe}} · {{chart.start_date}} — {{chart.end_date}}</h2><p><a id="data-link" href="{{chart.data_url}}">Данные CSV</a> · <a id="pivot-link" href="{{chart.pivot_url}}">ZigZag CSV</a> · <a id="channel-link" href="{{chart.channel_url}}">История канала CSV</a> · <a id="versions-link" href="{{chart.versions_url}}">Версии JSON</a> · <a id="lifecycle-link" href="{{chart.lifecycle_url}}">Жизненный цикл JSON</a> · <a id="evaluation-link" href="{{chart.evaluation_url}}">Оценка CSV</a> · <a id="image-link" href="{{chart.image_url}}">PNG</a></p><div class="chart-wrap" id="chart-wrap"><img id="chart-image" class="chart" src="{{chart.image_url}}" alt="График {{chart.instrument}}">
<div id="chart-markers" class="chart-markers"></div><div id="chart-tip" class="chart-tip" role="tooltip" hidden></div></div>
<div class="sliderrow"><strong>Период построения: <span id="candle-count">{{chart.used_candles}}</span> из {{chart.candles}} свечей</strong><small id="slider-status"></small></div>
<p><a id="signals-link" href="{{chart.signals_url}}">Сигналы CSV</a> · <a id="signal-eval-link" href="{{chart.signal_evaluation_url}}">Оценка сигналов CSV</a> · <a id="touch-events-link" href="{{chart.touch_events_url}}">Касания и отмены CSV</a> · <a id="signals-json-link" href="{{chart.signals_json_url}}">Сигналы JSON</a></p>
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
async function recalculate(){if(busy){pending=true;return}busy=true;const wanted=slider.value;status.textContent='Пересчёт…';try{const payload=Object.fromEntries(new FormData(form));payload.build_period_candles=wanted;const response=await fetch('/recalculate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const result=await response.json();if(!response.ok)throw Error(result.error||'Ошибка расчёта');if(slider.value===wanted){document.getElementById('chart-image').src=result.image_url;document.getElementById('image-link').href=result.image_url;document.getElementById('pivot-link').href=result.pivot_url;document.getElementById('channel-link').href=result.channel_url;document.getElementById('versions-link').href=result.versions_url;document.getElementById('lifecycle-link').href=result.lifecycle_url;document.getElementById('evaluation-link').href=result.evaluation_url;for(const [id,url] of [['signals-link',result.signals_url],['signal-eval-link',result.signal_evaluation_url],['touch-events-link',result.touch_events_url],['signals-json-link',result.signals_json_url],['comparison-csv',result.comparison_csv_url],['comparison-json',result.comparison_json_url]])document.getElementById(id).href=url;renderMetrics(result.evaluation);signalComparison=result.signal_comparison;filterComparison=result.filter_comparison;renderSignalStats();renderMarkers(result.signal_markers);updateFilterLinks(result);for(const [name,url] of Object.entries(result.discovery_urls))document.getElementById("download-"+name).href=url;status.textContent='Готово'}}catch(error){status.textContent=error.message}finally{busy=false;if(pending){pending=false;recalculate()}}}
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


HEALTH_FIELD_NAMES = {
    "health_structure_lookback": "Экстремумов структуры", "health_price_lookback": "Окно поведения цены, свечей",
    "health_geometry_horizon": "Горизонт геометрии, свечей", "health_touch_lookback": "Завершённых касаний",
    "health_bounce_evaluation_bars": "Окно оценки отскока, свечей",
    "health_min_structure_strength": "Мин. сила структуры", "health_min_inside_ratio": "Мин. доля закрытий внутри",
    "health_max_adverse_breakout_ratio": "Макс. доля неблагоприятных пробоев",
    "health_min_r2_high": "Мин. R² верхней границы", "health_min_r2_low": "Мин. R² нижней границы",
    "health_successful_bounce_fraction": "Глубина успешного отскока",
    "health_healthy_threshold": "Порог HEALTHY", "health_weakening_threshold": "Порог WEAKENING",
    "structure_weight": "Вес структуры", "price_behavior_weight": "Вес поведения цены",
    "geometry_weight": "Вес геометрии", "bounce_weight": "Вес отскоков",
    "health_max_slope_ratio": "Макс. отношение наклонов", "rearm_channel_fraction": "Rearm · доля ширины канала",
    "min_bars_between_signals": "Мин. свечей между сигналами",
}
HEALTH_FIELDS = [
    (key, caption, 1 if key in HEALTH_INTS or key == "health_max_slope_ratio" else 0,
     1 if key in HEALTH_RATIOS or key == "rearm_channel_fraction" else None,
     1 if key in HEALTH_INTS or key == "min_bars_between_signals" else "any")
    for key, caption in HEALTH_FIELD_NAMES.items()
]


DISCOVERY_SWITCHES = (
    ("parallel_candidates", "Параллельный поиск"), ("show_forming_channels", "Каналы FORMING"),
    ("show_confirmed_channels", "Каналы CONFIRMED"), ("show_rejected_candidates", "Отклонённая геометрия"),
    ("show_detection_events", "Метки обнаружения и задержки"), ("show_forming_signals", "Сигналы FORMING"),
    ("show_confirmed_signals", "Сигналы CONFIRMED"),
)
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
        for field in ("deviation_mode", "deviation", "atr_period", "min_bars_between_pivots", "depth"):
            cfg["zigzag"][field] = values[field]
        for field in ("regression_mode", "weight_decay", "stability_lambda", "stability_anchor_count", "stability_anchor_weight_start", "stability_anchor_weight_end", "enable_geometry_constraints", "max_origin_shift_atr", "max_historical_shift_atr", "max_slope_change_atr", "geometry_horizon_bars", "min_channel_width_atr", "max_channel_slope_ratio", "breakout_confirmation_bars", "breakout_distance_atr", "freeze_channel_during_breakout", "show_previous_version", "show_unstabilized_wls", "show_stability_anchors", "show_stability_metrics", "zone_mode", "zone_atr_multiplier", "residual_metric", "residual_scale", "touch_mode", "show_zone_mid", "show_zone_inner", "show_zone_outer", "show_zone_fill", "show_zone_width_labels", "forming_min_high_pivots", "forming_min_low_pivots", "confirmed_min_high_pivots", "confirmed_min_low_pivots", "max_structure_violations", "equal_pivot_atr_tolerance", "touch_atr_tolerance", "breakout_atr_tolerance", "evaluation_horizon", "max_lookback_bars", "view_mode", "build_period_candles"):
            if field in values:
                cfg["channel"][field] = values[field]
        for old, new in (("min_high_pivots", "confirmed_min_high_pivots"), ("min_low_pivots", "confirmed_min_low_pivots")):
            if old in values and new not in values:
                cfg["channel"][new] = values[old]
        for field in ["max_breakout_pending_bars", *(name for name, _ in DISCOVERY_SWITCHES)]:
            if field in values:
                cfg["channel"][field] = values[field]
        for field in SIGNAL_DEFAULTS.keys() - {"evaluation_horizons"}:
            if field in values:
                cfg["signals"][field] = values[field]
        if "signal_evaluation_horizons" in values:
            cfg["signals"]["evaluation_horizons"] = [int(x.strip()) for x in str(values["signal_evaluation_horizons"]).split(",")]
        return validate_chart_config(cfg)

    def chart_payload(result: dict) -> dict:
        folder = Path(result["chart_png"]).parent.name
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
                "signals_json_url": url_for("chart_file", filename=f"{folder}/signals.json")}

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
                                      health_fields=HEALTH_FIELDS, rearm_modes=REARM_MODES,
                                      discovery_switches=DISCOVERY_SWITCHES, discovery_downloads=DISCOVERY_DOWNLOADS)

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
