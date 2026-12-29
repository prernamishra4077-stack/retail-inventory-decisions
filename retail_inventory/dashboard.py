"""One-screen dashboard for one item and store, built by code from the same tools as the report (no language model, no database):
four summary cards, past sales with the forecast and its likely range, the stock over the coming days, the top reasons for the risk,
'what if' rows, and the same item in every store."""
import html
import inspect
import math
from urllib.parse import urlencode

import numpy as np

from . import batch, pipeline, plain, stockout_model
from .tools import forecast as demand
from .tools.decision import decide_order
from .tools.inventory import _tables, get_inventory
from .history import ACTIONS, ALL
from . import daily

HISTORY_WEEKS = 13
RANGE_DAYS = 91             # the likely range comes from the last 13 weeks: a full year gave a far wider band (it includes near-empty weeks) with no better accuracy
# Share of real weekly sales that fell inside the shown range, measured on 500 series (4 weeks each) after the cutoff day; see range_coverage().
MEASURED_COVERAGE = 0.80     # used only when the forecast evaluation has not been run

WHAT_IFS = (('As things are now', {}),
            ('Sales 15% higher than forecast', {'demand_factor': 1.15}),
            ('Sales 15% lower than forecast', {'demand_factor': 0.85}),
            ('Supplier 3 days slower', {'extra_lead_days': 3}),
            ('Unsold stock twice as costly', {'waste_multiplier': 2.0}),
            ('A missed sale costs 3x its profit', {'missed_sale_multiplier': 3.0}),
            ('Storage 20% more costly', {'holding_multiplier': 1.2}),
            ('Lost-sales cost doubles', {'missed_sale_multiplier': 2.0}),
            ('Target: not running out 80% of the time', {'target_service_level': 0.8}),
            ('Target: not running out 95% of the time', {'target_service_level': 0.95}))
DECISION_KEYS = ('review_days', 'waste_multiplier', 'missed_sale_multiplier', 'max_stockout_prob', 'order_budget')


def weekly_outlook(item_id, store_id, weeks=4):
    """Past weekly sales, the forecast per week and a likely range (10th to 90th percentile of this item's own past weeks, scaled to the forecast)."""
    y, error = demand._history(item_id, store_id, demand.today())
    fc = demand.forecast_demand(item_id, store_id)
    if error or not fc['ok']:
        return None
    n = min(HISTORY_WEEKS, len(y) // 7)
    past = [float(v) for v in np.asarray(y[-7 * n:], float).reshape(n, 7).sum(1)] if n else []
    daily = demand.daily_for_window(fc['forecast_daily'], 7 * weeks)
    quantiles = demand.forecast_quantiles(item_id, store_id, weeks)
    if quantiles:                               # P10/P50/P90 from how far off the forecast was on past dates
        return {'past': past, 'future': [{'expected': q['expected'], 'p50': q['p50'], 'low': min(q['p10'], q['expected']), 'high': max(q['p90'], q['expected'])} for q in quantiles],
                'coverage': demand.saved_weights()['coverage']['inside_p10_p90']}
    totals = np.asarray(demand.window_totals(y[-RANGE_DAYS:], 7), float)
    future = []
    for k in range(weeks):
        expected = float(np.sum(daily[7 * k:7 * k + 7]))
        scale = expected / totals.mean() if len(totals) and totals.mean() >= 1.0 else 1.0
        low, high = (np.percentile(totals * scale, [10, 90]) if len(totals) else (0.0, 0.0))
        future.append({'expected': expected, 'low': float(min(low, expected)), 'high': float(max(high, expected))})
    return {'past': past, 'future': future, 'coverage': MEASURED_COVERAGE}


def range_coverage(n=500, seed=1):
    """How often the real weekly sales after the cutoff fell inside the shown range (the honest check of the band)."""
    data = demand._load()
    inside = total = 0
    for item, store in batch.pick_pairs(n, '', seed):
        out = weekly_outlook(item, store)
        if out is None:
            continue
        row = data['row_of_key'][f'{item}_{store}']
        for k, week in enumerate(out['future']):
            start = demand.DEFAULT_CUTOFF + 7 * k
            real = float(data['values'][row, start:start + 7].sum())
            inside += week['low'] - 0.5 <= real <= week['high'] + 0.5
            total += 1
    return inside / total if total else None


def stock_path(inv, daily, qty, expedite):
    """Units on the shelf at the end of each coming day, if sales follow the forecast and deliveries are on time."""
    lead = math.ceil(inv['supplier_mean_lead_time_days'])
    arrival = max(1, math.ceil(lead / 2)) if expedite else max(1, lead)
    stock, path = float(inv['on_hand']), [float(inv['on_hand'])]
    for day, sales in enumerate(daily, start=1):
        if inv['on_order_units'] and day == max(1, inv['on_order_arrives_in_days']):
            stock += inv['on_order_units']
        if day == arrival:
            stock += qty
        stock = max(0.0, stock - float(sales))
        path.append(stock)
    return path


def over_budget_best(out, budget):
    """When the answer is 'order nothing' only because every real order costs more than the spending limit, the cheapest choice overall
    (the one a manager should look at); else None."""
    if out['chosen']['order_qty'] or out['status'] != 'needs_approval':
        return None
    best = out['options'][0]                                   # options are sorted by expected cost
    if best['order_qty'] and best['order_cost'] > budget:
        return {'option': best['option'], 'order_qty': best['order_qty'], 'order_cost': best['order_cost'], 'stockout_prob': best['stockout_prob']}
    return None


def _order_cell(row):
    best = row.get('over_budget')
    if best:
        return f"nothing fits your spending limit<br><span class=\"sub\">best: {plain.units_text(best['option'], best['order_qty'])}, {plain.money(best['order_cost'])}, {best['stockout_prob']:.0%} risk</span>"
    return plain.units_text(row['option'], row['order_qty'])


def collect(item_id, store_id, settings=None):
    """All the numbers of the dashboard as plain data. Returns {'ok': False, 'error': ...} for an unknown item or a bad setting."""
    settings = {k: v for k, v in (settings or {}).items() if k in DECISION_KEYS and v is not None}
    inv = get_inventory(item_id, store_id)
    if not inv['ok']:
        return inv
    dec = decide_order(item_id, store_id, **settings)
    if not dec['ok']:
        return dec
    y, _ = demand._history(item_id, store_id, demand.today())
    fc = demand.forecast_demand(item_id, store_id)
    ch, window = dec['chosen'], dec['window_days']
    review = int(settings.get('review_days', 7))
    daily = demand.daily_for_window(fc['forecast_daily'], window)
    expected = float(np.sum(daily))
    totals = np.asarray(demand.window_totals(y[-RANGE_DAYS:], window), float)
    scale = expected / totals.mean() if len(totals) and totals.mean() >= 1.0 else 1.0
    low, high = np.percentile(totals * scale, [10, 90]) if len(totals) else (0.0, 0.0)
    reasons = stockout_model.explain(item_id, store_id, inv, y, review, ch['order_qty'], ch['expedite']) if dec['risk_source'] == 'trained_model' else None

    budget = settings.get('order_budget', 1500.0)
    what_ifs = []
    for label, change in WHAT_IFS:
        out = decide_order(item_id, store_id, **{**settings, **change}) if change else dec
        if out['ok']:
            c = out['chosen']
            what_ifs.append({'label': label, 'order_qty': c['order_qty'], 'option': c['option'], 'order_cost': c['order_cost'], 'stockout_prob': c['stockout_prob'],
                             'status': out['status'], 'risk_source': out['risk_source'],
                             'over_budget': over_budget_best(out, budget)})

    stores = []
    for store in sorted(_tables()['inventory']['store_id'].unique()):
        out = dec if store == store_id else decide_order(item_id, store, **settings)
        other = inv if store == store_id else get_inventory(item_id, store)
        if out['ok'] and other['ok']:
            c = out['chosen']
            per_day = out['expected_demand_window'] / out['window_days']
            stores.append({'store': store, 'stock': other['on_hand'] + other['on_order_units'], 'days_of_stock': (other['on_hand'] + other['on_order_units']) / per_day if per_day > 0 else None,
                           'expected': out['expected_demand_window'], 'window': out['window_days'], 'order_qty': c['order_qty'], 'option': c['option'],
                           'stockout_prob': c['stockout_prob'], 'status': out['status'], 'over_budget': over_budget_best(out, budget)})
    curve = decide_order(item_id, store_id, **{**settings, 'search_grid': True})
    history, history_note = [], None
    try:
        history = batch.history(item_id, store_id).astype(object).where(lambda f: f.notna(), None).to_dict('records')
    except Exception:
        history_note = 'The database is not reachable, so the approval history cannot be shown.'
    explanation = next((r for r in reversed(pipeline.read_audit()) if r.get('item') == item_id and r.get('store') == store_id and r.get('stages', {}).get('decision', {}).get('answer')), None)
    return {'curve': curve['options'] if curve['ok'] else [], 'history': history, 'history_note': history_note, 'explanation': explanation,
            'ok': True, 'item_id': item_id, 'store_id': store_id, 'settings': settings, 'inv': inv, 'decision': dec, 'chosen': ch, 'window': window, 'expected': expected,
            'low': float(min(low, expected)), 'high': float(max(high, expected)), 'outlook': weekly_outlook(item_id, store_id), 'without_order': stock_path(inv, daily, 0, False),
            'with_order': stock_path(inv, daily, ch['order_qty'], ch['expedite']), 'over_budget': over_budget_best(dec, budget), 'reasons': reasons, 'what_ifs': what_ifs, 'stores': stores}


# ---------- drawing
def _scale(top):
    return max(1.0, top * 1.1)


def _grid(width, height, left, bottom, top_value):
    out = []
    for i in range(5):
        v = top_value * i / 4
        y = height - bottom - (height - bottom - 12) * i / 4
        out.append(f'<line x1="{left}" x2="{width - 8}" y1="{y:.1f}" y2="{y:.1f}" stroke="#23314b"/><text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#8fa0bb">{v:,.0f}</text>')
    return out


def _points(pairs):
    return ' '.join(f'{x:.1f},{y:.1f}' for x, y in pairs)


def demand_chart(outlook):
    width, height, left, bottom = 760, 260, 56, 34
    past, future = outlook['past'], outlook['future']
    top = _scale(max(past + [w['high'] for w in future] + [1]))
    n = len(past) + len(future)

    def px(i):
        return left + 10 + i * (width - left - 30) / max(1, n - 1)

    def py(v):
        return height - bottom - v / top * (height - bottom - 12)
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Weekly sales so far and the forecast with its likely range">'] + _grid(width, height, left, bottom, top)
    start = len(past) - 1
    join = [(px(start), py(past[-1]))] if past else []
    band = join + [(px(len(past) + i), py(w['high'])) for i, w in enumerate(future)] + [(px(len(past) + i), py(w['low'])) for i, w in reversed(list(enumerate(future)))]
    out.append(f'<polygon points="{_points(band)}" fill="#60a5fa" fill-opacity="0.14"/>')
    out.append(f'<polyline points="{_points((px(i), py(v)) for i, v in enumerate(past))}" fill="none" stroke="#e6edf7" stroke-width="2"/>')
    out.append(f'<polyline points="{_points(join + [(px(len(past) + i), py(w["expected"])) for i, w in enumerate(future)])}" fill="none" stroke="#60a5fa" stroke-width="2" stroke-dasharray="6 4"/>')
    for i in range(n):
        label = f'{i - len(past)}w' if i < len(past) else f'+{i - len(past) + 1}w'
        if i % 2 == 0 or i >= len(past):
            out.append(f'<text x="{px(i):.1f}" y="{height - 14}" text-anchor="middle" font-size="10" fill="#8fa0bb">{label}</text>')
    out.append('</svg>')
    return ''.join(out)


def cost_chart(options, chosen):
    """Money you may lose for each order size, standard and fast delivery, with the recommended order marked."""
    width, height, left, bottom = 760, 250, 56, 34
    top_q = max([o['order_qty'] for o in options] + [chosen['order_qty'], 1])
    top = _scale(max(o['expected_cost'] for o in options))

    def px(q):
        return left + 10 + q * (width - left - 50) / top_q

    def py(v):
        return height - bottom - min(v, top) / top * (height - bottom - 12)
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Money you may lose for each order size">'] + _grid(width, height, left, bottom, top)
    for fast, color in ((False, '#60a5fa'), (True, '#b45309')):
        line = sorted((o['order_qty'], o['expected_cost']) for o in options if o['expedite'] == fast or o['order_qty'] == 0)
        out.append(f'<polyline points="{_points((px(q), py(c)) for q, c in line)}" fill="none" stroke="{color}" stroke-width="2"/>')
    out.append(f'<circle cx="{px(chosen["order_qty"]):.1f}" cy="{py(chosen["expected_cost"]):.1f}" r="6" fill="#22c55e"/>')
    for i in range(6):
        out.append(f'<text x="{px(top_q * i / 5):.1f}" y="{height - 14}" text-anchor="middle" font-size="10" fill="#8fa0bb">{top_q * i / 5:,.0f} units</text>')
    out.append('</svg>')
    return ''.join(out)


def stock_chart(without_order, with_order):
    width, height, left, bottom = 760, 230, 56, 34
    top = _scale(max(without_order + with_order + [1]))
    days = len(without_order) - 1

    def px(i):
        return left + 10 + i * (width - left - 30) / max(1, days)

    def py(v):
        return height - bottom - v / top * (height - bottom - 12)
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Stock over the coming days with and without the recommended order">'] + _grid(width, height, left, bottom, top)
    out.append(f'<polyline points="{_points((px(i), py(v)) for i, v in enumerate(without_order))}" fill="none" stroke="#ef4444" stroke-width="2" stroke-dasharray="6 4"/>')
    out.append(f'<polyline points="{_points((px(i), py(v)) for i, v in enumerate(with_order))}" fill="none" stroke="#22c55e" stroke-width="2.5"/>')
    for i in range(0, days + 1, max(1, days // 10)):
        out.append(f'<text x="{px(i):.1f}" y="{height - 14}" text-anchor="middle" font-size="10" fill="#8fa0bb">day {i}</text>')
    out.append('</svg>')
    return ''.join(out)


CSS = ''':root{color-scheme:dark;--bg:#0b1220;--panel:#121b2d;--line:#23314b;--text:#e6edf7;--muted:#8fa0bb;--accent:#818cf8;--good:#22c55e;--warn:#f59e0b;--bad:#ef4444}
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;background:var(--bg);color:var(--text)}main{max-width:1100px;margin:0 auto;padding:18px}
h1{font-size:1.35rem;margin:0 0 4px}h2{font-size:1.02rem;margin:0 0 8px}.sub{color:var(--muted);font-size:.88rem}form{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
input,select,button{padding:7px 10px;font-size:.92rem}button{background:#4f46e5;color:#fff;border:0;border-radius:4px;cursor:pointer}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px}
.card b{display:block;font-size:1.55rem;margin:4px 0}.card.warn{border-top:4px solid var(--warn)}.card.good{border-top:4px solid var(--good)}.card.bad{border-top:4px solid var(--bad)}
.panel{margin-top:12px;overflow-x:auto}.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}table{border-collapse:collapse;width:100%;font-size:.88rem}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}tr.here{background:#16324a}
svg{width:100%;height:auto}li{margin:6px 0}.card .days{display:block;border-top:1px solid var(--line);margin-top:8px;padding-top:6px}.card .days span{display:flex;justify-content:space-between;gap:8px}
\n.card .days b{display:inline;font-size:inherit;margin:0;white-space:nowrap}
details.more>summary{cursor:pointer;font-weight:600;margin-top:14px;padding:10px 0}.up{color:var(--bad);font-weight:600}.down{color:var(--good);font-weight:600}.shell{display:grid;grid-template-columns:270px 1fr;
min-height:100vh}
#side{background:var(--panel);border-right:1px solid var(--line);position:sticky;top:0;height:100vh;overflow:auto}
#side h2{margin:14px 14px 2px}#side p{margin:0 14px 8px}.qrow{display:flex;gap:8px;align-items:flex-start;padding-left:14px;border-top:1px solid var(--line)}.qrow .pick{margin-top:12px}.qrow .q{flex:1;padding-left:0}#bulk{padding:0 14px 8px}
.q{display:block;padding:8px 14px;color:inherit;text-decoration:none}.q:hover{background:#1a263d}.q.sel{background:#252a5e}.q b{display:block}
.tag{display:inline-block;margin:3px 4px 0 0;padding:1px 7px;border-radius:10px;background:#3a2c0b;color:#fbbf24;font-size:.75rem}main{width:100%;box-sizing:border-box;min-width:0}
#decide input:not([type=radio]),#decide textarea{display:block;width:100%;max-width:420px;box-sizing:border-box;margin:3px 0 8px;padding:6px;font:inherit}#decide label{display:block}
#decide button{margin-right:8px;font-weight:600}#decide .chg{background:#b45309}#decide .no{background:#b91c1c}#msg{margin-top:8px}.warnline{color:var(--warn)}
@media(max-width:1150px){.cards{grid-template-columns:1fr 1fr}.two{grid-template-columns:1fr}.shell{grid-template-columns:230px 1fr}}
@media(max-width:640px){.shell{grid-template-columns:1fr}#side{position:static;height:auto;max-height:40vh}.cards{grid-template-columns:1fr}}
a{color:var(--accent)}input,select,textarea{background:#0e1626;color:var(--text);border:1px solid var(--line);border-radius:6px}button:disabled{opacity:.45;cursor:default}
.brand{padding:14px 14px 6px;font-weight:700;font-size:1.05rem}.menu{display:flex;flex-direction:column;gap:2px;padding:0 8px 10px;border-bottom:1px solid var(--line)}
.menu a{padding:8px 10px;border-radius:8px;color:var(--text);text-decoration:none;font-size:.92rem}.menu a:hover{background:#1a263d}.menu a.on{background:#3730a3;color:#fff}
@media(max-width:640px){.menu{flex-direction:row;flex-wrap:wrap}}'''

SETTING_FIELDS = (('cover_days', 'review_days', 'Days the order should last', '1', '60'), ('max_stockout_prob', 'max_stockout_prob', 'Acceptable risk of running out (0 to 1)', '0', '1'),
                  ('order_budget', 'order_budget', 'Spending limit ($)', '0', ''), ('missed_sale_multiplier', 'missed_sale_multiplier', 'Cost of a missed sale (x profit)', '0', '20'),
                  ('waste_multiplier', 'waste_multiplier', 'Cost of unsold stock (x usual)', '0', '10'))

# The waiting orders on the left and the approve / change / reject form: the only parts that need the database.
SCRIPT = r'''
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const box=document.querySelector('[name=item]');
box.addEventListener('input',()=>{if(box.value.trim().length<3)return;fetch('items?q='+encodeURIComponent(box.value)).then(r=>r.ok?r.json():[])
.then(l=>{$('items').replaceChildren(...l.map(v=>{const o=document.createElement('option');o.value=v;return o}))})});
$('pick').addEventListener('submit',()=>{$('pick').querySelectorAll('input[type=number]').forEach(e=>{if(e.value==='')e.disabled=true})});
let rows=[],cur=null;
const here=new URLSearchParams(location.search);
function draw(){
  const tags=r=>(r.reason_tags||[]).map(t=>`<span class="tag">${esc(t)}</span>`).join('');
  if($('bulk'))$('bulk').hidden=!rows.length;
  $('list').innerHTML=rows.map(r=>`<div class="qrow">${tick(r)}<a class="q${cur&&r.id===cur.id?' sel':''}" href="${esc(r.page_url)}"><b>${esc(r.item_id)} / ${esc(r.store_id)}</b>
<span class="sub">order ${esc(r.order_text)}, $${(r.order_cost||0).toFixed(2)}</span>
<br>${tags(r)}</a></div>`).join('')
    ||'<p class="sub">Nothing is waiting.</p>';
  document.querySelectorAll('.pick').forEach(c=>c.onchange=counted);counted();
}
function tick(r){return `<input type="checkbox" class="pick" value="${r.id}" aria-label="Tick ${esc(r.item_id)} ${esc(r.store_id)}">`;}
function ticked(){const ids=[...document.querySelectorAll('.pick:checked')].map(c=>+c.value);return rows.filter(r=>ids.includes(r.id));}
const dollars=list=>'$'+list.reduce((s,r)=>s+(r.order_cost||0),0).toFixed(2);
let viewer=false;
function counted(){
  if(!$('many'))return;
  const t=ticked();
  $('many').textContent=t.length?`Approve ${t.length} (${dollars(t)})`:'Approve ticked';
  $('many').disabled=viewer||!t.length;
  $('all').checked=t.length>0&&t.length===rows.length;
}
if($('all'))$('all').onchange=()=>{document.querySelectorAll('.pick').forEach(c=>c.checked=$('all').checked);counted();};
if($('many'))$('many').onclick=()=>{
  const t=ticked();
  let who=$('who')?$('who').value.trim():'';
  try{who=who||localStorage.getItem('reviewer')||''}catch(e){}
  who=who||(prompt('Your name')||'').trim();
  if(!who){$('bulkmsg').textContent='Please give your name first.';return;}
  if(!confirm(`Approve ${t.length} orders costing ${dollars(t)} in total? Each one is approved as recommended.`))return;
  try{localStorage.setItem('reviewer',who)}catch(e){}
  $('many').disabled=true;$('bulkmsg').textContent='Approving...';
  send('review-queue/approve',{ids:t.map(r=>r.id),reviewer:who},$('bulkmsg'),j=>{
    const next=rows.find(r=>!j.approved.includes(r.id)&&!j.failed.some(f=>f.id===r.id));
    const text=`Saved: ${j.approved.length} orders approved.`+(j.failed.length?` ${j.failed.length} not approved: ${j.failed[0].error}.`:'');
    try{sessionStorage.setItem('saved',text)}catch(e){}
    location.href=next?next.page_url:location.href;},counted);
};
function planRow(p){
  const text=`${esc(p.delivery)}: ${p.order_qty} units, $${p.order_cost.toFixed(2)}, ${Math.round(p.stockout_prob*100)}% risk`+(p.recommended?' (recommended)':'');
  return `<label><input type="radio" name="delivery" value="${esc(p.delivery)}"${p.recommended?' checked':''}> ${text}</label>`;
}
function form(){
  const d=$('decide');
  if(!d)return;
  if(!cur){$('nothing').hidden=false;$('act').hidden=true;return;}
  $('nothing').hidden=true;$('act').hidden=false;$('qty').value=cur.order_qty;
  const list=cur.delivery_choices||[];
  const old=list.length<2?'<p class="warnline">This entry was made by an older version: there is no delivery choice. Run a new batch.</p>':'';
  const differs=String(cur.order_qty)!==d.dataset.qty?`<p class="warnline">The waiting entry says ${cur.order_qty} units; this page now works out ${esc(d.dataset.qty)}. Approving saves the entry's figure.</p>`:'';
  $('plans').innerHTML=old+differs+(list.length<2?'':'<b>Delivery</b>'+list.map(planRow).join(''));
  document.querySelectorAll('[name=delivery]').forEach(e=>e.onchange=()=>{const p=list.find(x=>x.delivery===e.value);if(p)$('qty').value=p.order_qty});
}
function load(first){
  fetch('review-queue?limit=200').then(async r=>{
    const j=await r.json();
    if(!r.ok||!Array.isArray(j)){$('list').innerHTML='<p>'+esc(typeof j.detail==='string'?j.detail:'The queue could not be loaded.')+'</p>';if($('nothing'))$('nothing').textContent='The waiting orders could not be loaded, so nothing can be approved now.';
      return;}
    rows=j;
    if(!location.search&&rows.length){location.replace(rows[0].page_url);return;}
    const d=$('decide');
    if(first&&d)cur=rows.find(x=>String(x.id)===here.get('review'))||rows.find(x=>x.item_id===d.dataset.item&&x.store_id===d.dataset.store)||null;
    draw();if(first)form();
  }).catch(()=>{$('list').innerHTML='<p>The server did not answer. Is it running?</p>'});
}
try{if($('who'))$('who').value=localStorage.getItem('reviewer')||''}catch(e){}
document.querySelectorAll('[data-d]').forEach(b=>b.onclick=()=>{
  if(!cur)return;
  const d=b.dataset.d,who=$('who').value.trim();
  if(!who){$('msg').textContent='Please type your name first.';return;}
  try{localStorage.setItem('reviewer',who)}catch(e){}
  const body={decision:d,reviewer:who,note:$('note').value};
  const picked=document.querySelector('[name=delivery]:checked');
  if(picked&&d!=='reject')body.delivery=picked.value;
  if(d==='change')body.final_qty=$('qty').value===''?null:+$('qty').value;
  const buttons=on=>document.querySelectorAll('[data-d]').forEach(x=>x.disabled=!on);
  buttons(false);$('msg').textContent='Saving...';
  send(`review-queue/${cur.id}/resolve`,body,$('msg'),j=>{
      const saved=`Saved: ${cur.item_id} / ${cur.store_id} ${j.state}, quantity ${j.final_qty}${j.delivery?', '+j.delivery+' delivery':''}.`;
      const at=rows.findIndex(x=>x.id===cur.id),next=rows.slice(at+1).concat(rows.slice(0,Math.max(at,0))).find(x=>x.id!==cur.id);
      $('act').hidden=true;
      if(next){try{sessionStorage.setItem('saved',saved+' This is the next one.')}catch(e){}location.href=next.page_url;return;}
      $('msg').textContent=saved+' Nothing else is waiting.';cur=null;load(false);},()=>buttons(true));
});
function send(url,body,out,done,failed){
  fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}).then(async r=>{
    const j=await r.json();
    if(r.ok)done(j);else{out.textContent='Not done: '+(typeof j.detail==='string'?j.detail:Array.isArray(j.detail)?j.detail.map(x=>x.loc[x.loc.length-1]+': '+x.msg).join('; '):'please check the values');failed();}
  }).catch(()=>{out.textContent='The server did not answer.';failed();});
}
if($('buyer'))try{$('buyer').value=localStorage.getItem('reviewer')||''}catch(e){}
if($('place'))$('place').onclick=()=>{
  const who=$('buyer').value.trim(),o=$('order');
  if(!who){$('placed').textContent='Please type your name first.';return;}
  try{localStorage.setItem('reviewer',who)}catch(e){}
  $('place').disabled=true;
  const picked=document.querySelector('[name=place]:checked');
  send('orders',{item:o.dataset.item,store:o.dataset.store,name:who,delivery:picked?picked.value:null},$('placed'),j=>{
    $('placed').textContent=`Ordered ${j.qty} units, ${j.delivery} delivery, arrives in ${j.arrives_in_days} days. Reload to see the new stock.`;},()=>{$('place').disabled=false});
};
fetch('whoami').then(r=>r.ok?r.json():null).then(u=>{
  if(!u||!u.login)return;
  ['who','buyer'].forEach(id=>{if($(id)){$(id).value=u.user;$(id).readOnly=true;}});
  if(u.role!=='manager'){
    viewer=true;counted();
    document.querySelectorAll('[data-d],#place').forEach(b=>b.disabled=true);
    if($('msg'))$('msg').textContent='You are logged in as a viewer: only a manager can decide.';
  }
});
try{const s=sessionStorage.getItem('saved');if(s&&$('flash')){$('flash').textContent=s;$('flash').hidden=false;}sessionStorage.removeItem('saved')}catch(e){}
load(true);
'''


MENU = (('overview', 'Overview'), ('./', 'Decisions'), ('history', 'History'), ('tuning', 'Compare settings'), ('docs', 'API'))


def menu(active):
    here = ' class="on" aria-current="page"'
    links = ''.join(f'<a href="{url}"{here if url == active else ""}>{name}</a>' for url, name in MENU)
    return f'<div class="brand">Retail Inventory</div><nav class="menu">{links}</nav>'


def _page(body, item_id='', store_id='', settings=None):
    """The one screen: waiting orders on the left, the chosen product on the right."""
    try:
        stores = sorted(_tables()['inventory']['store_id'].unique())
    except Exception:                               # the data files are missing: the form still shows, with the message below it
        stores = [store_id] if store_id else []
    options = ''.join(f'<option{" selected" if s == store_id else ""}>{html.escape(s)}</option>' for s in stores)
    given = settings or {}
    usual = {name: f'{p.default:g}' for name, p in inspect.signature(decide_order).parameters.items() if isinstance(p.default, (int, float))}   # what an empty box means
    fields = ''.join(f'<label>{label} <span class="sub">(usual: {usual[key]})</span><br><input type="number" step="any" name="{name}" min="{low}" max="{high}" '
                     f'value="{html.escape(str(given.get(key, "")))}" placeholder="{usual[key]}"></label>' for name, key, label, low, high in SETTING_FIELDS)
    return (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Reorder decisions</title><style>{CSS}</style></head><body><div class="shell">'
            f'<aside id="side">{menu("./")}<h2>Waiting for approval</h2>'
            '<p class="sub">Biggest orders first. Click one to check it, or tick several to approve together.</p>'
            '<div id="bulk" hidden><label><input type="checkbox" id="all"> Select all</label> <button type="button" id="many" disabled>Approve ticked</button><p class="sub" id="bulkmsg" role="status"></p></div><div id="list">loading...</div></aside><main>'
            f'<h1>Reorder decisions</h1>{_FLASH}{_day_bar()}<form id="pick" method="get" action="./"><input name="item" value="{html.escape(item_id)}" list="items" placeholder="item, e.g. FOODS_3_090" autocomplete="off">'
            f'<datalist id="items"></datalist><select name="store">{options}</select><button>Show</button>'
            f'<details{" open" if given else ""} style="flex-basis:100%"><summary>Settings</summary><div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:6px">{fields}</div></details></form>'
            f'{body}</main></div><script>{SCRIPT}</script></body></html>')


def _status(status):
    return 'manager must approve' if status == 'needs_approval' else 'ok'


def _days_lines(lead, review):
    """Two short lines under the sales figure: how long each delivery takes, and the days of sales planned for after it arrives."""
    return (f'<span class="days"><span>Standard delivery takes<b>{lead:g} days</b></span><span>Fast delivery takes<b>{plain.fast_days(lead):g} days</b></span>'
            f'<span>Then planned after arrival<b>{review:g} days</b></span></span>')


def render(data):
    money = plain.money
    ch, dec, inv = data['chosen'], data['decision'], data['inv']
    limit = data['settings'].get('max_stockout_prob', dec['risk_limit'])
    stock = inv['on_hand'] + inv['on_order_units']
    needs = dec['status'] == 'needs_approval'

    def card(tone, title, value, sub):
        return f'<div class="card {tone}">{title}<b>{value}</b><span class="sub">{sub}</span></div>'
    cards = [card('warn' if stock < data['expected'] else 'good', 'Stock you have', f'{stock:,} units', f"{inv['on_hand']:,} on the shelf, {inv['on_order_units']:,} on the way"),
             card('', f"Expected sales, next {data['window']} days", f"{data['expected']:,.0f} units",
                  f"likely between {data['low']:,.0f} and {data['high']:,.0f}" + _days_lines(dec['lead_time_mean_days'], int(data['settings'].get('review_days', 7)))),
             card('good' if ch['stockout_prob'] <= limit else 'bad', 'Chance of running out', f"{ch['stockout_prob']:.0%}", f'with the recommended order; your limit is {limit:.0%}'),
             card('warn' if needs else 'good', 'Recommended order', 'Nothing fits your limit' if data['over_budget'] else plain.units_text(ch['option'], ch['order_qty']),
                  f"best choice costs {money(data['over_budget']['order_cost'])} for {plain.units_text(data['over_budget']['option'], data['over_budget']['order_qty'])}; a manager decides" if data['over_budget']
                  else f"you pay {money(ch['order_cost'])}; {_status(dec['status'])}")]
    query = urlencode({'item': data['item_id'], 'store': data['store_id'], 'format': 'html',
                       **{('cover_days' if k == 'review_days' else k): v for k, v in data['settings'].items()}})
    body = [f"<p class=\"sub\">{html.escape(data['item_id'])} at {html.escape(data['store_id'])}. <a href=\"report?{html.escape(query)}\" target=\"_blank\">Full report (to read or print)</a></p>",
            f'<div class="cards">{"".join(cards)}</div>']
    if needs:
        body.append('<div class="panel"><h2>Why a manager must approve</h2>' + html.escape('; '.join(plain.reason_text(r) for r in dec['reasons'])) + '.</div>')
    body.append(_decide_panel(data))
    body.append(_place_panel(data))
    if dec.get('waived_reasons'):
        body.append(f'<div class="panel">The chance of running out is above your limit, but this order costs {money(ch["order_cost"])}, not more than {money(dec["manager_above"])}, so it needs no approval.</div>')
    simulated = ch.get('stockout_prob_simulated')
    if simulated is not None and abs(simulated - ch['stockout_prob']) > 0.2:
        body.append(f'<div class="panel"><h2>The two risk estimates disagree</h2>The trained model says {ch["stockout_prob"]:.0%}, the what-if simulation says {simulated:.0%}. '
                    'On past data the trained model was closer on average, but check this one before relying on it.</div>')
    body.append(_delivery_panel(data))
    body.append(_money_lost_panel(data))
    if data['outlook']:
        note = 'Solid line: what was sold each week. Dashed: forecast. Shaded: likely range (1-in-10 low to 1-in-10 high week).'
        note += f' On past dates the real weekly sales fell inside this range {data["outlook"]["coverage"]:.0%} of the time.'
        body.append(f'<div class="panel"><h2>Weekly sales and forecast</h2>{demand_chart(data["outlook"])}<div class="sub">{note}</div></div>')
    body.append(f'<div class="panel"><h2>Stock over the next {data["window"]} days</h2>{stock_chart(data["without_order"], data["with_order"])}'
                '<div class="sub">Red dashed: if you order nothing. Green: with the recommended order. Both assume sales follow the forecast and deliveries are on time, '
                'so real life can differ; the chance of running out above allows for that.</div></div>')
    if data['reasons']:
        items = ''.join(f'<li>{html.escape(r["label"])}: <span class="{"up" if r["raises"] else "down"}">{"raises" if r["raises"] else "lowers"} the risk</span></li>' for r in data['reasons'])
        reasons = f'<ol>{items}</ol><div class="sub">The three things that move the trained model the most for this order, compared with its average situation. They explain the model, not cause and effect.</div>'
    else:
        reasons = '<p class="sub">No reasons to show: the trained model was not used for this plan, so the risk comes from the what-if simulation.</p>'
    body.append('<details class="more"><summary>More detail: reasons, what-ifs, every store, cost by order size, AI explanation, history</summary>')
    facts = (f"<ul><li>Supplier delivers in about {dec['lead_time_mean_days']:g} days and is on time {dec['supplier_on_time_rate']:.0%} of the time</li>"
             f"<li>A unit is lost only if it is still unsold after {dec['shelf_life_days'] or 365} days</li><li>Order cost {money(inv['unit_cost'])} per unit, sold at {money(inv['sell_price'])}</li></ul>")
    body.append(f'<div class="two"><div class="panel"><h2>Top reasons for the risk</h2>{reasons}</div><div class="panel"><h2>Facts behind it</h2>{facts}</div></div>')
    here = ' class="here"'

    def table_row(highlight, cells):
        return f'<tr{here if highlight else ""}>' + ''.join(f'<td>{c}</td>' for c in cells) + '</tr>'
    rows = ''.join(table_row(n == 0, [html.escape(w['label']), _order_cell(w), money(w['order_cost']),
                                      f"{w['stockout_prob']:.0%}" + ('' if w['risk_source'] == 'trained_model' else ' *'), _status(w['status'])]) for n, w in enumerate(data['what_ifs']))
    star = ''
    if any(w['risk_source'] != 'trained_model' for w in data['what_ifs']):
        star = '<div class="sub">* from the what-if simulation, because the trained model does not cover this case; do not compare it directly with the other rows.</div>'
    body.append(f'<div class="panel"><h2>What if things change?</h2><table><tr><th>Situation</th><th>Order</th><th>You pay</th><th>Chance of running out</th><th>Approval</th></tr>{rows}</table>{star}</div>')

    def store_row(s):
        link = './?' + urlencode({'item': data['item_id'], 'store': s['store']})
        lasts = '-' if s['days_of_stock'] is None else f"{s['days_of_stock']:.0f}"
        return table_row(s['store'] == data['store_id'], [f'<a href="{html.escape(link)}">{html.escape(s["store"])}</a>', f"{s['stock']:,}", lasts, f"{s['expected']:,.0f} in {s['window']} days",
                                                          _order_cell(s), f"{s['stockout_prob']:.0%}", _status(s['status'])])
    rows = ''.join(store_row(s) for s in data['stores'])
    body.append('<div class="panel"><h2>This item in every store</h2><table><tr><th>Store</th><th>Stock</th><th>Days it lasts</th><th>Expected sales</th><th>Recommended</th><th>Chance of running out</th>'
                f'<th>Approval</th></tr>{rows}</table></div>')
    body.append(_cost_panel(data) + _explanation_panel(data) + _history_panel(data) + '</details>')
    body.append('<p class="sub">Sales are real (M5 Walmart data). Stock, suppliers and costs are made up, so treat the numbers as a demonstration, not as money saved.</p>')
    return _page(''.join(body), data['item_id'], data['store_id'], data['settings'])


def _rows(header, rows):
    return ('<table><tr>' + ''.join(f'<th>{h}</th>' for h in header) + '</tr>'
            + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows) + '</table>')


def _decide_panel(data):
    """Approve, change or reject the waiting order for this product and store (the script fills it from the review queue)."""
    return (f'<div class="panel" id="decide" data-item="{html.escape(data["item_id"])}" data-store="{html.escape(data["store_id"])}" data-qty="{data["chosen"]["order_qty"]}"><h2>Your decision</h2>'
            '<p class="sub" id="nothing">Nothing is waiting for approval for this product in this store.</p><div id="act" hidden><div id="plans"></div>'
            '<label>Your name<input id="who" placeholder="required"></label><label>Quantity if you change it<input id="qty" type="number" min="0"></label>'
            '<label>Note<textarea id="note" rows="2" placeholder="required for Reject and Change"></textarea></label>'
            '<button type="button" data-d="approve">Approve</button><button type="button" class="chg" data-d="change">Change</button><button type="button" class="no" data-d="reject">Reject</button></div>'
            '<div id="msg"></div></div>')


def _place_panel(data):
    """A button for an order that needs no approval. Only with the usual settings: the server works it out with those."""
    dec = data['decision']
    if dec['status'] != 'order':
        return ''
    if data['settings']:
        return '<div class="panel"><h2>Place order</h2><p class="sub">Clear the changed settings to place an order: orders use the usual settings.</p></div>'
    plans = [c for c in dec.get('delivery_choices', []) if c['order_qty'] and c['within_budget'] and (c['stockout_prob'] <= dec['risk_limit'] or c['order_cost'] <= dec['manager_above'])]
    options = ''.join(f'<label><input type="radio" name="place" value="{c["delivery"]}"{" checked" if c["recommended"] else ""}> {c["delivery"]}: {c["order_qty"]} units, '
                      f'{plain.money(c["order_cost"])}, arrives in {c["arrives_in_days"]:g} days{" (recommended)" if c["recommended"] else ""}</label>' for c in plans)
    return (f'<div class="panel" id="order" data-item="{html.escape(data["item_id"])}" data-store="{html.escape(data["store_id"])}"><h2>Place order</h2>'
            f'<p class="sub">This order needs no approval. Nothing is ordered until you press the button.</p>{options}'
            '<label>Your name<input id="buyer" placeholder="required"></label><button type="button" id="place">Place order</button><div id="placed"></div></div>')


def _day_bar():
    """Which day the stock shows. It moves by itself with the computer's date."""
    try:
        day = demand.today()
        date = str(demand._load()['dates'][day - 1])[:10]
    except Exception:                               # the data files are missing
        return ''
    now = daily.status()
    extra = ''
    if now:
        last = daily.date_of(now['start'], now['skipped'], now['round'], 1941)
        extra = f' Round {now["round"]}. It moves by itself each day; the stock starts again after {last:%d %B}.'
        if now['done_day'] != now['day']:
            extra += ' <b>Working out today\'s orders: reload in a minute.</b>'
    return f'<div class="panel" id="day">Stock at the end of <b>day {day}</b> (sales data of {date}).{extra}</div>'


def _delivery_panel(data):
    choices = data['decision'].get('delivery_choices', [])
    if len(choices) < 2:
        return ''
    rows = [[c['delivery'].title() + (' (recommended)' if c['recommended'] else ''), c['order_qty'], plain.money(c['order_cost']) + ('' if c['within_budget'] else ' (over your limit)'),
             f"{c['arrives_in_days']:g} days" if c['order_qty'] else '-', f"{c['stockout_prob']:.0%}", plain.money(c['expected_cost'])] for c in choices]
    return (f'<div class="panel"><h2>Your choice: standard or fast delivery</h2>{_rows(["Delivery", "Units", "You pay", "Arrives in about", "Chance of running out", plain.MONEY_LOST], rows)}'
            '<div class="sub">Fast delivery halves the waiting time and costs 15% extra on the units. With the recommended one you may lose the least money while meeting your settings; '
            'a manager chooses when the order is approved.</div></div>')


def _money_lost_panel(data):
    header, rows, note = plain.money_lost_table(data['decision'])
    note = f'<div class="sub"><b>{html.escape(note)}</b></div>' if note else ''
    return f'<div class="panel"><h2>What does "money you may lose" mean?</h2><div class="sub">{html.escape(plain.MONEY_LOST_EXPLAINED)}</div>{_rows(header, rows)}{note}</div>'


def _cost_panel(data):
    if not data['curve']:
        return ''
    ch = data['chosen']
    return (f'<div class="panel"><h2>Why this quantity: money you may lose by order size</h2>{cost_chart(data["curve"], ch)}<div class="sub">Blue: standard delivery. Orange: fast delivery. '
            'Green dot: recommended. A lower point can be ruled out by the risk limit or the spending limit.</div></div>')


def _explanation_panel(data):
    record = data['explanation']
    if not record:
        text = '<p class="sub">No AI explanation yet for this item. Ask a question about it (main.py ask, or /ask) and it appears here.</p>'
    else:
        answer = html.escape(plain.strip_decision_line(record['stages']['decision']['answer']).replace('**', '')).replace('\n', '<br>')
        text = f'<p>{answer}</p>'
        extra = record.get('stages', {}).get('structured')
        if extra:
            points = ''.join(f"<li>{html.escape(p['text'])}</li>" for p in extra['risk']['risks'])
            text += f"<b>Risks</b><ul>{points}</ul><div class=\"sub\">Confidence: {html.escape(extra['facts']['confidence'])}</div>"
        text += f"<div class=\"sub\">Written on {html.escape(record['time_utc'][:10])} with the settings of that run; it may not match the numbers above.</div>"
    return f'<div class="panel"><h2>AI explanation</h2>{text}</div>'


def _history_panel(data):
    if data['history_note']:
        body = f'<p class="sub">{data["history_note"]}</p>'
    elif not data['history']:
        body = '<p class="sub">Nothing has been sent to a reviewer for this item and store yet.</p>'
    else:
        body = _rows(['When', 'Recommended', 'State', 'Reviewer', 'Final', 'Delivery', 'Note'],
                     [[str(h['created_utc'])[:16], h['recommended_qty'], h['state'], html.escape(str(h['reviewer'] or '-')), '-' if h['final_qty'] is None else h['final_qty'], h.get('delivery') or '-',
                       html.escape(str(h['note'] or ''))] for h in data['history']])
    return f'<div class="panel"><h2>Approval history</h2>{body}</div>'


def history_page(rows, action='', item=''):
    """The tracker as a page: one table, newest first, with two filters and a download link."""
    names = ['When (India time)', 'Round', 'Who', 'What', 'Product', 'Store', 'Units', 'Delivery', 'Note or question']
    keys = ['time', 'round', 'who', 'action', 'item_id', 'store_id', 'qty', 'delivery', 'note']
    def cell(row, key):
        value = row.get(key)
        if value is None or value == '':
            return '-'
        return f'{value:%Y-%m-%d %H:%M}' if key == 'time' else str(int(value)) if key in ('qty', 'round') else str(value)
    lines = ''.join('<tr>' + ''.join(f'<td>{html.escape(cell(row, k))}</td>' for k in keys) + '</tr>' for row in rows)
    options = ''.join(f'<option value="{html.escape(a)}"{" selected" if a == action else ""}>{html.escape({"": "everything except auto orders", ALL: "everything, with auto orders"}.get(a, a))}</option>' for a in ('', ALL) + ACTIONS)
    download = 'history?' + urlencode({'action': action, 'item': item, 'format': 'csv', 'limit': 5000})
    table = (f'<table><tr>{"".join(f"<th>{n}</th>" for n in names)}</tr>{lines}</table>') if rows else '<p>Nothing here yet.</p>'
    return ('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>History</title>'
            f'<style>{CSS}table{{border-collapse:collapse;width:100%;background:var(--panel)}}td,th{{border:1px solid var(--line);padding:6px 8px;text-align:left}}</style></head>'
            f'<body><div class="shell"><aside id="side">{menu("history")}</aside><main>'
            '<h1>History</h1><p class="sub">Look-ups, AI questions and decisions, newest first.</p>'
            f'<form method="get" action="history"><select name="action">{options}</select> <input name="item" value="{html.escape(item)}" placeholder="product, e.g. FOODS_3_812"> '
            f'<button>Show</button> <a href="{html.escape(download)}">Download CSV</a></form><div style="overflow-x:auto">{table}</div></main></div></body></html>')


_FLASH = '<div class="panel" id="flash" role="status" hidden></div>'          # "Saved: ..." after a decision


def build_dashboard(item_id, store_id, settings=None):
    """(HTML page, None) or (HTML page with the message, error message)."""
    try:
        data = collect(item_id, store_id, settings)
    except FileNotFoundError:                       # no data files yet: say so on the page instead of crashing
        data = {'ok': False, 'error': 'The data files are missing: see the README (data/raw needs the two M5 files).'}
    if not data['ok']:
        return _page(f'<div class="panel">{html.escape(data["error"])}</div>', item_id, store_id), data['error']
    return render(data), None
