"""The Overview page: the shop at a glance. Every number comes from the stock copy, the real M5 sales or the database."""
import html
import logging

import numpy as np

from . import batch, daily, db, history
from .dashboard import CSS, menu
from .tools import forecast as demand
from .tools.inventory import _tables

log = logging.getLogger(__name__)
SALES_DAYS = 28
CATEGORIES = ('FOODS', 'HOUSEHOLD', 'HOBBIES')
OUTCOMES = (('Ordered automatically', '#22c55e'), ('Ordered by a person', '#60a5fa'), ('Approved', '#818cf8'), ('Rejected', '#ef4444'), ('Waiting', '#f59e0b'))

_AUTO_AND_BY_HAND = """SELECT item_id, store_id, qty, cost, who FROM inventory.orders
    WHERE coalesce(round_no, 0) = coalesce((SELECT round_no FROM inventory.clock), 0) AND placed_day = %s"""
_DECIDED = """SELECT item_id, store_id, state, delivery, final_qty, order_qty, order_cost, delivery_choices FROM inventory.review_queue
    WHERE state IN ('approved', 'changed', 'rejected') AND coalesce(round_no, 0) = coalesce((SELECT round_no FROM inventory.clock), 0) AND placed_day = %s"""

STYLE = """main{max-width:1200px}.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.kpis .card b{font-size:1.8rem}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.grid .panel{min-width:0}
.ring{display:flex;gap:18px;align-items:center;flex-wrap:wrap}.ring svg{width:170px;flex:none}.ring ul{list-style:none;padding:0;margin:0;flex:1}.ring li{display:flex;gap:8px;align-items:center}
.ring li i{width:10px;height:10px;border-radius:3px}.ring li b{margin-left:auto}.bar{display:grid;grid-template-columns:100px 1fr 90px;gap:8px;align-items:center;margin:10px 0;font-size:.9rem}
.bar span{background:#1a263d;border-radius:6px;height:10px;overflow:hidden}.bar span i{display:block;height:10px;background:#818cf8}.bar b{text-align:right}
.log th,.log td{text-align:left}
.badge{white-space:nowrap;display:inline-block;padding:2px 8px;border-radius:6px;font-size:.76rem;background:#1a263d}.badge.good{background:#0f3321;color:#4ade80}.badge.bad{background:#3b1418;color:#f87171}.badge.warn{background:#3a2c0b;color:#fbbf24}
@media(max-width:1000px){.kpis{grid-template-columns:1fr 1fr}.grid{grid-template-columns:1fr}}"""
BADGES = {'auto ordered': 'good', 'ordered': 'good', 'approved': 'good', 'changed': 'warn', 'rejected': 'bad'}


def _cost(row):
    """What a decided order costs: the chosen delivery plan's price, scaled when the manager changed the quantity."""
    plan = next((p for p in row['delivery_choices'] or [] if p['delivery'] == row['delivery']), None) or row
    return float(plan['order_cost'] or 0) * row['final_qty'] / plan['order_qty'] if plan['order_qty'] else 0.0


def todays_orders(day):
    """One line for every order decided or waiting today: (outcome, item, store, cost)."""
    lines = [('Ordered automatically' if r['who'] == 'auto' else 'Ordered by a person', r['item_id'], r['store_id'], float(r['cost'] or 0))
             for r in db.query(_AUTO_AND_BY_HAND, (day,)).to_dict('records')]
    for r in db.query(_DECIDED, (day,)).to_dict('records'):
        rejected = r['state'] == 'rejected'
        lines.append(('Rejected' if rejected else 'Approved', r['item_id'], r['store_id'], 0.0 if rejected else _cost(r)))
    waiting = batch.list_queue('open', 10_000)
    lines += [('Waiting', r['item_id'], r['store_id'], float(r['order_cost'] or 0)) for r in waiting.to_dict('records')]
    return lines, waiting


def shop():
    """Stock and real sales of the products the daily run looks after."""
    pairs = daily.products()
    stock = _tables()['inventory'].loc[[f'{i}_{s}' for i, s in pairs]]
    data, day = demand._load(), demand.today()
    rows = [data['row_of_key'][f'{i}_{s}'] for i, s in pairs]
    sales = data['values'][rows, day - SALES_DAYS:day].sum(axis=0)
    return pairs, stock, np.asarray(sales, dtype=int), day


def ring(counts):
    total, start, arcs = sum(counts.values()), 25.0, []
    for name, color in OUTCOMES:
        share = 100 * counts.get(name, 0) / total if total else 0
        if share:
            arcs.append(f'<circle cx="21" cy="21" r="15.915" fill="none" stroke="{color}" stroke-width="6" stroke-dasharray="{share:.2f} {100 - share:.2f}" stroke-dashoffset="{start:.2f}"/>')
            start -= share
    legend = ''.join(f'<li><i style="background:{color}"></i>{name}<b>{counts.get(name, 0):,}</b></li>' for name, color in OUTCOMES)
    return (f'<div class="ring"><svg viewBox="0 0 42 42" role="img" aria-label="{total} orders today"><circle cx="21" cy="21" r="15.915" fill="none" stroke="#1a263d" stroke-width="6"/>{"".join(arcs)}'
            f'<text x="21" y="22" text-anchor="middle" font-size="7" fill="#e6edf7">{total:,}</text><text x="21" y="27" text-anchor="middle" font-size="3" fill="#8fa0bb">orders</text></svg><ul>{legend}</ul></div>')


def sales_chart(sales):
    width, height, left, bottom = 600, 210, 46, 24
    top = max(1, int(sales.max() * 1.1))
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="units sold each day">']
    for k in range(4):
        y = 8 + (height - 8 - bottom) * k / 3
        out.append(f'<line x1="{left}" x2="{width}" y1="{y:.1f}" y2="{y:.1f}" stroke="#23314b"/><text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#8fa0bb">{top * (3 - k) / 3:,.0f}</text>')
    step = (width - left - 4) / max(1, len(sales) - 1)
    points = ' '.join(f'{left + i * step:.1f},{8 + (height - 8 - bottom) * (1 - v / top):.1f}' for i, v in enumerate(sales))
    out.append(f'<polyline points="{points}" fill="none" stroke="#60a5fa" stroke-width="2"/>')
    out.append(f'<text x="{left}" y="{height - 6}" font-size="11" fill="#8fa0bb">{len(sales) - 1} days ago</text><text x="{width}" y="{height - 6}" text-anchor="end" font-size="11" fill="#8fa0bb">today</text></svg>')
    return ''.join(out)


def _card(tone, title, value, sub):
    return f'<div class="card {tone}">{title}<b>{value}</b><span class="sub">{sub}</span></div>'


def _stores(pairs, stock, lines):
    body = []
    for store in sorted({s for _, s in pairs}):
        here = stock[stock['store_id'] == store]
        mine = [line for line in lines if line[2] == store]
        empty = int((here['on_hand'] == 0).sum())
        waiting = sum(line[0] == 'Waiting' for line in mine)
        spend = sum(line[3] for line in mine if line[0] not in ('Waiting', 'Rejected'))
        body.append(f'<tr><td>{html.escape(store)}</td><td>{len(here):,}</td><td>{empty:,}</td><td>{waiting:,}</td><td>${spend:,.0f}</td></tr>')
    return '<table><tr><th>Store</th><th>Products</th><th>Empty shelves</th><th>Waiting</th><th>Ordered today</th></tr>' + ''.join(body) + '</table>'


def _categories(lines):
    spend = {c: sum(line[3] for line in lines if line[1].startswith(c) and line[0] not in ('Waiting', 'Rejected')) for c in CATEGORIES}
    top = max(spend.values()) or 1
    return ''.join(f'<div class="bar">{c.title()}<span><i style="width:{100 * v / top:.1f}%"></i></span><b>${v:,.0f}</b></div>' for c, v in spend.items())


def _waiting(waiting):
    if not len(waiting):
        return '<p class="sub">Nothing is waiting for approval.</p>'
    body = ''.join(f'<tr><td><a href="./?item={html.escape(r["item_id"])}&amp;store={html.escape(r["store_id"])}&amp;review={r["id"]}">{html.escape(r["item_id"])} / {html.escape(r["store_id"])}</a></td>'
                   f'<td>{int(r["order_qty"]):,}</td><td>${float(r["order_cost"] or 0):,.2f}</td></tr>' for r in waiting.head(5).to_dict('records'))
    return '<table><tr><th>Biggest waiting orders</th><th>Units</th><th>Cost</th></tr>' + body + '</table>'


def _subject(row):
    """The product and store of a line in the tracker, or its note when it is about no single product."""
    return f"{row['item_id']} / {row['store_id']}" if row['item_id'] else row['note'] or ''


def _activity(rows):
    if not rows:
        return '<p class="sub">Nothing yet.</p>'
    body = ''.join(f'<tr><td>{r["time"]:%H:%M}</td><td><span class="badge {BADGES.get(r["action"], "")}">{html.escape(r["action"])}</span></td>'
                   f'<td>{html.escape(_subject(r))}</td><td>{html.escape(r["who"] or "-")}</td></tr>' for r in rows)
    return '<table class="log"><tr><th>Time</th><th>What</th><th>Product</th><th>Who</th></tr>' + body + '</table>'


def _body():
    pairs, stock, sales, day = shop()
    empty = int((stock['on_hand'] == 0).sum())
    stock_card = _card('bad' if empty else 'good', 'Empty shelves now', f'{empty:,}', f'of {len(pairs):,} products looked after')
    sales_panel = f'<div class="panel"><h2>Units sold each day, last {SALES_DAYS} days</h2>{sales_chart(sales)}<p class="sub">Real M5 sales of these products. The stock they are sold from is made up.</p></div>'
    try:
        lines, waiting = todays_orders(day)
        activity = history.entries('', limit=8)
    except Exception:
        log.exception('the overview could not read the database')
        return f'<div class="panel">The database is not reachable, so orders and approvals cannot be shown.</div><div class="kpis" style="margin-top:12px">{stock_card}</div>{sales_panel}'
    counts = {name: sum(line[0] == name for line in lines) for name, _ in OUTCOMES}
    money = {name: sum(line[3] for line in lines if line[0] == name) for name, _ in OUTCOMES}
    cards = [_card('warn' if counts['Waiting'] else 'good', 'Waiting for approval', f"{counts['Waiting']:,}", f"${money['Waiting']:,.0f} to decide"),
             _card('good', 'Ordered automatically today', f"{counts['Ordered automatically']:,}", f"${money['Ordered automatically']:,.0f}"),
             _card('', 'Approved or ordered by people', f"{counts['Approved'] + counts['Ordered by a person']:,}", f"${money['Approved'] + money['Ordered by a person']:,.0f}"),
             stock_card]
    return (f'<div class="kpis">{"".join(cards)}</div>'
            f'<div class="grid"><div class="panel"><h2>Today\'s orders</h2>{ring(counts)}</div><div class="panel"><h2>Ordered today, by category</h2>{_categories(lines)}</div>'
            f'<div class="panel"><h2>Stores</h2>{_stores(pairs, stock, lines)}</div><div class="panel"><h2>Waiting now</h2>{_waiting(waiting)}</div>'
            f'{sales_panel}<div class="panel"><h2>Latest activity</h2>{_activity(activity)}<p class="sub"><a href="history">Full history</a></p></div></div>')


def page():
    status = daily.status()
    when = f"Day {status['day']}, round {status['round']}" if status else f'Day {demand.today()}'
    try:
        body = _body()
    except Exception:
        log.exception('the overview could not be built')
        body = '<div class="panel">The data files could not be read: see the application log.</div>'
    return ('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Overview</title>'
            f'<style>{CSS}{STYLE}</style></head><body><div class="shell"><aside id="side">{menu("overview")}</aside><main><h1>Overview</h1><p class="sub">{when}</p>{body}</main></div></body></html>')
