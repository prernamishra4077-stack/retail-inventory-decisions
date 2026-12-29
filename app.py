"""The web API. Start it with:  python main.py serve      (then open http://127.0.0.1:8010/docs)"""
import logging
import time
from typing import Optional
from urllib.parse import urlencode
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
import psycopg
from pydantic import BaseModel, Field

from retail_inventory import db, pipeline, batch, plain, report, tuning, dashboard, idempotency, auth, logs, history, orders, overview
from retail_inventory.tools import inventory as inventory_tools

app = FastAPI(title='Retail inventory decision service', version='0.1.0',
              description='Ask about one item in one store, read audit records, work the review queue.')

logs.setup()
log = logging.getLogger('retail_inventory.web')


@app.middleware('http')
async def login_and_log(request: Request, call_next):
    """Every request passes here: who is it, may they do this, and one log line about it. /health stays open for Docker."""
    start = time.perf_counter()
    request.state.user = request.state.role = None
    request.state.login = False
    response = _refusal(request) if request.url.path != '/health' else None
    if response is None:
        try:
            response = await call_next(request)
        except Exception:
            log.exception('%s %r failed (user %r)', request.method, request.url.path, request.state.user)
            response = JSONResponse(status_code=500, content={'detail': 'the server hit an error: see the application log'})
    level = logging.DEBUG if request.url.path == '/health' and response.status_code < 400 else logging.INFO
    log.log(level, '%s %r -> %s in %.0f ms (user %r)', request.method, request.url.path, response.status_code, (time.perf_counter() - start) * 1000, request.state.user)
    return response


def _refusal(request):
    """None when the request may go on, otherwise the answer to send back."""
    try:
        users = auth.load_users()
    except Exception:
        log.exception('the users file cannot be read: every request is refused')
        return JSONResponse(status_code=503, content={'detail': 'the users file is damaged: fix or remove it'})
    if not users:
        return None
    request.state.login = True
    given = auth.read_header(request.headers.get('authorization'))
    role = auth.check(users, *given) if given else None
    if role is None:
        if given:
            log.warning('failed login for %r from %s', given[0][:40], request.client.host if request.client else '?')
        return JSONResponse(status_code=401, content={'detail': 'please log in'}, headers={'WWW-Authenticate': 'Basic realm="Reorder decisions", charset="UTF-8"'})
    request.state.user, request.state.role = given[0], role
    if role != 'manager' and request.method not in ('GET', 'HEAD', 'OPTIONS'):
        log.warning('%r (%s) was refused %s %r', given[0], role, request.method, request.url.path)
        return JSONResponse(status_code=403, content={'detail': 'only a manager may do this'})
    return None


if not auth.load_users():
    log.warning('LOGIN IS OFF: anyone who can reach this app can approve orders. Turn it on with: python main.py add-user NAME --role manager')


@app.exception_handler(psycopg.OperationalError)
def database_down(request, exc):
    """Any endpoint that needs the database answers 503 with a plain message when it is not reachable."""
    log.error('database not reachable on %r', request.url.path)
    return JSONResponse(status_code=503, content={'detail': 'the database is not reachable: start it (docker compose up -d postgres, or start your own Postgres container) and try again'})


class Settings(BaseModel):
    """Business settings the caller may set. Anything else is rejected (extra fields are forbidden)."""
    model_config = {'extra': 'forbid'}
    cover_days: Optional[int] = Field(None, ge=1, le=60, description='Days the order should last after it arrives (7 = weekly ordering, 30 = monthly)')
    service_level: Optional[float] = Field(None, ge=0.5, le=0.99)
    waste_multiplier: Optional[float] = Field(None, ge=0.0, le=10.0)
    missed_sale_multiplier: Optional[float] = Field(None, ge=0.0, le=20.0, description='What one missed sale costs, as a multiple of its margin (1 = only the lost margin)')
    max_stockout_prob: Optional[float] = Field(None, ge=0.0, le=1.0)
    order_budget: Optional[float] = Field(None, ge=0.0)


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=300)
    settings: Optional[Settings] = None


class NewOrder(BaseModel):
    model_config = {'extra': 'forbid'}
    item: str = Field(..., max_length=40)
    store: str = Field(..., max_length=10)
    name: str = Field('', max_length=60, description='your name; when login is on, the logged-in name is saved instead')
    delivery: Optional[str] = None


class Resolution(BaseModel):
    model_config = {'extra': 'forbid'}
    decision: str
    reviewer: str = Field('', description='your name; when login is on, the logged-in name is saved instead')
    final_qty: Optional[int] = None
    note: str = ''
    delivery: Optional[str] = Field(None, description="'standard' or 'fast': the plan you pick; left out = as recommended")


@app.get('/whoami')
def whoami(request: Request):
    return {'login': request.state.login, 'user': request.state.user, 'role': request.state.role}


@app.post('/orders')
def place_order(body: NewOrder, request: Request):
    """Order a product that needs no approval. The quantity is worked out on the server with the usual settings."""
    out = orders.place_order(body.item, body.store, request.state.user or body.name, body.delivery)
    if not out['ok']:
        raise HTTPException(status_code=out['status'], detail=out['error'])
    return out


@app.get('/health')
def health():
    try:
        runs = db.query('SELECT count(*) AS n FROM inventory.runs').iloc[0, 0]
        open_items = db.query("SELECT count(*) AS n FROM inventory.review_queue WHERE state = 'open'").iloc[0, 0]
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f'database not available: {type(exc).__name__}')
    return {'ok': True, 'runs_stored': int(runs), 'open_review_items': int(open_items)}


def _once(endpoint, key, body, action):
    """Run `action` once per Idempotency-Key: a retry gets the first answer, the same key with another request is refused."""
    if not isinstance(key, str) or not key:
        return action()
    state, stored = idempotency.claim(endpoint, key, body)
    if state == 'replay':
        return stored
    if state != 'new':
        detail = 'this Idempotency-Key was used for a different request' if state == 'conflict' else 'a request with this Idempotency-Key is still running'
        raise HTTPException(status_code=409, detail=detail)
    try:
        response = action()
    except Exception:
        idempotency.release(endpoint, key)
        raise
    idempotency.finish(endpoint, key, response)
    return response


@app.post('/ask')
def ask(body: Question, request: Request, idempotency_key: Optional[str] = Header(None, max_length=100)):
    """Runs the whole pipeline (about 20 seconds), stores the audit record, returns a short summary."""
    try:
        db.query('SELECT 1')                      # fail fast: do not spend 20 s and tokens when the record cannot be stored
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f'database not available ({type(exc).__name__}): start Postgres first, see README')
    return _once('ask', idempotency_key, body.model_dump(), lambda: _ask(body, request))


def _delivery_choices(record):
    steps = [s for s in record['stages'].get('decision', {}).get('steps', []) if s['tool'] == 'decide_order' and s['ok']]
    return steps[-1]['result'].get('delivery_choices') if steps else None


def _ask(body, request):
    settings = _settings({k: v for k, v in (body.settings.model_dump() if body.settings else {}).items() if v is not None})
    record = pipeline.run_pipeline(body.question, settings=settings)
    saved = True
    try:
        db.save_run(record)
    except Exception:                             # the answer is still returned; the audit file already has the record
        log.exception('run %s could not be saved to the database', record['run_id'])
        saved = False
    log.info('ask run %s: %r in %r -> %s in %ss, %d errors, user %r', record['run_id'], record.get('item'), record.get('store'), record['final_status'], record['seconds'],
             len(record.get('errors') or []), request.state.user)
    decision = record['stages'].get('decision', {})
    analyst = record['stages'].get('analyst', {})
    history.record('asked AI', record.get('item'), record.get('store'), request.state.user, decision.get('order_qty'), body.question)
    base = str(request.base_url).rstrip('/')
    report_url = f"{base}/runs/{record['run_id']}/report" if record.get('item') and saved else None
    return {'report_url': report_url, 'run_id': record['run_id'], 'final_status': record['final_status'], 'reason': record['final_reason'],
            'item': record.get('item'), 'store': record.get('store'),
            'decision_option': decision.get('option'), 'decision_qty': decision.get('order_qty'),
            'analyst_qty': analyst.get('order_qty'), 'explanation': plain.strip_decision_line(decision.get('answer')), 'seconds': record['seconds'],
            'saved_to_database': saved, 'structured': record['stages'].get('structured'),
            'delivery_choices': _delivery_choices(record)}


@app.get('/runs/{run_id}')
def get_run(run_id: str):
    df = db.query('SELECT record FROM inventory.runs WHERE run_id = %s', (run_id,))
    if df.empty:
        raise HTTPException(status_code=404, detail='no such run')
    return df.iloc[0, 0]


_REPORT_PARAMS = ('service_level', 'waste_multiplier', 'missed_sale_multiplier', 'max_stockout_prob', 'order_budget')


def _settings(given):
    """API name -> tool name: cover_days is review_days inside the tools."""
    given = dict(given)
    if 'cover_days' in given:
        given['review_days'] = given.pop('cover_days')
    return given


def _report_response(item, store, settings, format):
    if format not in ('html', 'text', 'markdown', 'json'):
        raise HTTPException(status_code=422, detail='format must be html, text, markdown or json')
    text = report.build_report(item, store, settings, fmt=format)
    if text.startswith('No report'):
        raise HTTPException(status_code=404, detail=text)
    if format == 'html':
        return HTMLResponse(text)
    if format == 'markdown':
        return Response(text, media_type='text/markdown; charset=utf-8')
    if format == 'json':
        return Response(text, media_type='application/json')
    return PlainTextResponse(text)


@app.get('/stores')
def stores():
    try:
        files = inventory_tools._tables()
    except Exception as exc:                      # the inventory files are missing or unreadable
        raise HTTPException(status_code=503, detail=f'inventory data not available: {exc}')
    return sorted(files['inventory']['store_id'].unique().tolist())


@app.get('/items')
def items(q: str = Query(..., min_length=2, max_length=40), limit: int = Query(20, ge=1, le=50)):
    """Item ids containing the text (for the picker)."""
    try:
        files = inventory_tools._tables()
    except Exception as exc:                  # the inventory files are missing or unreadable
        raise HTTPException(status_code=503, detail=f'inventory data not available: {exc}')
    q = q.strip()
    if len(q) < 2:
        raise HTTPException(status_code=422, detail='type at least 2 characters')
    ids = files['inventory']['item_id'].drop_duplicates()
    return ids[ids.str.contains(q, case=False, regex=False)].head(limit).tolist()


@app.get('/', response_class=HTMLResponse)
def dashboard_page(request: Request, item: str = Query('FOODS_3_090', max_length=40), store: str = Query('CA_3', max_length=10), cover_days: Optional[int] = Query(None, ge=1, le=60),
                   waste_multiplier: Optional[float] = Query(None, ge=0, le=10), missed_sale_multiplier: Optional[float] = Query(None, ge=0, le=20),
                   max_stockout_prob: Optional[float] = Query(None, ge=0, le=1), order_budget: Optional[float] = Query(None, ge=0)):
    """The one screen: waiting orders on the left; for one item and store the numbers, charts, delivery choice and Approve / Change / Reject.
    A web page: open it in a browser tab."""
    given = {'review_days': cover_days, 'waste_multiplier': waste_multiplier, 'missed_sale_multiplier': missed_sale_multiplier, 'max_stockout_prob': max_stockout_prob, 'order_budget': order_budget}
    page, error = dashboard.build_dashboard(item.strip(), store.strip(), {k: v for k, v in given.items() if v is not None})
    if not error and 'item' in request.query_params:                   # only a product somebody chose, not the page's default one
        history.record('looked up', item.strip(), store.strip(), request.state.user)
    return HTMLResponse(page, status_code=404 if error else 200)


@app.get('/tuning')
def tuning_page(n: int = Query(150, ge=20, le=500, description='series in the sample'), stores: str = Query('', pattern='^[A-Za-z0-9_]{0,6}$', description='only stores starting with this, e.g. CA'),
                multipliers: str = Query('0,1,2,3,5,10', description='comma-separated values of "cost of a missed sale" to compare (2 to 8 values, each 0 to 20)'),
                cover_days: Optional[int] = Query(None, ge=1, le=14), waste_multiplier: Optional[float] = Query(None, ge=0, le=10),
                max_stockout_prob: Optional[float] = Query(None, ge=0, le=1), order_budget: Optional[float] = Query(None, ge=0),
                seed: int = Query(0, ge=0, le=1000), format: str = 'html'):
    """Compare several values of 'cost of a missed sale' side by side on a sample of series: order spend, how many orders need a manager, how often we run out
    (predicted, and what really happened on this demo data). About 20 seconds the first time for 150 series, instant for the same request afterwards.
    It is a web page: open the Request URL in a browser tab."""
    try:
        values = [float(x) for x in multipliers.split(',') if x.strip()]
        tuning.check_multipliers(values)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if format not in ('html', 'text', 'markdown', 'json'):
        raise HTTPException(status_code=422, detail='format must be html, text, markdown or json')
    given = {'review_days': cover_days, 'waste_multiplier': waste_multiplier, 'max_stockout_prob': max_stockout_prob, 'order_budget': order_budget}
    try:
        text = tuning.build_tuning_report(format, n=n, stores=stores, multipliers=values, settings={k: v for k, v in given.items() if v is not None}, seed=seed)
    except ValueError as exc:                     # no series match, nothing could be decided
        raise HTTPException(status_code=422, detail=str(exc))
    if format == 'html':
        return HTMLResponse(text)
    return Response(text, media_type={'markdown': 'text/markdown; charset=utf-8', 'json': 'application/json'}.get(format, 'text/plain; charset=utf-8'))


@app.get('/runs/{run_id}/report')
def run_report(run_id: str, format: str = 'html'):
    """The readable report of a past run. It is a web page: copy the Request URL into a new browser tab (this Swagger box only shows the page source)."""
    df = db.query('SELECT item_id, store_id, settings FROM inventory.runs WHERE run_id = %s', (run_id,))
    if df.empty or not df.iloc[0, 0]:
        raise HTTPException(status_code=404, detail='no such run, or the run has no item')
    return _report_response(df.iloc[0, 0], df.iloc[0, 1], df.iloc[0, 2], format)


@app.get('/report')
def report_for(item: str, store: str,
               cover_days: Optional[int] = Query(None, ge=1, le=60, description='days the order should last, e.g. 7 or 30'),
               service_level: Optional[float] = Query(None, ge=0.5, le=0.99), waste_multiplier: Optional[float] = Query(None, ge=0, le=10),
               missed_sale_multiplier: Optional[float] = Query(None, ge=0, le=20),
               max_stockout_prob: Optional[float] = Query(None, ge=0, le=1), order_budget: Optional[float] = Query(None, ge=0), format: str = 'html'):
    """Instant report with your settings: no language model, nothing stored. It is a web page: copy the Request URL into a new browser tab (this Swagger box only shows the page source)."""
    given = {k: v for k, v in {'cover_days': cover_days, 'service_level': service_level, 'waste_multiplier': waste_multiplier, 'missed_sale_multiplier': missed_sale_multiplier,
                               'max_stockout_prob': max_stockout_prob, 'order_budget': order_budget}.items() if v is not None}
    return _report_response(item, store, _settings(given), format)


@app.get('/dashboard', include_in_schema=False)
@app.get('/queue', include_in_schema=False)
@app.get('/ui', include_in_schema=False)
def old_pages(request: Request):
    """These used to be separate pages. Old links keep working and keep their settings."""
    query = request.url.query
    return RedirectResponse('/?' + query if query else '/')


@app.get('/overview', response_class=HTMLResponse)
def overview_page():
    """The shop at a glance: today's numbers, each store, what happened to today's orders, sales and the latest activity."""
    return HTMLResponse(overview.page())


@app.get('/history')
def history_page(action: str = Query('', max_length=20), item: str = Query('', max_length=40), format: str = 'html', limit: int = Query(500, ge=1, le=5000)):
    """The tracker: look-ups, AI questions and decisions, newest first. format=csv downloads it for a spreadsheet."""
    if action and action != history.ALL and action not in history.ACTIONS:
        raise HTTPException(status_code=422, detail='action must be one of: all, ' + ', '.join(history.ACTIONS))
    if format not in ('html', 'csv', 'json'):
        raise HTTPException(status_code=422, detail='format must be html, csv or json')
    rows = history.entries(action, item.strip(), limit)
    if format == 'json':
        return rows
    if format == 'csv':
        return Response(history.as_csv(rows), media_type='text/csv; charset=utf-8', headers={'Content-Disposition': 'attachment; filename="history.csv"'})
    return HTMLResponse(dashboard.history_page(rows, action, item.strip()))


@app.get('/review-queue')
def review_queue(state: str = 'open', limit: int = Query(50, ge=1, le=200)):
    if state not in ('open', 'approved', 'rejected', 'changed'):
        raise HTTPException(status_code=422, detail='state must be open, approved, rejected or changed')
    frame = batch.list_queue(state, min(limit, 200))
    rows = frame.astype(object).where(frame.notna(), None).to_dict(orient='records')          # NULL cells arrive as NaN, which is not valid JSON
    for row in rows:
        given = {k: v for k, v in (row.pop('settings', None) or {}).items() if v is not None}
        query = {'item': row['item_id'], 'store': row['store_id'], 'format': 'html'}
        query.update({('cover_days' if k == 'review_days' else k): v for k, v in given.items() if k in _REPORT_PARAMS or k == 'review_days'})
        row['report_url'] = '/report?' + urlencode(query)
        row['page_url'] = './?' + urlencode({**{k: v for k, v in query.items() if k != 'format'}, 'review': row['id']})
        row['order_text'] = plain.units_text(row.get('option'), row.get('order_qty') or 0)
        row['reason_tags'] = plain.reason_tags(row.get('reasons'))
    return rows


class ApproveMany(BaseModel):
    ids: list[int] = Field(..., min_length=1, max_length=200)
    reviewer: str = Field('', description='your name; when login is on, the logged-in name is saved instead')


@app.post('/review-queue/approve')
def approve_many(body: ApproveMany, request: Request):
    """Approve several waiting orders at once, each as recommended. Safe to send twice: a decided entry is not decided again."""
    reviewer = (request.state.user or body.reviewer).strip()
    if not reviewer:
        raise HTTPException(status_code=422, detail='a reviewer name is required')
    return batch.approve_many(body.ids, reviewer)


@app.post('/review-queue/{queue_id}/resolve')
def resolve(queue_id: int, body: Resolution, request: Request, idempotency_key: Optional[str] = Header(None, max_length=100)):
    if request.state.user:                        # the audit trail names who really logged in, not what was typed
        body.reviewer = request.state.user
    return _once(f'resolve/{queue_id}', idempotency_key, body.model_dump(), lambda: _resolve(queue_id, body))


def _resolve(queue_id, body):
    out = batch.resolve(queue_id, body.decision, body.reviewer, body.final_qty, body.note, body.delivery)
    if not out['ok']:
        raise HTTPException(status_code=out.get('status', 422), detail=out['error'])
    return out
