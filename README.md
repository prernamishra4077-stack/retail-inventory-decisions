# Retail inventory decision service

Forecast tools, a cost-based reorder decision, language-model agents that **explain** (never decide), a verifier, an audit trail in Postgres, a nightly batch and a human review queue. Built on the M5 Walmart data plus synthetic suppliers and inventory (sales and selling prices are real M5 data; stock, suppliers and costs are made up, so no real savings are shown).

## Layout
```
main.py                 command line: check, init-db, serve, ask, batch, queue, resolve
app.py                  the FastAPI web app (endpoints)
retail_inventory/       the package
  config.py             settings from .env and data folders
  llm.py                the only place that builds Azure OpenAI clients
  auth.py, logs.py      web logins with manager/viewer roles; application logging
  db.py                 Postgres schema `inventory`, saving runs, loading inventory
  pipeline.py           question -> analyst -> verifier -> decision agent -> audit record
  batch.py              nightly code-only batch + review queue (list, resolve, tiers)
  dashboard.py          the Decisions page; overview.py: the Overview page
  daily.py, stock.py    the calendar, the automatic daily orders and the working stock copy
  tools/                forecast.py, inventory.py, decision.py  (plain Python, return dicts, never raise)
  agents/               base.py (analyst), verifier.py, decision_agent.py
tests/                  pytest (tools, pipeline rules, API validation; no model or database needed)
scripts/make_data.py    makes the stock, supplier, range and forecast files from the M5 data
data/                   raw/ (M5 csv), processed/ (saved forecast, calibration), synthetic/ (suppliers, inventory); not in git
```

## Setup
```bash
make install                 # virtualenv + the exact package versions in constraints.txt
cp .env.example .env         # then fill in the passwords and Azure settings
make db-up                   # Postgres in Docker (or point PG_* at an existing one)
make init-db                 # create tables, load inventory
make check                   # data files, database and settings are in place?
```
### Or run everything in Docker
```bash
docker compose up -d --build   # starts Postgres and the service; the tables and inventory load on the first start
```
Then open http://127.0.0.1:8010/ (the one screen) or `/docs` (API). Needs `.env` (Azure settings only for `/ask`) and `data/raw/` in place; `./data` is mounted into the container, which runs as uid 1000 (a normal first Linux user). Ports: `API_PORT` (8010) and `PG_PORT` (5438); change them if something else uses them. `docker compose down` stops it and keeps the data (add `-v` to delete the database too).

## Data
No data files are in this repository: you make them on your computer. Do this once, after `make install` and before `make init-db` or `docker compose up`.

1. Download `calendar.csv`, `sales_train_evaluation.csv` and `sell_prices.csv` from the [M5 Forecasting - Accuracy competition on Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) (a free account and accepting the competition rules are needed) and put them in `data/raw/`.
2. Make the other files:
```bash
.venv/bin/python scripts/make_data.py              # stock, suppliers, demand ranges, LightGBM forecasts (a few minutes, about 5 GB of memory)
.venv/bin/python main.py make-costs                # cost of unsold stock
.venv/bin/python main.py make-supplier-terms       # supplier fill rate, order limits, order days
.venv/bin/python main.py stockout-backtest         # trains the model for the chance of running out
.venv/bin/python main.py evaluate                  # optional: measures accuracy and learns the forecast weights (more than 10 minutes, needs Postgres)
```

## Use
```bash
python main.py serve                       # then open http://127.0.0.1:8010/docs
python main.py ask "Should we reorder FOODS_3_090 in CA_3?"
python main.py batch --n 500 --stores CA   # fills the review queue
python main.py queue
python main.py resolve 12 approve --reviewer prerna
```

| Endpoint | Purpose |
|---|---|
| `POST /ask` | run the whole pipeline (about 20 s), store the audit record |
| `GET /runs/{run_id}` | the full audit record |
| `GET /review-queue` | open entries, biggest money first |
| `POST /review-queue/{id}/resolve` | approve / reject / change (name required, note for reject/change) |
| `GET /health` | database reachable |

## Tests
```bash
make test        # about a minute; database tests are skipped when Postgres is not reachable
make lint
```
`.github/workflows/ci.yml` runs lint, the tests (with a throwaway Postgres) and a Docker build on every push to GitHub. Data files are not in git, so tests that need them are skipped there: run `make test` on your own computer before pushing.

## Login
```bash
python main.py add-user prerna --role manager   # asks for the password twice
python main.py add-user guest                   # a viewer: can look, cannot decide
python main.py remove-user guest
```
The browser then asks for a name and password. A **manager** can approve, change, reject and ask the AI; a **viewer** can only look. The approval history saves the logged-in name, not a typed one. Users are stored in `data/users.json` (salted hashes, not in git). **While there is no user, login is off** and the app says so when it starts. `/health` never needs a login. From a script: `curl -u NAME http://127.0.0.1:8010/review-queue`.

The password travels unprotected over plain HTTP: put HTTPS in front before opening the app to other computers. There is no limit on wrong password attempts.

## Stock, orders and the calendar
`data/synthetic/inventory_snapshot.csv` is the starting stock (end of day 1913) and is never changed. The engine reads `inventory_current.csv`, a copy rebuilt from the start with every approved or placed order.

- **Place order** appears for a product that needs no approval and was not ordered yet. The server works the quantity out again with the usual settings, so it cannot be used to skip approval. Looking at a product orders nothing.
- **The calendar follows the computer's date** (India time; `DAY_UTC_OFFSET_MINUTES` changes it). The first day it runs is day 1913, each real day adds one, and after day 1941 a new round starts from the original stock. History keeps every round.
- **Each new day** due deliveries go on the shelf, the day's real M5 sales leave it, waiting approvals expire, products that need no approval are **ordered automatically** and the rest wait for a manager. Days missed while the computer was off are worked through one by one.
- **A manager is asked** when the chance of running out is above 60% *and* the order costs more than $50, or when the order does not fit the spending limit. Smaller risky orders are placed automatically. `python main.py redo-today` works out today's orders again after a rule change. The recorded backtests used the earlier 50% limit without the $50 rule.
- It looks after `AUTO_PRODUCTS` products (default 500, 0 = all 30,490, which takes about an hour a day) of the stores starting with `AUTO_STORES` (default `CA`).
- For a demonstration: `python main.py skip-days 12` (in Docker: `docker compose exec api python main.py skip-days 12`).
- Simplifications: deliveries are on time and in full, stock does not expire, and one arrival day is shown per product (the latest). After day 1913 the saved LightGBM forecasts no longer apply, so forecasts use Holt-Winters and TSB.

## History
The **History** link (`/history`) lists who looked up or asked about which product and who approved, changed or rejected which order, with filters and a CSV download.

## Logs
Every request, failed login, approval, batch and error is written to the screen (`docker compose logs api`) and to `data/processed/logs/app.log` (5 files of 1 MB). Passwords and question texts are not logged. `LOG_LEVEL` and `LOG_DIR` change the level and folder.

## Design rules
1. Code decides, the model explains. Business settings come from the caller, never from the model.
2. Tools return `{"ok": false, "error": ...}` instead of raising.
3. Every run leaves an audit record; every check is tested by injecting faults.

The chance of running out of stock comes from a trained model (LightGBM, scored against real later sales and better than the simulation on held-out items); the money figures still come from the simulation. What one missed sale costs is a setting (`missed_sale_multiplier`, a multiple of the item's margin; default 1), and each report says how high it would have to be to justify more stock. `python main.py tune` (or the `/tuning` page) compares several values side by side: spend, manager queue, real stockouts and real total cost. Rebuild the model with `python main.py stockout-backtest` (about 3 minutes, writes `data/processed/stockout_model.json`; without that file the decision falls back to the simulation and says so).

Status: a learning/portfolio project. Login is simple (see above), there is no HTTPS, one synchronous worker and a development database password. The Docker image and `docker compose up` were built and run once (service healthy, tables loaded, report and queue pages answer, a real `/ask` worked); they are not hardened for production.


## Plain wording
Everything a store manager reads goes through `retail_inventory/plain.py` (option names, statuses, reasons, flags and warnings become sentences). The report's main part is the verdict, a one-line "Based on" summary, the story, and one comparison of "do not order" against the recommendation; all settings, how the chance of selling out was checked, and the comparison with a basic safety-stock rule are under "Technical details". `python main.py ask` prints a 3-line summary and the plain explanation (the machine line `DECISION: ...` stays in the audit record only); add `--full` for the whole report or `--json` for scripts. `python main.py queue` shows the order in words and why it needs a manager; `/ui` keeps item, store and days on top and folds the other settings under "More settings".

## The screen
**Overview** (`/overview`) shows today at a glance: orders waiting and placed, empty shelves, each store, spend by category, 28 days of sales and the latest activity.

**Decisions** is `http://127.0.0.1:8010/` (`/dashboard`, `/queue` and `/ui` lead to it). On the left are the orders waiting for approval; tick several to approve them together. For the chosen item and store it shows: stock, expected sales, chance of running out and the recommended order; standard or fast delivery; Approve / Change / Reject; how "money you may lose" adds up; weekly sales with the forecast (the shaded range held 80% of real weeks on 500 products); and stock over the coming days. "More detail" holds the reasons for the risk, "what if" rows, the same item in every store, the AI explanation and the approval history. Business settings are under "Settings". The full report opens from a link. Only the waiting list and the approval need the database.

Known limit of the decision engine that the dashboard shows openly: when every real order costs more than the spending limit, the engine's pick is "order nothing" with `needs_approval`. The dashboard then says that nothing fits the limit and shows the best option above it.

## Evaluation, monitoring and production features
| Command or feature | What it does |
|---|---|
| `python main.py evaluate [--full]` | Forecasts (rolling origin), stockout model, ordering-policy backtest, agent and speed figures; writes a report to `docs/EVALUATION.md` and an MLflow run |
| `python main.py monitor [--retrain]` | Forecast error, bias, calibration and input drift; exit code 2 when retraining is due. For cron: `0 6 * * 1 cd <project> && .venv/bin/python main.py monitor --retrain` |
| `python main.py validate` | Pandera checks of the input files (`init-db` refuses bad data) |
| `python main.py reproduce <run id or queue number>` | Makes a past recommendation again from its saved inputs, settings and versions |
| `python main.py make-supplier-terms` | Synthetic fill rate, minimum and maximum order, and order days per supplier |
| `Idempotency-Key` header on `/ask` and resolve | A retried request returns the first answer and does not act twice |
| `target_service_level` | Cheapest order size that reaches a wanted chance of not running out |

Experiment tracking needs `pip install -r requirements-mlops.txt`; view it with `.venv/bin/mlflow ui --backend-store-uri sqlite:///data/processed/mlflow.db`.

**How the order is chosen** (`retail_inventory/ordering.py`): a unit is ordered when the margin it can earn (times the chance it is needed after the delivery lands) is at least its storage cost plus its cost times the chance it expires unsold. The shelf life of new units starts at delivery. Above the risk limit a manager must approve and is shown a safer order when one fits the budget; the quantity changes only when the money rule says "order nothing", in which case the cheapest order within the limit is recommended (the backtest does not include this step). In the first day-by-day backtest this was 4% to 11% cheaper than the best simple rule at the same share of demand sold, but that period was looked at three times, so it is **exploratory**. On a holdout run once on two periods and 600 products never used before (`python main.py holdout`) it was 12% to 22% cheaper wherever the two can be compared at the same share (3 of the 6 shares compared; the 95% intervals sometimes reach slightly below zero), with about the same number of stockout days. At the normal setting (missed sale = its margin) it sells about 83% of demand; raise "cost of a missed sale" to sell more.

## Standard or fast delivery
Every recommendation shows both plans side by side (report, dashboard, `/ask` under `delivery_choices`, and the review queue). With the recommended one you may lose the least money while meeting your settings. "Money you may lose" is profit missed on empty shelves + expired stock + storage + the fast-delivery fee; it is not what you pay the supplier. A manager picks in the queue, with `delivery` in `POST /review-queue/{id}/resolve`, or with `python main.py resolve <id> approve --delivery fast --reviewer NAME`. The original recommendation is kept next to the choice. Queue entries created before this need a new batch to offer the choice.

## License
The code is released under the [MIT License](LICENSE). The M5 data has its own rules on Kaggle.
