.PHONY: install check db-up init-db serve test lint batch docker-up docker-down
install:
	python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt -c constraints.txt
check:
	.venv/bin/python main.py check
db-up:
	docker compose up -d postgres
docker-up:
	docker compose up -d --build
docker-down:
	docker compose down
init-db:
	.venv/bin/python main.py init-db
serve:
	.venv/bin/python main.py serve
batch:
	.venv/bin/python main.py batch --n 500 --stores CA
test:
	.venv/bin/python -m pytest -q
lint:
	.venv/bin/ruff check .
