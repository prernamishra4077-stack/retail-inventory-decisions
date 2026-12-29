"""Central configuration: reads .env once, so every module uses the same settings.
Nothing here prints or logs secrets."""
import os
from datetime import timedelta, timezone
from urllib.parse import quote
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')

# data folders (override the base folder with DATA_DIR in .env)
DATA_DIR = Path(os.getenv('DATA_DIR', ROOT / 'data'))
RAW_DIR = DATA_DIR / 'raw'                  # M5 files: calendar.csv, sales_train_evaluation.csv
PROCESSED_DIR = DATA_DIR / 'processed'      # saved forecasts and calibration tables
SYNTHETIC_DIR = DATA_DIR / 'synthetic'      # made-up suppliers and inventory
AUDIT_FILE = PROCESSED_DIR / 'audit' / 'audit_log.jsonl'
TZ = timezone(timedelta(minutes=int(os.getenv('DAY_UTC_OFFSET_MINUTES', '330'))))     # India; Docker itself runs on UTC
STOCK_FILE = Path(os.getenv('STOCK_FILE') or SYNTHETIC_DIR / 'inventory_current.csv')     # copy of the stock file that follows approvals
USERS_FILE = Path(os.getenv('USERS_FILE') or DATA_DIR / 'users.json')     # web logins (hashed passwords)

# Postgres
PG_DSN = (
    f"postgresql://{quote(os.getenv('PG_USER', 'retail'), safe='')}:{quote(os.getenv('PG_PASSWORD', 'retail_dev_pw'), safe='')}"
    f"@{os.getenv('PG_HOST', 'localhost')}:{os.getenv('PG_PORT', '5438')}/{os.getenv('PG_DB', 'retail')}"
)
DB_SCHEMA = 'inventory'

# Azure OpenAI (only the agents need it; the tools and the batch do not)
AZURE_OPENAI_API_KEY = os.getenv('AZURE_OPENAI_API_KEY', '')
AZURE_OPENAI_ENDPOINT = os.getenv('AZURE_OPENAI_ENDPOINT', '')
AZURE_OPENAI_API_VERSION = os.getenv('AZURE_OPENAI_API_VERSION', '')
AZURE_OPENAI_MODEL = os.getenv('AZURE_OPENAI_MODEL', '')      # the Azure *deployment* name
