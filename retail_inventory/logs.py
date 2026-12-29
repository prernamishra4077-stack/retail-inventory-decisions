"""Application logging: one place to set it up.

Every part logs to a logger under 'retail_inventory'. Lines go to the screen (what `docker compose logs` shows) and to
data/processed/logs/app.log (5 files of 1 MB at most). Set LOG_DIR to another folder, or to empty to write no file.
Passwords, keys and the text of questions are never logged."""
import logging
import os
from logging.handlers import RotatingFileHandler

from retail_inventory import config

FORMAT = '%(asctime)s %(levelname)s %(name)s: %(message)s'


def setup():
    """Safe to call more than once."""
    log = logging.getLogger('retail_inventory')
    if log.handlers:
        return log
    log.setLevel(os.getenv('LOG_LEVEL', 'INFO').upper())
    handlers = [logging.StreamHandler()]
    folder = os.getenv('LOG_DIR', str(config.PROCESSED_DIR / 'logs'))
    problem = None
    if folder:
        try:
            os.makedirs(folder, exist_ok=True)
            handlers.append(RotatingFileHandler(os.path.join(folder, 'app.log'), maxBytes=1_000_000, backupCount=4, encoding='utf-8'))
        except OSError as exc:
            problem = exc
    for handler in handlers:
        handler.setFormatter(logging.Formatter(FORMAT))
        log.addHandler(handler)
    if problem:
        log.warning('no log file (%s): logging to the screen only', type(problem).__name__)
    return log
