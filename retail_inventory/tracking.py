"""Experiment tracking with MLflow, when it is installed (pip install -r requirements-mlops.txt). Without it nothing happens."""
from . import config
from .versions import model_versions


def log_run(name, metrics, params=None):
    """Record one evaluation run. Returns the MLflow run id, or None when MLflow is not installed or fails."""
    try:
        import mlflow
    except ImportError:
        return None
    try:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{config.PROCESSED_DIR / 'mlflow.db'}")
        if mlflow.get_experiment_by_name('retail-inventory') is None:
            mlflow.create_experiment('retail-inventory', artifact_location=(config.PROCESSED_DIR / 'mlartifacts').as_uri())
        mlflow.set_experiment('retail-inventory')
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({**(params or {}), **{f'version_{k}': v for k, v in model_versions().items()}})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and v == v})
            return run.info.run_id
    except Exception:
        return None
