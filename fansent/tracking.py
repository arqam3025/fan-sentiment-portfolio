"""Experiment tracking with MLflow.

Every forecasting run in scripts/06_timeseries.py is logged as one MLflow run:
which world and feature set it used, how the model was fitted, the test metrics,
and the fitted model itself. Browse them with

    .venv\\Scripts\\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db

Tracking is optional. If MLflow is not installed, or FANSENT_MLFLOW=0 is set,
the analysis runs exactly the same and nothing is logged.
"""
import os
import subprocess
import warnings

from .config import ROOT

try:
    import mlflow
    import mlflow.sklearn
except ImportError:          # tracking is an add-on, never a requirement for the results
    mlflow = None

EXPERIMENT = "next-day-shop-sales"
DEFAULT_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
ARTIFACTS = (ROOT / "mlartifacts").as_uri()


def enabled():
    return mlflow is not None and os.environ.get("FANSENT_MLFLOW", "1") != "0"


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _setup():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACTS)
    mlflow.set_experiment(EXPERIMENT)


def log_forecast_run(world, feature_set, params, metrics, model=None, X_example=None):
    """Log one rolling-origin forecast as an MLflow run. Returns the run id, or None if off."""
    if not enabled():
        return None
    _setup()
    with mlflow.start_run(run_name=f"{world} | {feature_set}") as run:
        mlflow.set_tags({"world": world, "feature_set": feature_set, "git_commit": _git_commit()})
        mlflow.log_params({"world": world, "feature_set": feature_set, **params})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        if model is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mlflow.sklearn.log_model(model, name="model", input_example=X_example)
        return run.info.run_id
