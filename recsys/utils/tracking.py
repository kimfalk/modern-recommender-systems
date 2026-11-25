"""One MLflow store for every chapter.

MLflow's default store is a ``mlflow.db`` in whatever directory the process
starts in, so each notebook folder used to grow its own database and the UI
only ever showed one chapter. ``setup_mlflow`` pins every notebook to the
same store at the repository root:

    tracking:   <repo>/mlflow.db           (runs, params, metrics)
    artifacts:  <repo>/mlartifacts/<name>  (logged files and models)

View everything with, from the repository root:

    mlflow ui --backend-store-uri sqlite:///mlflow.db

Set ``MLFLOW_TRACKING_URI`` to send runs elsewhere instead (a tracking
server, or a Drive folder on Colab); then MLflow's own defaults apply.

Usage
-----
from recsys.utils.tracking import setup_mlflow
mlflow = setup_mlflow("chapter-05-two-tower")
"""

from __future__ import annotations

import os

from .paths import REPO_ROOT, display_path

TRACKING_DB = REPO_ROOT / "mlflow.db"
ARTIFACT_ROOT = REPO_ROOT / "mlartifacts"


def on_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def tracking_uri() -> str:
    """The shared store's URI (or MLFLOW_TRACKING_URI, if set).

    On Databricks the workspace's own tracking server is used instead.
    """
    if os.environ.get("MLFLOW_TRACKING_URI"):
        return os.environ["MLFLOW_TRACKING_URI"]
    return "databricks" if on_databricks() else f"sqlite:///{TRACKING_DB}"


def setup_mlflow(experiment: str, verbose: bool = True):
    """Point MLflow at the shared store, select `experiment`, return `mlflow`.

    New experiments get their artifacts under <repo>/mlartifacts/<experiment>,
    so logged files land in one place no matter where the notebook runs.
    """
    # Recent MLflow versions log a hint with an absolute site-packages path;
    # notebook outputs are committed, so keep it out of them.
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    if uri == "databricks" and not experiment.startswith("/"):
        # Databricks experiment names are workspace paths; a bare name is
        # rejected. Runs go to the notebook's own experiment instead.
        if verbose:
            print(f"MLflow: Databricks notebook experiment (runs for '{experiment}')")
        return mlflow
    if uri.startswith("sqlite:") and mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(
            experiment, artifact_location=(ARTIFACT_ROOT / experiment).as_uri())
    mlflow.set_experiment(experiment)
    if verbose:
        shown = (f"sqlite:///{display_path(TRACKING_DB)}"
                 if uri == f"sqlite:///{TRACKING_DB}" else uri)
        print(f"MLflow: experiment '{experiment}' -> {shown}")
    return mlflow
