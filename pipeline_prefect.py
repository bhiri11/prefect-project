"""Pipeline MLOps orchestré avec Prefect (Atelier 3).

Usage :
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train        (alias : entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install
"""

import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path
from prefect import flow, task, get_run_logger

# Étape qualité/sécurité : on ne cible QUE nos fichiers (sinon le venv est scanné)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
CSV_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
API_HOST = "0.0.0.0"  # nosec B104
API_PORT = "8000"
TEST_FILE = Path("test_model_pipeline.py")

TEST_TEMPLATE = '''"""Exemple de test unitaire."""
import os


def test_project_files_exist():
    for f in ("model_pipeline.py", "main.py", "pipeline_prefect.py"):
        assert os.path.exists(f)
'''


def run_cmd(cmd: list[str]) -> None:
    """Exécute une commande, affiche la sortie et lève une erreur si échec."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)  # nosec B603
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(cmd)}")


# ----------------------------------------------------------------------
# TASKS : environnement et qualité du code
# ----------------------------------------------------------------------
@task(name="Installer les dépendances")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_code():
    run_cmd([sys.executable, "-m", "black", *PROJECT_FILES])


@task(name="Qualité du code (flake8)")
def check_quality():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length=100", *PROJECT_FILES])


@task(name="Sécurité du code (bandit)")
def check_security():
    run_cmd([sys.executable, "-m", "bandit", "-q", *PROJECT_FILES])


@task(name="Tests unitaires (pytest)")
def run_unit_tests():
    if not TEST_FILE.exists():
        TEST_FILE.write_text(TEST_TEMPLATE, encoding="utf-8")
    run_cmd([sys.executable, "-m", "pytest", "-q", str(TEST_FILE)])


# ----------------------------------------------------------------------
# TASKS : data / modèle (appellent les fonctions du projet)
# ----------------------------------------------------------------------
# ADAPTEZ les imports et signatures à vos fonctions réelles.
@task(name="Préparation des données")
def prepare_data_task():
    from model_pipeline import prepare_data

    return prepare_data(CSV_PATH)  # ex. X_train, X_test, y_train, y_test


@task(name="Entraînement du modèle")
def train_model_task(X_train, y_train):
    from model_pipeline import train_model

    return train_model(X_train, y_train)


@task(name="Sauvegarder le modèle")
def save_model_task(model):
    from model_pipeline import save_model

    save_model(model, MODEL_PATH)
    return MODEL_PATH


@task(name="Charger le modèle")
def load_model_task():
    from model_pipeline import load_model

    return load_model(MODEL_PATH)


@task(name="Évaluer le modèle")
def evaluate_model_task(model, X_test, y_test):
    from model_pipeline import evaluate_model

    return evaluate_model(model, X_test, y_test)
@task(name="Lancer l'API FastAPI")
def run_api():
    logger = get_run_logger()
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} introuvable : lancez d'abord --flow train"
        )
    logger.info("API disponible sur http://127.0.0.1:%s/docs (Ctrl+C pour arrêter)", API_PORT)
    cmd = [
        sys.executable, "-m", "uvicorn", "app:app",
        "--host", API_HOST, "--port", API_PORT,
    ]
    try:
        # Pas de capture_output : les logs uvicorn s'affichent en direct
        subprocess.run(cmd, check=True)  # nosec B603
    except KeyboardInterrupt:
        logger.info("API arrêtée.")

# ----------------------------------------------------------------------
# FLOWS
# ----------------------------------------------------------------------
@flow(name="install", log_prints=True)
def install_flow():
    install_dependencies()


@flow(name="code", log_prints=True)
def code_flow():
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train", log_prints=True)
def train_flow():
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    # Les données de test doivent être reconstruites pour l'évaluation
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, X_test, y_test)


@flow(name="all", log_prints=True)
def all_flow():
    # Étapes code (après installation des dépendances) puis ML : 2-3-4-6
    code_flow()
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)
    return evaluate_model_task(model, X_test, y_test)
@flow(name="api", log_prints=True)
def api_flow():
    install_dependencies()
    run_api()

FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
    "api": api_flow,

}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
