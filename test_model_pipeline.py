"""Exemple de test unitaire."""
import os


def test_project_files_exist():
    for f in ("model_pipeline.py", "main.py", "pipeline_prefect.py"):
        assert os.path.exists(f)
