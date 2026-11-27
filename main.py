"""
main.py
Point d'entrée : exécute les étapes du pipeline via des arguments CLI.

Exemples :
    python main.py --prepare
    python main.py --train
    python main.py --evaluate
    python main.py --all
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument(
        "--train", action="store_true", help="Entraîner et sauvegarder le modèle"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Charger et évaluer le modèle"
    )
    parser.add_argument("--all", action="store_true", help="Exécuter tout le pipeline")
    return parser.parse_args()


def main():
    args = parse_args()

    if not any([args.prepare, args.train, args.evaluate, args.all]):
        print("Aucune action choisie. Utilise --help.")
        return

    # Les données sont nécessaires à toutes les étapes
    x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)

    if args.prepare or args.all:
        print(f"Données prêtes : train={x_train.shape}, test={x_test.shape}")

    if args.train or args.all:
        model = train_model(x_train, y_train)
        save_model(model, MODEL_PATH)

    if args.evaluate or args.all:
        model = load_model(MODEL_PATH)
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
