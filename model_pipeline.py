"""
model_pipeline.py
Fonctions modulaires du pipeline ML (prédiction du churn bancaire).
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET = "Exited"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """Charge le CSV et prétraite les données.

    Étapes : suppression des colonnes inutiles, encodage de Gender,
    séparation X / y puis découpage train / test.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
        random_state (int): graine aléatoire (reproductibilité).

    Returns:
        tuple: x_train, x_test, y_train, y_test
    """
    df = pd.read_csv(csv_path)

    if TARGET not in df.columns:
        raise ValueError(f"Colonne cible '{TARGET}' absente du fichier.")

    df = df.drop(columns=COLUMNS_TO_DROP, errors="ignore")
    df = df.drop_duplicates().dropna()

    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    x = df.drop(columns=[TARGET])
    y = df[TARGET]

    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et le retourne."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle : accuracy, matrice de confusion, rapport.

    Returns:
        float: l'accuracy sur le jeu de test.
    """
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy : {accuracy * 100:.2f} %")
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("Rapport de classification :")
    print(classification_report(y_test, y_pred))
    return accuracy


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans : {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle joblib sauvegardé."""
    model = joblib.load(path)
    print(f"Modèle chargé depuis : {path}")
    return model
import pandas as pd

def predict(model, features: dict):
    """Retourne la prédiction (0 ou 1) pour un client."""
    df = pd.DataFrame([features])
    return int(model.predict(df)[0])
import pandas as pd

FEATURES = ["CreditScore", "Gender", "Age", "Tenure", "Balance",
            "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]

def predict(model, features: dict):
    """Retourne la prédiction (0 = reste, 1 = churn) pour un client."""
    df = pd.DataFrame([features])[FEATURES]   # garantit l'ordre des colonnes
    return int(model.predict(df)[0])
