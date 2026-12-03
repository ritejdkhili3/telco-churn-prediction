"""Chargement et nettoyage du jeu de données Telco Customer Churn (IBM)."""
from pathlib import Path

import pandas as pd

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "telco.csv"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
TARGET = "Churn"


def load_raw() -> pd.DataFrame:
    """Lit le CSV local, ou le télécharge s'il est absent."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(DATA_URL).to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige les types et ajoute quelques variables métier."""
    df = df.copy()
    # TotalCharges contient des espaces pour les clients arrivés ce mois-ci
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    df = df.drop(columns=["customerID"])

    # Variables métier
    services = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    df["nb_services"] = (df[services] == "Yes").sum(axis=1)
    df["charge_par_mois_moyenne"] = df["TotalCharges"] / df["tenure"].replace(0, 1)
    df["client_recent"] = (df["tenure"] <= 6).astype(int)
    return df


def split_xy(df: pd.DataFrame):
    return df.drop(columns=[TARGET]), df[TARGET]
