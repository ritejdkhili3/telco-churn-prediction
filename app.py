"""Application Streamlit : estimer le risque de départ d'un client.

Lancer : streamlit run app.py   (après `python -m src.train`)
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.data import clean

MODEL = Path(__file__).parent / "models" / "churn_model.joblib"

st.set_page_config(page_title="Risque de churn", page_icon="📉", layout="centered")
st.title("📉 Estimer le risque de départ d'un client")
st.caption("Modèle entraîné sur le jeu public Telco Customer Churn (IBM).")

if not MODEL.exists():
    st.error("Modèle introuvable : lancez d'abord `python -m src.train`.")
    st.stop()
bundle = joblib.load(MODEL)
pipe, seuil = bundle["pipeline"], bundle["threshold"]

c1, c2 = st.columns(2)
with c1:
    tenure = st.slider("Ancienneté (mois)", 0, 72, 6)
    contract = st.selectbox("Contrat", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet", ["Fiber optic", "DSL", "No"])
    payment = st.selectbox("Paiement", ["Electronic check", "Mailed check",
                                        "Bank transfer (automatic)", "Credit card (automatic)"])
with c2:
    monthly = st.number_input("Facture mensuelle ($)", 18.0, 120.0, 75.0)
    security = st.selectbox("Sécurité en ligne", ["No", "Yes", "No internet service"])
    support = st.selectbox("Support technique", ["No", "Yes", "No internet service"])
    senior = st.checkbox("Client senior")

row = {
    "gender": "Female", "SeniorCitizen": int(senior), "Partner": "No", "Dependents": "No",
    "tenure": tenure, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": internet,
    "OnlineSecurity": security, "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": support,
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": contract, "PaperlessBilling": "Yes",
    "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": monthly * max(tenure, 1),
    "customerID": "demo", "Churn": "No",
}
X = clean(pd.DataFrame([row])).drop(columns=["Churn"])
proba = float(pipe.predict_proba(X)[0, 1])

st.metric("Probabilité de départ", f"{proba:.0%}")
st.progress(min(proba, 1.0))
if proba >= seuil:
    st.warning("Client à risque : proposer un engagement annuel ou un service de support.")
else:
    st.success("Risque faible.")
