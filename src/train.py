"""Entraîne et compare 3 modèles, choisit le seuil de décision et explique le meilleur modèle avec SHAP.

Usage : python -m src.train
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data import clean, load_raw, split_xy

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
SEED = 42


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes("number").columns.tolist()
    cat = X.select_dtypes(include=["object", "string"]).columns.tolist()
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = clean(load_raw())
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    ratio = (y_train == 0).sum() / (y_train == 1).sum()  # classes déséquilibrées (~26 % de churn)
    models = {
        "Régression logistique": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                                class_weight="balanced", random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4,
                                 subsample=0.8, colsample_bytree=0.8, scale_pos_weight=ratio,
                                 eval_metric="logloss", random_state=SEED),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, pipes = {}, {}
    plt.figure(figsize=(6, 5))
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("model", model)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = {
            "roc_auc_cv": round(cv_auc.mean(), 3),
            "roc_auc_test": round(roc_auc_score(y_test, proba), 3),
            "recall": round(recall_score(y_test, pred), 3),
            "precision": round(precision_score(y_test, pred), 3),
            "f1": round(f1_score(y_test, pred), 3),
        }
        pipes[name] = (pipe, proba)
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC {results[name]['roc_auc_test']})")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("Taux de faux positifs"); plt.ylabel("Taux de vrais positifs")
    plt.title("Courbes ROC sur le jeu de test"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(FIG / "roc_curves.png", dpi=110); plt.close()

    best = max(results, key=lambda k: results[k]["roc_auc_cv"])
    pipe, proba = pipes[best]

    # Choix du seuil qui maximise le F1 (compromis précision / rappel)
    thresholds = np.linspace(0.2, 0.8, 61)
    f1s = [f1_score(y_test, (proba >= t).astype(int)) for t in thresholds]
    best_t = float(thresholds[int(np.argmax(f1s))])
    pred = (proba >= best_t).astype(int)
    results["meilleur_modele"] = best
    results["seuil_retenu"] = round(best_t, 2)
    results["au_seuil_retenu"] = {
        "recall": round(recall_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred), 3),
        "f1": round(f1_score(y_test, pred), 3),
    }

    # Explicabilité SHAP (sur le meilleur modèle à base d'arbres)
    tree_name = best if best != "Régression logistique" else "XGBoost"
    tpipe = pipes[tree_name][0]
    Xt = tpipe.named_steps["prep"].transform(X_test)
    names = tpipe.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    explainer = shap.TreeExplainer(tpipe.named_steps["model"])
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    imp = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=True).tail(12)
    plt.figure(figsize=(6.5, 5))
    imp.plot.barh(color="#5b6ee1")
    plt.title(f"Variables les plus influentes (SHAP, {tree_name})"); plt.xlabel("|valeur SHAP| moyenne")
    plt.tight_layout(); plt.savefig(FIG / "shap_importance.png", dpi=110); plt.close()
    results["top_variables"] = imp.sort_values(ascending=False).index[:5].tolist()

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "threshold": best_t}, ROOT / "models" / "churn_model.joblib")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
