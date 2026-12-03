# 📉 Prédiction de l'attrition client (churn) — Télécom

Prédire **quels clients vont résilier leur abonnement**, et surtout **pourquoi**, pour que l'équipe marketing puisse agir avant leur départ.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-boosting-green) ![SHAP](https://img.shields.io/badge/SHAP-explicabilité-purple) ![Streamlit](https://img.shields.io/badge/Streamlit-app-red)

## 🎯 Le problème

Un opérateur perd environ **26 % de ses clients**. Acquérir un nouveau client coûte bien plus cher que d'en garder un : il faut donc repérer les clients à risque **et** comprendre les raisons de leur départ.

Données : [Telco Customer Churn (IBM)](https://github.com/IBM/telco-customer-churn-on-icp4d), 7 043 clients, 20 variables (contrat, services, facturation, ancienneté).

## 🧭 Démarche

1. **Analyse exploratoire** (`notebooks/01_exploration.ipynb`) : taux de churn par contrat, ancienneté, moyen de paiement, nombre de services.
2. **Feature engineering** (`src/data.py`) : nombre de services souscrits, facture moyenne par mois, indicateur « client récent ».
3. **Modélisation** (`src/train.py`) : comparaison de 3 modèles en validation croisée stratifiée (5 plis), avec gestion du déséquilibre des classes.
4. **Choix du seuil de décision** : le seuil qui maximise le F1 plutôt que 0,5 par défaut.
5. **Explicabilité** avec SHAP : quelles variables poussent un client vers le départ.
6. **Application Streamlit** (`app.py`) : saisir le profil d'un client et obtenir sa probabilité de départ.

## 📊 Résultats (jeu de test, 20 % des données)

| Modèle | ROC-AUC (CV) | ROC-AUC (test) | Rappel | Précision | F1 |
|---|---|---|---|---|---|
| Régression logistique | **0,847** | **0,846** | 0,797 | 0,507 | 0,620 |
| Random Forest | 0,845 | 0,841 | 0,759 | 0,529 | 0,623 |
| XGBoost | 0,846 | 0,843 | 0,778 | 0,523 | 0,626 |

Avec le seuil optimisé (**0,54**), le modèle retenu détecte **77 % des clients qui partent** (rappel), avec une précision de 53 %.

💡 **Enseignement :** la régression logistique fait jeu égal avec XGBoost. Sur ces données tabulaires bien préparées, un modèle simple et interprétable suffit : c'est lui qui est retenu.

![Courbes ROC](reports/figures/roc_curves.png)

## 🔍 Pourquoi les clients partent (SHAP)

![Importance SHAP](reports/figures/shap_importance.png)

- **Contrat mensuel** : de loin le premier facteur de départ.
- **Faible ancienneté** : les 6 premiers mois sont critiques.
- **Pas de sécurité en ligne / pas de support technique** : les clients peu « équipés » partent plus.
- **Fibre optique et facture élevée** : sensibilité au prix.

**Recommandations métier :** proposer un passage au contrat annuel aux clients mensuels récents, et offrir la sécurité en ligne ou le support pendant les premiers mois.

## 🚀 Lancer le projet

```bash
git clone https://github.com/ritejdkhili3/telco-churn-prediction.git
cd telco-churn-prediction
pip install -r requirements.txt

python -m src.train        # télécharge les données, entraîne, enregistre le modèle et les graphiques
streamlit run app.py       # ouvre l'application
```

## 📁 Structure

```
├── app.py                      # application Streamlit
├── notebooks/01_exploration.ipynb
├── src/
│   ├── data.py                 # chargement, nettoyage, feature engineering
│   └── train.py                # comparaison des modèles, seuil, SHAP
├── reports/
│   ├── metrics.json
│   └── figures/
└── requirements.txt
```

## 👤 Auteur

**Ritej Dkhili** — AI & Data Engineer · [Portfolio](https://ritejdkhili3.github.io) · [LinkedIn](https://www.linkedin.com/in/dkhili-ritej-515ba030a/)
