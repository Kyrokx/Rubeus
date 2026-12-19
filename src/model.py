"""
Entraînement et prédiction — avec split TEMPOREL (pas aléatoire).

Pourquoi un split temporel et pas train_test_split classique :
En sport, un split aléatoire mélange passé et futur dans le train et le
test. Le modèle peut alors "apprendre" des patterns de saisons qui, dans
la réalité, seraient arrivées après les matchs qu'on veut prédire — ce qui
gonfle artificiellement le score de précision en test sans refléter la
performance réelle en production.

Ici : les dernières saisons (ex: 2 dernières) servent de test, tout ce qui
précède sert à l'entraînement. C'est la seule façon honnête d'évaluer un
modèle de prédiction de matchs.
"""

import pandas as pd
import xgboost as xgb
import joblib
from sklearn.metrics import accuracy_score, classification_report, log_loss, brier_score_loss

MODEL_PATH = "models/rubeus_v2.pkl"

FEATURE_COLS = [
    "home_form", "away_form",
    "home_goals_scored_avg", "home_goals_conceded_avg",
    "away_goals_scored_avg", "away_goals_conceded_avg",
    "home_shots_for_avg", "home_shots_against_avg",
    "away_shots_for_avg", "away_shots_against_avg",
    "home_days_rest", "away_days_rest",
    "h2h_home_winrate",
]


def temporal_split(df: pd.DataFrame, test_seasons: int = 2):
    """
    Découpe le dataset par date : les `test_seasons` dernières saisons
    (par ordre chronologique) servent de test, le reste d'entraînement.
    """
    df = df.sort_values("date").reset_index(drop=True)
    seasons_sorted = sorted(df["season"].unique())
    test_season_list = seasons_sorted[-test_seasons:]

    train = df[~df["season"].isin(test_season_list)].copy()
    test = df[df["season"].isin(test_season_list)].copy()

    print(f"Train : {len(train)} matchs ({train['season'].min()} → {train['season'].max()})")
    print(f"Test  : {len(test)} matchs ({', '.join(test_season_list)})")

    return train, test


def train(data_path="data/processed/training_data.csv", test_seasons: int = 2):
    df = pd.read_csv(data_path, parse_dates=["date"])
    train_df, test_df = temporal_split(df, test_seasons=test_seasons)

    X_train, y_train = train_df[FEATURE_COLS], train_df["target"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["target"]

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        eval_metric="mlogloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    ll = log_loss(y_test, y_proba)

    print(f"\nPrécision (test, hors-échantillon temporel) : {acc:.2%}")
    print(f"Log loss : {ll:.4f}  (plus bas = mieux ; un modèle qui dit toujours 'je sais pas' ~1.0986)")
    print(classification_report(y_test, y_pred, target_names=["Nul", "Dom.", "Ext."]))

    # Baseline naïve : toujours prédire le résultat le plus fréquent (domicile gagne)
    baseline_acc = (y_test == 1).mean()
    print(f"Baseline 'toujours domicile gagne' : {baseline_acc:.2%}")
    if acc <= baseline_acc:
        print("⚠ Le modèle ne bat même pas la baseline naïve — pas encore d'edge exploitable.")

    joblib.dump(model, MODEL_PATH)
    print(f"\nModèle sauvegardé → {MODEL_PATH}")

    # Renvoie aussi test_df + proba pour le backtest ROI (voir backtest.py)
    test_df = test_df.copy()
    test_df["proba_nul"] = y_proba[:, 0]
    test_df["proba_domicile"] = y_proba[:, 1]
    test_df["proba_exterieur"] = y_proba[:, 2]
    test_df.to_csv("data/processed/test_predictions.csv", index=False)

    return model, test_df


def predict(features: dict):
    model = joblib.load(MODEL_PATH)
    df = pd.DataFrame([features])[FEATURE_COLS]
    probas = model.predict_proba(df)[0]

    return {
        "nul": round(probas[0], 3),
        "domicile": round(probas[1], 3),
        "exterieur": round(probas[2], 3),
    }


if __name__ == "__main__":
    train()
