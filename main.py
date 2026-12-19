"""
Pipeline complet Rubeus v2 — Phase 1 : validation de l'edge statistique.

Étapes :
    1. Télécharger les données (3 ligues niche, plusieurs saisons)
    2. Construire les features (sans fuite de données)
    3. Entraîner le modèle avec split temporel
    4. Backtester la rentabilité réelle (ROI vs cotes historiques)

Lance simplement : python main.py
"""

from src.collector import build_dataset
from src.features import build_feature_dataset
from src.model import train
from src.backtest import scan_thresholds, simulate_value_betting

import pandas as pd
import os

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)


def run_pipeline(start_year=2010, end_year=2024, test_seasons=2):
    print("### Étape 1/4 — Téléchargement des données ###")
    raw = build_dataset(
        league_codes=["E1", "F2", "SP2"],
        start_year=start_year,
        end_year=end_year,
    )

    print("\n### Étape 2/4 — Construction des features (sans fuite) ###")
    features = build_feature_dataset(raw)
    features.to_csv("data/processed/training_data.csv", index=False)
    print(f"{len(features)} matchs utilisables après filtrage du début de saison.")

    print("\n### Étape 3/4 — Entraînement (split temporel) ###")
    model, test_df = train(test_seasons=test_seasons)

    print("\n### Étape 4/4 — Backtest de rentabilité ###")
    print("\nScan de plusieurs seuils d'edge :")
    summary = scan_thresholds(test_df)
    print(summary.to_string(index=False) if not summary.empty else "Aucun résultat.")

    return model, test_df, summary


if __name__ == "__main__":
    run_pipeline()
