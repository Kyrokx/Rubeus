"""
Construction des features — SANS fuite de données (no leakage).

Règle d'or : pour prédire le match du jour J, on n'utilise QUE les matchs
antérieurs à J. Jamais un résultat futur, jamais une stat calculée sur
"toute la saison" qui inclurait des matchs pas encore joués au moment J.

L'ancienne version du projet calculait les stats sur la saison complète
(wins/draws/losses de toute l'année), ce qui incluait des matchs joués
APRÈS le match à prédire — c'était de la triche involontaire qui rendait
les scores de précision en backtest non fiables.

Ici, tout est calculé avec un historique "glissant" (rolling), équipe par
équipe, trié par date, en ne regardant jamais en avant.
"""

import pandas as pd
import numpy as np


def _result_points(gf: int, ga: int) -> int:
    """Points gagnés par l'équipe selon son nombre de buts marqués/encaissés."""
    if gf > ga:
        return 3
    elif gf == ga:
        return 1
    return 0


def _team_match_history(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforme le dataframe (1 ligne = 1 match) en format long
    (1 ligne = 1 équipe pour 1 match), pour pouvoir calculer facilement
    des stats glissantes par équipe triées dans le temps.
    """
    home = df[[
        "date", "league", "season", "home_team", "away_team",
        "home_goals", "away_goals",
        "home_shots", "away_shots", "home_corners",
        "odds_home", "odds_draw", "odds_away", "result",
    ]].copy()
    home["team"] = home["home_team"]
    home["opponent"] = home["away_team"]
    home["is_home"] = 1
    home["goals_for"] = home["home_goals"]
    home["goals_against"] = home["away_goals"]
    home["shots_for"] = home.get("home_shots", np.nan)
    home["shots_against"] = home.get("away_shots", np.nan)
    home["corners_for"] = home.get("home_corners", np.nan)

    away = df[[
        "date", "league", "season", "home_team", "away_team",
        "home_goals", "away_goals",
        "home_shots", "away_shots", "home_corners",
        "odds_home", "odds_draw", "odds_away", "result",
    ]].copy()
    away["team"] = away["away_team"]
    away["opponent"] = away["home_team"]
    away["is_home"] = 0
    away["goals_for"] = away["away_goals"]
    away["goals_against"] = away["home_goals"]
    away["shots_for"] = away.get("away_shots", np.nan)
    away["shots_against"] = away.get("home_shots", np.nan)
    away["corners_for"] = away.get("away_corners", np.nan) if "away_corners" in away else np.nan

    long_df = pd.concat([home, away], ignore_index=True)
    long_df = long_df.sort_values(["team", "date"]).reset_index(drop=True)
    long_df["points"] = long_df.apply(lambda r: _result_points(r["goals_for"], r["goals_against"]), axis=1)
    return long_df


def _rolling_team_stats(long_df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Pour chaque ligne (match d'une équipe), calcule les stats glissantes
    sur les `window` matchs PRÉCÉDENTS de cette équipe (shift(1) avant le
    rolling = on exclut explicitement le match courant).
    """
    g = long_df.groupby("team", group_keys=False)

    def _roll(s):
        return s.shift(1).rolling(window, min_periods=1).mean()

    long_df["form_points_avg"] = g["points"].apply(_roll)
    long_df["goals_scored_avg"] = g["goals_for"].apply(_roll)
    long_df["goals_conceded_avg"] = g["goals_against"].apply(_roll)
    long_df["shots_for_avg"] = g["shots_for"].apply(_roll)
    long_df["shots_against_avg"] = g["shots_against"].apply(_roll)

    # Nombre de matchs déjà joués avant celui-ci (pour savoir si les stats sont fiables)
    long_df["matches_played_before"] = g.cumcount()

    # Repos depuis le dernier match (en jours) — fatigue / calendrier chargé
    long_df["days_since_last_match"] = g["date"].diff().dt.days

    return long_df


def _head_to_head_score(df: pd.DataFrame, max_lookback: int = 10) -> pd.DataFrame:
    """
    Pour chaque match, calcule le % de victoires de l'équipe à domicile
    sur les confrontations directes précédentes (toujours antérieures à la date).
    """
    df = df.sort_values("date").reset_index(drop=True)
    h2h_home_winrate = []

    # Index par paire d'équipes pour retrouver vite l'historique
    history = {}

    for _, row in df.iterrows():
        key = tuple(sorted([row["home_team"], row["away_team"]]))
        past_matches = history.get(key, [])

        if not past_matches:
            h2h_home_winrate.append(0.5)  # pas d'historique → neutre
        else:
            recent = past_matches[-max_lookback:]
            home_wins = sum(
                1 for m in recent
                if (m["home_team"] == row["home_team"] and m["result"] == "H")
                or (m["away_team"] == row["home_team"] and m["result"] == "A")
            )
            h2h_home_winrate.append(round(home_wins / len(recent), 3))

        history.setdefault(key, []).append(row)

    df["h2h_home_winrate"] = h2h_home_winrate
    return df


def build_feature_dataset(df: pd.DataFrame, rolling_window: int = 5) -> pd.DataFrame:
    """
    Pipeline complet : part du dataset brut (1 ligne = 1 match) et retourne
    un dataset de features prêt pour l'entraînement, sans fuite de données.
    """
    df = df.sort_values("date").reset_index(drop=True)

    # 1. Stats glissantes par équipe (forme, buts, tirs...)
    long_df = _team_match_history(df)
    long_df = _rolling_team_stats(long_df, window=rolling_window)

    # On ne garde que les lignes "home" et "away" séparément pour remerger
    home_feats = long_df[long_df["is_home"] == 1][[
        "date", "home_team", "away_team",
        "form_points_avg", "goals_scored_avg", "goals_conceded_avg",
        "shots_for_avg", "shots_against_avg",
        "matches_played_before", "days_since_last_match",
    ]].rename(columns={
        "form_points_avg": "home_form",
        "goals_scored_avg": "home_goals_scored_avg",
        "goals_conceded_avg": "home_goals_conceded_avg",
        "shots_for_avg": "home_shots_for_avg",
        "shots_against_avg": "home_shots_against_avg",
        "matches_played_before": "home_matches_played_before",
        "days_since_last_match": "home_days_rest",
    })

    away_feats = long_df[long_df["is_home"] == 0][[
        "date", "home_team", "away_team",
        "form_points_avg", "goals_scored_avg", "goals_conceded_avg",
        "shots_for_avg", "shots_against_avg",
        "matches_played_before", "days_since_last_match",
    ]].rename(columns={
        "form_points_avg": "away_form",
        "goals_scored_avg": "away_goals_scored_avg",
        "goals_conceded_avg": "away_goals_conceded_avg",
        "shots_for_avg": "away_shots_for_avg",
        "shots_against_avg": "away_shots_against_avg",
        "matches_played_before": "away_matches_played_before",
        "days_since_last_match": "away_days_rest",
    })

    # 2. Fusion avec le dataset original (clé: date + home_team + away_team)
    merged = df.merge(home_feats, on=["date", "home_team", "away_team"], how="left")
    merged = merged.merge(away_feats, on=["date", "home_team", "away_team"], how="left")

    # 3. Head-to-head
    merged = _head_to_head_score(merged)

    # 4. Filtre : on retire les tout premiers matchs de chaque équipe (pas assez
    #    d'historique pour une feature de forme fiable — évite le bruit)
    MIN_MATCHES = 3
    merged = merged[
        (merged["home_matches_played_before"] >= MIN_MATCHES) &
        (merged["away_matches_played_before"] >= MIN_MATCHES)
    ].copy()

    # 5. Cible : 0 = nul, 1 = domicile, 2 = extérieur (garde la convention de v1)
    merged["target"] = merged["result"].map({"D": 0, "H": 1, "A": 2})

    # Colonnes finales pour le modèle
    feature_cols = [
        "home_form", "away_form",
        "home_goals_scored_avg", "home_goals_conceded_avg",
        "away_goals_scored_avg", "away_goals_conceded_avg",
        "home_shots_for_avg", "home_shots_against_avg",
        "away_shots_for_avg", "away_shots_against_avg",
        "home_days_rest", "away_days_rest",
        "h2h_home_winrate",
    ]
    meta_cols = [
        "date", "league", "season", "home_team", "away_team",
        "odds_home", "odds_draw", "odds_away", "target",
    ]

    final = merged[meta_cols + feature_cols].copy()

    # Remplace les NaN résiduels (ex: première feature de repos) par la médiane
    for col in feature_cols:
        final[col] = final[col].fillna(final[col].median())

    return final


if __name__ == "__main__":
    raw = pd.read_csv("data/raw/combined_niche_leagues.csv", parse_dates=["date"])
    features = build_feature_dataset(raw)
    features.to_csv("data/processed/training_data.csv", index=False)
    print(f"Dataset de features : {len(features)} matchs, {features.shape[1]} colonnes")
    print(features.head())
