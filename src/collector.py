"""
Collecteur de données — football-data.co.uk

Remplace l'ancien collector basé sur API-Football : gratuit, sans clé API,
sans limite de requêtes, avec cotes de plusieurs bookmakers incluses.

Ligues ciblées (2e divisions européennes) :
    E1  = Championship (Angleterre)
    F2  = Ligue 2 (France)
    SP2 = Segunda División (Espagne)

Format des fichiers sources : https://www.football-data.co.uk/mmz4281/{saison}/{code}.csv
où {saison} est au format "2324" pour 2023-2024.
"""

import os
import pandas as pd

DATA_RAW_PATH = "data/raw"
BASE_URL = "https://www.football-data.co.uk/mmz4281"

LEAGUES = {
    "E1":  "Championship",
    "F2":  "Ligue 2",
    "SP2": "Segunda Division",
}

# Colonnes qu'on garde (le reste varie selon les saisons/ligues et n'est pas fiable)
KEEP_COLUMNS = [
    "Div", "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR",          # résultat final
    "HTHG", "HTAG", "HTR",          # résultat mi-temps
    "HS", "AS", "HST", "AST",       # tirs / tirs cadrés
    "HC", "AC",                     # corners
    "HY", "AY", "HR", "AR",         # cartons
    # Cotes Bet365 (le bookmaker le plus constamment présent sur toute la période)
    "B365H", "B365D", "B365A",
    # Cotes moyennes du marché (quand disponibles) — bonne baseline de "consensus"
    "AvgH", "AvgD", "AvgA",
    "MaxH", "MaxD", "MaxA",
]


def _season_code(start_year: int) -> str:
    """2023 -> '2324' (saison 2023-2024)."""
    return f"{str(start_year)[-2:]}{str(start_year + 1)[-2:]}"


def download_league_season(league_code: str, start_year: int, force: bool = False) -> pd.DataFrame:
    """
    Télécharge (ou relit depuis le cache local) un CSV saison/ligue.
    Ne garde que les colonnes utiles et normalise les noms en snake_case.
    """
    season = _season_code(start_year)
    cache_path = f"{DATA_RAW_PATH}/{league_code}_{season}.csv"
    os.makedirs(DATA_RAW_PATH, exist_ok=True)

    if os.path.exists(cache_path) and not force:
        return pd.read_csv(cache_path, parse_dates=["date"])

    url = f"{BASE_URL}/{season}/{league_code}.csv"
    try:
        df = pd.read_csv(url, encoding="latin1")
    except Exception as e:
        print(f"  ⚠ Impossible de télécharger {league_code} {season} : {e}")
        return pd.DataFrame()

    # Garde seulement les colonnes présentes (certaines manquent selon saisons)
    available = [c for c in KEEP_COLUMNS if c in df.columns]
    df = df[available].copy()

    # Normalisation des noms
    df = df.rename(columns={
        "Div": "league", "Date": "date",
        "HomeTeam": "home_team", "AwayTeam": "away_team",
        "FTHG": "home_goals", "FTAG": "away_goals", "FTR": "result",
        "HTHG": "ht_home_goals", "HTAG": "ht_away_goals", "HTR": "ht_result",
        "HS": "home_shots", "AS": "away_shots",
        "HST": "home_shots_target", "AST": "away_shots_target",
        "HC": "home_corners", "AC": "away_corners",
        "HY": "home_yellow", "AY": "away_yellow",
        "HR": "home_red", "AR": "away_red",
        "B365H": "odds_home", "B365D": "odds_draw", "B365A": "odds_away",
        "AvgH": "avg_odds_home", "AvgD": "avg_odds_draw", "AvgA": "avg_odds_away",
        "MaxH": "max_odds_home", "MaxD": "max_odds_draw", "MaxA": "max_odds_away",
    })

    # Dates au format jj/mm/aa ou jj/mm/aaaa selon les saisons
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["date", "home_team", "away_team"])
    df["season"] = f"{start_year}-{start_year + 1}"

    df.to_csv(cache_path, index=False)
    print(f"  ✓ {league_code} {df['season'].iloc[0] if len(df) else season} : {len(df)} matchs")
    return df


def build_dataset(league_codes=None, start_year=2010, end_year=2024, force=False) -> pd.DataFrame:
    """
    Télécharge et concatène plusieurs saisons pour une ou plusieurs ligues.

    Exemple :
        df = build_dataset(["E1", "F2", "SP2"], start_year=2010, end_year=2024)
    """
    if league_codes is None:
        league_codes = list(LEAGUES.keys())

    all_dfs = []
    for code in league_codes:
        print(f"Téléchargement {LEAGUES.get(code, code)} ({code})...")
        for year in range(start_year, end_year + 1):
            df = download_league_season(code, year, force=force)
            if not df.empty:
                all_dfs.append(df)

    if not all_dfs:
        raise RuntimeError("Aucune donnée téléchargée — vérifie ta connexion internet.")

    full = pd.concat(all_dfs, ignore_index=True)
    full = full.sort_values("date").reset_index(drop=True)

    out_path = f"{DATA_RAW_PATH}/combined_niche_leagues.csv"
    full.to_csv(out_path, index=False)
    print(f"\nTotal : {len(full)} matchs sur {full['league'].nunique()} ligue(s), "
          f"de {full['date'].min().date()} à {full['date'].max().date()}")
    print(f"Sauvegardé → {out_path}")

    return full


if __name__ == "__main__":
    build_dataset(start_year=2010, end_year=2024)
