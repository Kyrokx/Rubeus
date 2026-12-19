"""
Backtest de rentabilité — la question qui compte vraiment.

Avoir un modèle "précis" ne suffit pas. La vraie question est :
si j'avais parié selon ce modèle sur les matchs du passé (jamais vus à
l'entraînement), est-ce que j'aurais gagné ou perdu de l'argent, compte
tenu des vraies cotes proposées à l'époque ?

Stratégie simulée : value betting
    - Pour chaque match, on compare la probabilité du modèle à la probabilité
      implicite de la cote du bookmaker (1 / cote, ajustée de la marge).
    - On ne parie QUE quand le modèle pense qu'un résultat est nettement plus
      probable que ce que la cote implique (= "value bet").
    - On simule une mise fixe (ex: 1 unité) par pari, et on calcule le ROI.

Si le ROI est négatif ou proche de 0 sur plusieurs saisons de test, le
modèle n'a pas d'edge réel : la précision affichée ne suffit pas à battre
la marge du bookmaker.
"""

import pandas as pd
import numpy as np
from scipy import stats


def implied_probabilities(odds_home, odds_draw, odds_away):
    """
    Convertit les cotes décimales en probabilités implicites, en retirant
    la marge du bookmaker (overround) pour avoir une estimation "juste".
    """
    raw = np.array([1 / odds_home, 1 / odds_draw, 1 / odds_away])
    overround = raw.sum()  # > 1, c'est la marge du bookmaker
    return raw / overround  # normalisé à somme = 1


def simulate_value_betting(test_df: pd.DataFrame, edge_threshold: float = 0.05, stake: float = 1.0):
    """
    Simule une stratégie de value betting sur le dataset de test.

    edge_threshold : on ne parie que si proba_modèle - proba_implicite_marché
                     dépasse ce seuil (ex: 0.05 = 5 points de pourcentage d'edge)
    stake          : mise fixe par pari (unités abstraites)
    """
    results = []

    for _, row in test_df.iterrows():
        if pd.isna(row["odds_home"]) or pd.isna(row["odds_draw"]) or pd.isna(row["odds_away"]):
            continue

        implied = implied_probabilities(row["odds_home"], row["odds_draw"], row["odds_away"])
        model_probs = [row["proba_domicile"], row["proba_nul"], row["proba_exterieur"]]
        odds = [row["odds_home"], row["odds_draw"], row["odds_away"]]
        outcomes = [1, 0, 2]  # domicile, nul, extérieur — doit matcher target

        for i, outcome in enumerate(outcomes):
            edge = model_probs[i] - implied[i]
            if edge >= edge_threshold:
                won = (row["target"] == outcome)
                pnl = stake * (odds[i] - 1) if won else -stake
                results.append({
                    "date": row["date"],
                    "match": f"{row['home_team']} vs {row['away_team']}",
                    "pari": ["Domicile", "Nul", "Extérieur"][i],
                    "cote": odds[i],
                    "proba_modele": round(model_probs[i], 3),
                    "proba_marche": round(implied[i], 3),
                    "edge": round(edge, 3),
                    "gagne": won,
                    "pnl": round(pnl, 3),
                })

    bets_df = pd.DataFrame(results)

    if bets_df.empty:
        print(f"Aucun pari déclenché avec edge_threshold={edge_threshold}. "
              f"Essaie un seuil plus bas, ou le modèle n'a pas assez de confiance.")
        return bets_df

    total_staked = len(bets_df) * stake
    total_pnl = bets_df["pnl"].sum()
    roi = total_pnl / total_staked * 100
    win_rate = bets_df["gagne"].mean()

    # Test de significativité : le ROI observé est-il distinguable du bruit ?
    # On teste si le P&L moyen par pari est significativement différent de 0
    # (t-test à un échantillon). Avec peu de paris, même un "bon" ROI peut
    # n'être que du hasard — c'est le piège n°1 du backtesting sportif.
    pnl_per_bet = bets_df["pnl"].values
    if len(pnl_per_bet) >= 2 and pnl_per_bet.std() > 0:
        t_stat, p_value = stats.ttest_1samp(pnl_per_bet, 0)
    else:
        p_value = 1.0

    print(f"\n{'='*50}")
    print(f"BACKTEST — edge_threshold={edge_threshold}, mise={stake}")
    print(f"{'='*50}")
    print(f"Nombre de paris déclenchés : {len(bets_df)}")
    print(f"Taux de réussite           : {win_rate:.1%}")
    print(f"Mise totale                : {total_staked:.1f}")
    print(f"P&L total                  : {total_pnl:+.2f}")
    print(f"ROI                        : {roi:+.2f}%")
    print(f"p-value (ROI ≠ 0 par hasard ?) : {p_value:.3f}")

    if len(bets_df) < 100:
        print(f"\n⚠ Échantillon très petit ({len(bets_df)} paris) — un ROI même élevé n'est")
        print("  pas fiable ici. Il faut au minimum plusieurs centaines de paris avant de")
        print("  tirer une conclusion, idéalement sur plusieurs saisons/ligues séparées.")
    elif p_value > 0.05:
        print(f"\n⚠ p-value={p_value:.3f} > 0.05 : le ROI observé n'est PAS statistiquement")
        print("  distinguable du hasard. Ne pas déduire un edge réel de ce seul résultat.")
    elif roi <= 0:
        print("\n⚠ ROI négatif ou nul : à ce stade, le modèle ne bat pas le marché.")
    else:
        print("\n✓ ROI positif ET statistiquement significatif sur cet échantillon.")
        print("  Reste prudent : reproduis le test sur d'autres saisons/ligues avant de")
        print("  parier en conditions réelles. Un seul backtest positif ne suffit jamais.")

    return bets_df


def scan_thresholds(test_df: pd.DataFrame, thresholds=(0.02, 0.05, 0.08, 0.10, 0.15)):
    """
    Teste plusieurs seuils d'edge pour voir où se situe le meilleur compromis
    volume de paris / ROI. Un edge_threshold trop bas = beaucoup de paris mais
    bruités ; trop haut = peu de paris mais plus sélectifs.
    """
    summary = []
    for t in thresholds:
        bets = simulate_value_betting(test_df, edge_threshold=t)
        if not bets.empty:
            summary.append({
                "edge_threshold": t,
                "nb_paris": len(bets),
                "win_rate": round(bets["gagne"].mean(), 3),
                "roi_pct": round(bets["pnl"].sum() / len(bets) * 100, 2),
            })
    return pd.DataFrame(summary)


if __name__ == "__main__":
    test_df = pd.read_csv("data/processed/test_predictions.csv", parse_dates=["date"])
    print("\n--- Scan de plusieurs seuils d'edge ---")
    print(scan_thresholds(test_df).to_string(index=False))

    print("\n--- Détail au seuil 0.05 ---")
    simulate_value_betting(test_df, edge_threshold=0.05)
