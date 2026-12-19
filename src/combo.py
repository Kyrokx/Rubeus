from src.model import predict
from src.backtest import implied_probabilities

SEUIL_SAFE   = 0.60  # combiné prudent
SEUIL_RISQUE = 0.50  # combiné risqué
EDGE_MIN     = 0.05  # n'inclut un match que si le modèle a au moins 5pts d'edge vs le marché

def build_combo(matches: list) -> dict:
    """
    matches = liste de dicts (features au format src/features.py) :
    [
        {
            "home": "Burnley",
            "away": "Sheffield United",
            "features": { ... },   # dict avec les clés de FEATURE_COLS (src/model.py)
            "cote_home": 1.85,
            "cote_nul":  3.40,
            "cote_away": 4.20
        },
        ...
    ]

    IMPORTANT : cette fonction sert à GÉNÉRER des combinés à partir de
    prédictions, pas à prouver qu'elles sont rentables. La seule preuve de
    rentabilité valable est le backtest (src/backtest.py) sur données
    historiques avant de miser de l'argent réel.
    """
    resultats = []

    for match in matches:
        probas = predict(match["features"])
        implied = implied_probabilities(match["cote_home"], match["cote_nul"], match["cote_away"])
        # implied = [home, draw, away] dans cet ordre (voir backtest.py)
        edges = {
            "domicile":  probas["domicile"] - implied[0],
            "nul":       probas["nul"] - implied[1],
            "exterieur": probas["exterieur"] - implied[2],
        }

        # Choisit l'issue avec le meilleur edge vs marché, pas juste la proba la plus haute
        meilleur = max(edges, key=edges.get)
        edge_max = edges[meilleur]

        cote_par_issue = {
            "domicile": match["cote_home"],
            "nul": match["cote_nul"],
            "exterieur": match["cote_away"],
        }
        label_par_issue = {
            "domicile": f"{match['home']} gagne",
            "nul": "Match nul",
            "exterieur": f"{match['away']} gagne",
        }

        resultats.append({
            "match":      f"{match['home']} vs {match['away']}",
            "prediction": label_par_issue[meilleur],
            "proba":      probas[meilleur],
            "edge":       round(edge_max, 3),
            "cote":       cote_par_issue[meilleur],
            "probas":     probas,
            "a_edge":     edge_max >= EDGE_MIN,
        })

    # Trie par edge décroissant (pas juste la proba brute — un match où le
    # modèle est confiant mais où le marché l'est tout autant n'a pas de valeur)
    resultats.sort(key=lambda x: x["edge"], reverse=True)

    # Filtre : proba ET edge suffisant (sinon on sélectionne des favoris
    # évidents sans aucune valeur ajoutée par rapport au marché)
    combo_safe   = [r for r in resultats if r["proba"] >= SEUIL_SAFE and r["a_edge"]]
    combo_risque = [r for r in resultats if r["proba"] >= SEUIL_RISQUE and r["a_edge"]]

    def calcule_combo(selection):
        if not selection:
            return None
        cote_combined = 1.0
        proba_combined = 1.0
        for r in selection:
            cote_combined  *= r["cote"]
            proba_combined *= r["proba"]
        return {
            "selections":      selection,
            "cote_combinee":   round(cote_combined, 2),
            "proba_combinee":  round(proba_combined, 3),
            "esperance":       round(proba_combined * cote_combined, 3)
        }

    return {
        "tous":         resultats,
        "combo_safe":   calcule_combo(combo_safe),
        "combo_risque": calcule_combo(combo_risque)
    }


def affiche_combo(resultat: dict):
    print("\n" + "="*50)
    print("🔴 RUBEUS — Analyse des matchs")
    print("="*50)

    print("\n📊 Toutes les prédictions :")
    for r in resultat["tous"]:
        print(f"  {r['match']}")
        print(f"    → {r['prediction']} ({r['proba']:.0%} confiance, cote {r['cote']})")
        print(f"    → Probas : Dom {r['probas']['domicile']:.0%} | Nul {r['probas']['nul']:.0%} | Ext {r['probas']['exterieur']:.0%}")

    for nom, combo in [("✅ SAFE", resultat["combo_safe"]), ("⚡ RISQUÉ", resultat["combo_risque"])]:
        print(f"\n{nom} :")
        if not combo:
            print("  Aucun match assez confiant.")
        else:
            for r in combo["selections"]:
                print(f"  ✓ {r['prediction']} ({r['proba']:.0%})")
            print(f"  Cote combinée  : {combo['cote_combinee']}")
            print(f"  Proba combinée : {combo['proba_combinee']:.1%}")
            print(f"  Espérance      : {combo['esperance']} (>1 = rentable)")