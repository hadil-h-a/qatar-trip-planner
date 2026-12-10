"""Exécute tout le modèle Data Mining dans le terminal (sans l'application).
Usage : python run_model.py
Les résultats sont aussi enregistrés dans reports/resultats_modele.txt
"""
import io
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.algos import dbscan_geo, kmeans_scan
from src.config import INTERETS, ROOT
from src.data import load_data, load_raw
from src.planner import QatarPlanner


def titre(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def main():
    pd.set_option("display.width", 140, "display.max_columns", 20)
    titre("1. DONNÉES")
    raw = load_raw()
    d = load_data()
    for k in raw:
        print(f"{k:8s}: {raw[k].shape[0]:4d} lignes brutes -> {d[k].shape[0]:4d} après nettoyage")
    print("Valeurs manquantes (survey, lieux, hôtels) :", int(raw["survey"].isna().sum().sum()), int(raw["lieux"].isna().sum().sum()), int(raw["hotels"].isna().sum().sum()))

    titre("2. PRÉTRAITEMENT + PCA (profils voyageurs)")
    P = QatarPlanner(d)
    Xs = P.scaler.transform(P.X_survey)
    ratio = PCA().fit(Xs).explained_variance_ratio_
    print("Variance expliquée par composante (%) :", (ratio * 100).round(1).tolist())
    print(f"Composantes pour >= 80 % : {int(np.argmax(ratio.cumsum() >= 0.8)) + 1}")

    titre("3. K-MEANS : coude et silhouette")
    print(pd.DataFrame(kmeans_scan(Xs, range(2, 9))).round(3).to_string(index=False))

    titre("4. FUZZY C-MEANS : profils voyageurs (c = 3)")
    print(f"FPC = {P.fcm.fpc_:.3f} (1/c = 0.333 : aucune structure ; 1 : partition nette) · {P.fcm.n_iter_} itérations")
    print("Profils trouvés :", P.profile_labels)
    hard = np.array(P.profile_labels)[P.fcm.labels()]
    print(P.X_survey.assign(profil=hard).groupby("profil")[["age", "budget_jour_QAR", "duree_jours"] + INTERETS].mean().round(1))
    print(f"Silhouette (affectation dure) = {silhouette_score(Xs, P.fcm.labels()):.3f}")

    titre("5. K-MEDOIDS : segmentation des hôtels")
    print(P.hotels.groupby("segment")["prix_nuit_QAR"].agg(["count", "min", "mean", "max"]).round(0))
    print("Hôtels médoïdes :", P.hotels.loc[P.hotels["medoide"], "nom"].tolist())

    titre("6. DBSCAN GPS : lieux isolés (eps = 10 km, minPts = 3)")
    L = d["lieux"][d["lieux"]["type"] != "transport"]
    lab = dbscan_geo(L["latitude"], L["longitude"], eps_km=10, min_samples=3)
    print("Zones :", len(set(lab) - {-1}), "· isolés :", L.loc[lab == -1, "nom"].tolist())

    titre("7. RÉGRESSION LINÉAIRE MULTIPLE : budget journalier")
    print(f"R2 test = {P.reg_metrics['R2']:.3f} · MAE = {P.reg_metrics['MAE']:.0f} QAR")
    print("Coefficients (QAR par unité) :\n" + P.reg_coefs.round(1).to_string())
    print("(profils SIMULÉS : ces métriques valident la méthode, pas le monde réel)")

    titre("8. EXEMPLE COMPLET : voyageur fan de foot, 28 ans, entre amis, 5 jours, 800 QAR/jour")
    ints = {"score_football": 9, "score_culture_arabe": 4, "score_divertissement": 6, "score_detente": 3}
    user = dict(age=28, type_voyage="amis", duree_jours=5, budget_jour_QAR=800, **ints)
    print("Profil flou (%) :\n" + P.profile(user).round(1).to_string())
    print(f"Budget typique du profil (régression) : {P.typical_budget(user):.0f} QAR/jour")
    m = P.select_matches("2025-12-04", 5, 9, "Tunisie")
    print("\nMatchs retenus :\n" + m[["date", "heure_locale", "affiche", "stade"]].to_string(index=False))
    h = P.recommend_hotels(800, m)
    print("\nHôtels recommandés :\n" + h[["nom", "segment", "prix_nuit_QAR", "dist_km"]].round(1).to_string(index=False))
    plan = P.build_itinerary("2025-12-04", 5, ints, m)
    print("\nProgramme :")
    for p in plan:
        mt = "" if p["match"] is None else f"[match : {p['match']['affiche']}] "
        print(f"  Jour {p['jour']} ({p['date'].date()}) {mt}-> {', '.join(p['lieux']['nom'])}")
    print("\nBudget estimé (QAR) :", {k: round(v) for k, v in P.trip_budget(h.iloc[0]['prix_nuit_QAR'], 5, m, plan).items()})


if __name__ == "__main__":
    buf = io.StringIO()
    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s); buf.write(s); return len(s)
    with redirect_stdout(Tee()):
        main()
    out = ROOT / "reports" / "resultats_modele.txt"
    out.write_text(buf.getvalue(), encoding="utf-8")
    print(f"\n[OK] Résultats enregistrés dans {out}")
