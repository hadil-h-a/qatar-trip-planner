"""Génère des profils de voyageurs SIMULES (à remplacer par les vraies réponses du sondage).

3 profils latents (fan de foot, culturel, famille/détente). Le budget journalier suit une
relation linéaire (type de voyage, durée, intérêts, âge) + bruit gaussien : les performances
de la régression sur ces données ne prouvent rien sur le monde réel.
Usage : python -m src.simulate_survey
"""
import numpy as np
import pandas as pd
from .config import DATA

PROFILS = {  # poids, âge moyen, probas (seul, famille, amis), centres [foot, culture, divertissement, détente]
    "fan": (0.40, 28, [0.30, 0.10, 0.60], [9, 4, 6, 3]),
    "culturel": (0.30, 38, [0.45, 0.25, 0.30], [3, 9, 5, 6]),
    "famille": (0.30, 42, [0.10, 0.75, 0.15], [4, 5, 8, 8]),
}
BONUS_TYPE = {"seul": 0, "amis": 150, "famille": 350}


def simulate(n: int = 150, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    noms = list(PROFILS)
    rows = []
    for i in range(1, n + 1):
        w, age_m, p_type, centre = PROFILS[noms[rng.choice(3, p=[PROFILS[k][0] for k in noms])]]
        age = int(np.clip(rng.normal(age_m, 8), 18, 65))
        typ = ["seul", "famille", "amis"][rng.choice(3, p=p_type)]
        duree = int(np.clip(round(rng.normal(5, 1.8)), 2, 10))
        sc = [int(np.clip(round(rng.normal(c, 1.3)), 0, 10)) for c in centre]
        budget = 450 + BONUS_TYPE[typ] + 35 * duree + 25 * sc[2] + 15 * sc[0] + 5 * (age - 30) + rng.normal(0, 120)
        budget = int(np.clip(round(budget / 50) * 50, 250, 2000))
        rows.append([i, age, typ, duree, budget, *sc, 1])
    cols = ["id", "age", "type_voyage", "duree_jours", "budget_jour_QAR",
            "score_football", "score_culture_arabe", "score_divertissement", "score_detente", "simule"]
    return pd.DataFrame(rows, columns=cols)


if __name__ == "__main__":
    df = simulate()
    df.to_csv(DATA / "profils_voyageurs.csv", index=False, encoding="utf-8-sig")
    print(df.describe().round(1))
