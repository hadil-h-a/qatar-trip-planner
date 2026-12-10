"""Moteur de recommandation : relie le chatbot aux algorithmes de Data Mining.

- Fuzzy C-Means  -> profil flou du voyageur (entraîné sur les profils du sondage)
- K-Medoids      -> segmentation des hôtels (prix + position)
- K-Means (GPS)  -> regroupement des lieux par proximité pour former les journées
- Régression     -> budget journalier typique d'un profil
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .algos import FuzzyCMeans, haversine_km, kmedoids
from .config import CENTRE_DOHA, INTERETS, TYPES_VOYAGE

REPAS_TRANSPORT_QAR = 150  # estimation forfaitaire par jour (hypothèse documentée)


class QatarPlanner:
    def __init__(self, data: dict, seed: int = 42):
        self.d, self.seed = data, seed
        self._fit_profiles()
        self._fit_budget_model()
        self._fit_hotels()

    # ------------------------------------------------------------------ profils
    @staticmethod
    def _matrix(df: pd.DataFrame) -> pd.DataFrame:
        X = df[["age", "budget_jour_QAR", "duree_jours"] + INTERETS].astype(float).copy()
        for t in TYPES_VOYAGE:
            X["t_" + t] = (df["type_voyage"] == t).astype(float)
        return X

    def _fit_profiles(self, c: int = 3):
        sv = self.d["survey"]
        self.X_survey = self._matrix(sv)
        self.scaler = StandardScaler().fit(self.X_survey)
        self.fcm = FuzzyCMeans(c=c, m=2.0, seed=self.seed).fit(self.scaler.transform(self.X_survey))
        hard = self.fcm.labels()
        means = self.X_survey.groupby(hard).mean()
        lab = {}
        f = means["score_football"].idxmax()
        lab[f] = "Fan de foot"
        rest = [k for k in means.index if k != f]
        cu = means.loc[rest, "score_culture_arabe"].idxmax()
        lab[cu] = "Passionné de culture"
        for k in rest:
            lab.setdefault(k, "Famille & détente")
        self.profile_labels = [lab[i] for i in range(c)]

    def profile(self, user: dict) -> pd.Series:
        """Profil flou (en %) d'un voyageur, trié par appartenance décroissante."""
        x = self._matrix(pd.DataFrame([user]))
        u = self.fcm.membership(self.scaler.transform(x))[:, 0]
        return pd.Series(u * 100, index=self.profile_labels).sort_values(ascending=False)

    # ------------------------------------------------------------------ budget
    def _fit_budget_model(self):
        X = self.X_survey.drop(columns=["budget_jour_QAR", "t_seul"])
        y = self.X_survey["budget_jour_QAR"]
        self.reg_cols = list(X.columns)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=self.seed)
        m = LinearRegression().fit(Xtr, ytr)
        p = m.predict(Xte)
        self.reg_metrics = {"R2": r2_score(yte, p), "MAE": mean_absolute_error(yte, p)}
        self.reg = LinearRegression().fit(X, y)
        self.reg_coefs = pd.Series(self.reg.coef_, index=self.reg_cols)

    def typical_budget(self, user: dict) -> float:
        x = self._matrix(pd.DataFrame([user]))[self.reg_cols]
        return float(self.reg.predict(x)[0])

    # ------------------------------------------------------------------ hôtels
    def _fit_hotels(self, k: int = 3):
        h = self.d["hotels"].copy()
        Z = StandardScaler().fit_transform(h[["prix_nuit_QAR", "latitude", "longitude"]]) * np.array([1.0, 0.25, 0.25])  # le prix domine
        med, lab = kmedoids(Z, k=k, seed=self.seed)
        order = h.groupby(lab)["prix_nuit_QAR"].mean().sort_values().index.tolist()
        names = {c: n for c, n in zip(order, ["Économique", "Haut de gamme", "Luxe"][:k])}
        h["segment"] = [names[l] for l in lab]
        h["medoide"] = False
        h.loc[med, "medoide"] = True
        self.hotels = h

    def stadiums(self) -> pd.DataFrame:
        L = self.d["lieux"]
        return L[L["type"] == "stade"]

    def recommend_hotels(self, budget_jour: float, matches: pd.DataFrame, n: int = 3) -> pd.DataFrame:
        h = self.hotels.copy()
        st = self.stadiums().set_index("nom")
        if len(matches):
            pts = [(st.loc[s, "latitude"], st.loc[s, "longitude"]) for s in matches["stade"].unique() if s in st.index]
        else:
            pts = [CENTRE_DOHA]
        h["dist_km"] = [np.mean([haversine_km(a, b, la, lo) for la, lo in pts]) for a, b in zip(h["latitude"], h["longitude"])]
        target = 0.55 * budget_jour
        h["adequation_prix"] = (1 - (h["prix_nuit_QAR"] - target).abs() / target).clip(0, 1)
        h["proximite"] = 1 - h["dist_km"] / max(h["dist_km"].max(), 1e-9)
        h["score"] = 0.65 * h["adequation_prix"] + 0.35 * h["proximite"]
        ok = h[h["prix_nuit_QAR"] <= 0.75 * budget_jour]
        pool = ok if len(ok) >= 1 else h.nsmallest(n, "prix_nuit_QAR")
        return pool.nlargest(n, "score")[["nom", "zone", "segment", "prix_nuit_QAR", "dist_km", "score", "latitude", "longitude", "statut_prix"]]

    # ------------------------------------------------------------------ matchs
    def select_matches(self, arrivee, duree: int, football: float, equipe: str = "Aucune") -> pd.DataFrame:
        ev = self.d["events"]
        arrivee = pd.Timestamp(arrivee)
        fin = arrivee + pd.Timedelta(days=duree - 1)
        w = ev[(ev["date"] >= arrivee) & (ev["date"] <= fin)].copy()
        if w.empty or football < 3:
            return w.iloc[0:0]
        n_max = int(min(duree, max(1, round(football / 10 * duree * 0.6))))
        w["priorite"] = (
            5 * ((w["equipe1"] == equipe) | (w["equipe2"] == equipe)).astype(int)
            + 2 * w["phase"].isin(["Finale", "Demi-finales", "Match pour la 3e place"]).astype(int)
            + (w["heure_h"] >= 19).astype(int)
        )
        best_per_day = w.sort_values(["date", "priorite", "heure_h"], ascending=[True, False, False]).drop_duplicates("date")
        top = best_per_day.nlargest(n_max, "priorite", keep="all").head(n_max)
        return top.sort_values(["date", "heure_h"]).reset_index(drop=True)

    # ------------------------------------------------------------------ programme
    def build_itinerary(self, arrivee, duree: int, interets: dict, matches: pd.DataFrame) -> list:
        """Un jour = un cluster géographique de lieux (K-Means sur GPS), choisis selon les intérêts."""
        L = self.d["lieux"]
        pool = L[~L["type"].isin(["stade", "transport"])].copy()
        w = np.array([interets[c] for c in INTERETS], float)
        w = w / w.sum() if w.sum() else np.ones(4) / 4
        pool["affinite"] = pool[INTERETS].values @ w
        top = pool.nlargest(min(len(pool), 3 * duree), "affinite").reset_index(drop=True)
        k = min(duree, len(top))
        km = KMeans(n_clusters=k, n_init=10, random_state=self.seed).fit(top[["latitude", "longitude"]])
        top["cluster"] = km.labels_
        clusters = top.groupby("cluster")["affinite"].mean().sort_values(ascending=False).index.tolist()
        days = [pd.Timestamp(arrivee) + pd.Timedelta(days=i) for i in range(duree)]
        st = self.stadiums().set_index("nom")
        match_by_day = {r["date"]: r for _, r in matches.iterrows()}
        free = clusters.copy()
        plan = []
        for i, day in enumerate(days):
            m = match_by_day.get(day)
            if m is not None and free:  # cluster le plus proche du stade du jour
                la, lo = st.loc[m["stade"], ["latitude", "longitude"]]
                cl = min(free, key=lambda c: haversine_km(la, lo, *km.cluster_centers_[c]))
            elif free:
                cl = free[0]
            else:
                cl = clusters[i % len(clusters)]
            if cl in free:
                free.remove(cl)
            lieux = top[top["cluster"] == cl].nlargest(2 if m is not None else 3, "affinite")
            plan.append({"jour": i + 1, "date": day, "match": m, "lieux": lieux})
        return plan

    # ------------------------------------------------------------------ budget
    def trip_budget(self, hotel_price: float, duree: int, matches: pd.DataFrame, plan: list) -> dict:
        st = self.stadiums().set_index("nom")
        billets = float(sum(st.loc[s, "cout_estime_QAR"] for s in matches["stade"])) if len(matches) else 0.0
        activites = float(sum(p["lieux"]["cout_estime_QAR"].sum() for p in plan))
        out = {
            "Hébergement": hotel_price * duree,
            "Billets de match": billets,
            "Activités": activites,
            "Repas & transport": REPAS_TRANSPORT_QAR * duree,
        }
        out["Total"] = sum(out.values())
        return out
