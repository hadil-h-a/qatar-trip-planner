"""Génère et exécute le notebook EDA : python notebooks/build_notebook.py"""
import nbformat as nbf
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md, new_notebook
from nbconvert.preprocessors import ExecutePreprocessor
from pathlib import Path

C = []
C.append(md(r'''# Qatar Trip Planner — EDA, prétraitement et Data Mining
**Mini-projet Data Mining — 3 DNI — 2026**

Ce notebook déroule toutes les étapes de la démarche : inspection → qualité des données → statistiques descriptives → analyses univariée, bivariée et des valeurs aberrantes → prétraitement → réduction de dimension (PCA) → clustering (K-Means, K-Medoids, Fuzzy C-Means, DBSCAN, hiérarchique) → régression multiple.

> **Statut des données** (voir `data/README_DATASETS.txt`) : `evenements.csv` réel · `lieux_doha.csv` GPS approximatif + scores estimés · `hotels.csv` 3 prix réels + 18 estimés · `profils_voyageurs.csv` **simulé**. Les résultats chiffrés sur les profils simulés servent à valider la méthode, pas à tirer des conclusions sur de vrais voyageurs.'''))

C.append(code(r'''import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "..")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from src.config import *
from src.data import load_raw, clean, in_qatar
from src.algos import FuzzyCMeans, kmedoids, kmeans_scan, dbscan_geo, haversine_km

sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({"figure.dpi": 100, "axes.titleweight": "bold", "axes.titlecolor": MAROON, "axes.edgecolor": "#999"})
FIG.mkdir(parents=True, exist_ok=True)
def save(name):
    plt.tight_layout(); plt.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=130); plt.show()'''))

# ---------------- 1
C.append(md('## 1. Chargement et inspection des 4 datasets'))
C.append(code(r'''raw = load_raw()
lieux, hotels, ev, sv = raw["lieux"], raw["hotels"], raw["events"], raw["survey"]
for name, df in raw.items():
    print(f"=== {name} : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    display(df.dtypes.to_frame("type").T)
    display(df.head(3))'''))

# ---------------- 2
C.append(md('## 2. Qualité des données : manquants, doublons, cohérence'))
C.append(code(r'''quality = pd.DataFrame({
    "lignes": {k: len(v) for k, v in raw.items()},
    "valeurs_manquantes": {k: int(v.isna().sum().sum()) for k, v in raw.items()},
    "doublons_lignes": {k: int(v.duplicated().sum()) for k, v in raw.items()},
})
display(quality)
print("Colonnes avec manquants :")
for k, v in raw.items():
    m = v.isna().sum(); m = m[m > 0]
    if len(m): print(f"  {k}:", m.to_dict())'''))
C.append(code(r'''checks = {
    "lieux : scores dans [0,10]": bool(lieux[INTERETS + ["score_famille"]].stack().between(0, 10).all()),
    "lieux : GPS dans le Qatar": bool(in_qatar(lieux).all()),
    "hotels : prix > 0": bool((hotels["prix_nuit_QAR"] > 0).all()),
    "hotels : GPS dans le Qatar": bool(in_qatar(hotels).all()),
    "survey : age dans [18,70]": bool(sv["age"].between(18, 70).all()),
    "survey : scores dans [0,10]": bool(sv[INTERETS].stack().between(0, 10).all()),
    "survey : budget >= 250": bool((sv["budget_jour_QAR"] >= 250).all()),
    "events : 32 matchs": len(ev) == 32,
    "events : dates dans [1-18 dec 2025]": bool(pd.to_datetime(ev["date"]).between("2025-12-01", "2025-12-18").all()),
}
display(pd.Series(checks, name="OK ?").to_frame())
print("Manquants dans events = equipes des quarts/demies non connues dans la source (pas une erreur).")'''))
C.append(md('''**Décisions de nettoyage** (appliquées dans `src/data.py::clean`) : suppression des doublons, conversion numérique, bornage des scores à [0,10], parsing des dates, remplacement des équipes manquantes par un libellé de phase (`affiche`), normalisation de `type_voyage`.'''))
C.append(code(r'''data = clean(raw)
lieux, hotels, ev, sv = data["lieux"], data["hotels"], data["events"], data["survey"]
print({k: v.shape for k, v in data.items()})
display(ev[["date", "heure_locale", "stade", "affiche"]].head())'''))

# ---------------- 3
C.append(md('## 3. Statistiques descriptives (profils voyageurs)'))
C.append(code(r'''num = ["age", "duree_jours", "budget_jour_QAR"] + INTERETS
desc = sv[num].describe().T
desc["skew"] = sv[num].skew(); desc["kurtosis"] = sv[num].kurt()
display(desc.round(2))
display(sv["type_voyage"].value_counts(normalize=True).mul(100).round(1).to_frame("%"))'''))

# ---------------- 4
C.append(md('## 4. Analyse univariée'))
C.append(code(r'''fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for ax, c in zip(axes.ravel(), num):
    sns.histplot(sv[c], kde=True, ax=ax, color=MAROON, bins=15)
    ax.set_title(c); ax.set_xlabel("")
sns.countplot(x="type_voyage", data=sv, ax=axes.ravel()[-1], color=MAROON_LIGHT)
axes.ravel()[-1].set_title("type_voyage")
save("01_distributions_survey")'''))

# ---------------- 5
C.append(md('## 5. Valeurs aberrantes (IQR, z-score, DBSCAN spatial)'))
C.append(code(r'''def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return int(((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)).sum())
out = pd.DataFrame({
    "outliers_IQR": {c: iqr_outliers(sv[c]) for c in num},
    "outliers_z>3": {c: int((np.abs(stats.zscore(sv[c])) > 3).sum()) for c in num},
})
display(out)
fig, ax = plt.subplots(figsize=(11, 4))
sns.boxplot(data=sv[num].apply(lambda s: (s - s.min()) / (s.max() - s.min())), ax=ax, color=ROSE)
ax.set_title("Boîtes à moustaches (variables ramenées sur [0,1])"); plt.xticks(rotation=20)
save("02_boxplots_survey")'''))
C.append(code(r'''# Lieux aberrants géographiquement : distance au centre de Doha (Souq Waqif)
lieux["dist_centre_km"] = haversine_km(CENTRE_DOHA[0], CENTRE_DOHA[1], lieux["latitude"], lieux["longitude"])
d = lieux.sort_values("dist_centre_km", ascending=False)[["nom", "type", "zone", "dist_centre_km"]]
display(d.head(5).round(1))
lieux["dbscan_10km"] = dbscan_geo(lieux["latitude"], lieux["longitude"], eps_km=10, min_samples=3)
print("Lieux isolés (bruit DBSCAN, eps=10 km, minPts=3) :", lieux.loc[lieux["dbscan_10km"] == -1, "nom"].tolist())'''))

# ---------------- 6
C.append(md('## 6. Analyse bivariée (corrélations, budget selon le type de voyage)'))
C.append(code(r'''fig, ax = plt.subplots(figsize=(7.5, 6))
sns.heatmap(sv[num].corr(), annot=True, fmt=".2f", cmap=sns.light_palette(MAROON, as_cmap=True), ax=ax, vmin=-1, vmax=1)
ax.set_title("Matrice de corrélation (survey)")
save("03_correlation_survey")'''))
C.append(code(r'''fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.boxplot(x="type_voyage", y="budget_jour_QAR", data=sv, ax=axes[0], palette=[MAROON, MAROON_LIGHT, GOLD])
sns.scatterplot(x="score_football", y="budget_jour_QAR", hue="type_voyage", data=sv, ax=axes[1], palette=[MAROON, MAROON_LIGHT, GOLD])
sns.scatterplot(x="age", y="budget_jour_QAR", hue="type_voyage", data=sv, ax=axes[2], palette=[MAROON, MAROON_LIGHT, GOLD])
axes[0].set_title("Budget par type de voyage"); axes[1].set_title("Budget vs football"); axes[2].set_title("Budget vs âge")
save("04_bivarie_budget")
groups = [g["budget_jour_QAR"].values for _, g in sv.groupby("type_voyage")]
F, p = stats.f_oneway(*groups)
print(f"ANOVA budget ~ type_voyage : F = {F:.1f}, p = {p:.2e}  ->", "différence significative" if p < 0.05 else "pas de différence")
display(sv.groupby("type_voyage")[["age", "duree_jours", "budget_jour_QAR"] + INTERETS].mean().round(1))'''))

# ---------------- 7
C.append(md('## 7. EDA des lieux, hôtels et événements'))
C.append(code(r'''fig, axes = plt.subplots(1, 2, figsize=(14, 5))
tmp = lieux[lieux["type"] != "transport"].groupby("type")[INTERETS].mean()
sns.heatmap(tmp, annot=True, fmt=".1f", cmap=sns.light_palette(MAROON, as_cmap=True), ax=axes[0])
axes[0].set_title("Score moyen par type de lieu (0-10)")
sns.scatterplot(x="longitude", y="latitude", hue="type", size="cout_estime_QAR", sizes=(40, 300), data=lieux, ax=axes[1], palette=PALETTE)
for _, r in lieux.iterrows():
    axes[1].annotate(r["nom"].split(" (")[0][:16], (r["longitude"], r["latitude"]), fontsize=6, alpha=.7)
axes[1].set_title("Carte des lieux (taille = coût estimé)")
save("05_lieux")'''))
C.append(code(r'''fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
sns.histplot(hotels["prix_nuit_QAR"], bins=10, color=MAROON, ax=axes[0]); axes[0].set_title("Prix par nuit (QAR)")
hz = hotels.groupby("zone")["prix_nuit_QAR"].mean().sort_values()
hz.plot.barh(color=MAROON_LIGHT, ax=axes[1]); axes[1].set_title("Prix moyen par zone")
hotels["statut_prix"].str.split(" ").str[0].value_counts().plot.bar(color=[GOLD, MAROON], ax=axes[2]); axes[2].set_title("Prix réels vs estimés")
save("06_hotels")'''))
C.append(code(r'''fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
ev.groupby(ev["date"].dt.strftime("%d/%m")).size().plot.bar(color=MAROON, ax=axes[0]); axes[0].set_title("Matchs par jour")
ev["stade"].value_counts().plot.barh(color=MAROON_LIGHT, ax=axes[1]); axes[1].set_title("Matchs par stade")
sns.histplot(ev["heure_h"], bins=range(13, 23), color=GOLD, ax=axes[2]); axes[2].set_title("Heure du coup d'envoi")
save("07_evenements")
display(ev.groupby("phase").size().to_frame("matchs"))'''))

# ---------------- 8
C.append(md('''## 8. Prétraitement : encodage et normalisation
Variables numériques d'échelles très différentes (âge ~30, budget ~800, scores 0-10) → la normalisation est indispensable pour K-Means / FCM / PCA, qui reposent sur des distances.'''))
C.append(code(r'''X = sv[["age", "budget_jour_QAR", "duree_jours"] + INTERETS].astype(float).copy()
for t in TYPES_VOYAGE:
    X["t_" + t] = (sv["type_voyage"] == t).astype(float)      # encodage one-hot
std = StandardScaler().fit(X); Xs = pd.DataFrame(std.transform(X), columns=X.columns)
mm = MinMaxScaler().fit(X);   Xm = pd.DataFrame(mm.transform(X), columns=X.columns)
display(pd.DataFrame({"brut_std": X.std(), "standard_std": Xs.std(), "minmax_min": Xm.min(), "minmax_max": Xm.max()}).round(2))
Path = __import__("pathlib").Path
(DATA / "processed").mkdir(exist_ok=True)
Xs.to_csv(DATA / "processed" / "survey_features_standardisees.csv", index=False)
print("Choix : StandardScaler (z-score) pour les algorithmes à distance euclidienne.")'''))

# ---------------- 9
C.append(md('## 9. Réduction de dimension : PCA'))
C.append(code(r'''pca = PCA().fit(Xs)
ev_ratio = pca.explained_variance_ratio_
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].bar(range(1, len(ev_ratio) + 1), ev_ratio * 100, color=MAROON_LIGHT)
axes[0].plot(range(1, len(ev_ratio) + 1), ev_ratio.cumsum() * 100, color=MAROON, marker="o")
axes[0].axhline(80, ls="--", color=GOLD); axes[0].set_title("Variance expliquée (%) et cumulée"); axes[0].set_xlabel("Composante")
load = pd.DataFrame(pca.components_[:3].T, index=X.columns, columns=["PC1", "PC2", "PC3"])
sns.heatmap(load, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[1]); axes[1].set_title("Contributions (loadings)")
save("08_pca")
n80 = int(np.argmax(ev_ratio.cumsum() >= 0.8)) + 1
print(f"{n80} composantes expliquent >= 80 % de la variance.")'''))

# ---------------- 10
C.append(md('## 10. Clustering des profils voyageurs'))
C.append(md('### 10.1 K-Means : coude et silhouette'))
C.append(code(r'''scan = pd.DataFrame(kmeans_scan(Xs, range(2, 9)))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(scan["k"], scan["inertie"], marker="o", color=MAROON); axes[0].set_title("Méthode du coude (inertie)")
axes[1].plot(scan["k"], scan["silhouette"], marker="o", color=GOLD); axes[1].set_title("Coefficient de silhouette")
for a in axes: a.set_xlabel("k")
save("09_kmeans_scan")
display(scan.round(3))
best_k = int(scan.loc[scan["silhouette"].idxmax(), "k"]); print("k retenu par silhouette :", best_k)'''))
C.append(md(r'''**Lecture.** La silhouette est modérée (de l'ordre de 0,3) : les groupes de voyageurs se **chevauchent**, ce qui justifie l'approche **floue**. Le k qui maximise la silhouette (affiché ci-dessus) peut différer de 3 ; on **retient k = 3** car les trois profils (fan de foot, passionné de culture, famille et détente) sont interprétables et correspondent aux questions du chatbot. Le choix de k reste un compromis entre critère statistique et interprétabilité.'''))
C.append(md('### 10.2 K-Medoids, Fuzzy C-Means (c = 2..6), hiérarchique'))
C.append(code(r'''k = 3
km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs); lab_km = km.labels_
med, lab_kmed = kmedoids(Xs.values, k=k, seed=42)
fcm_scan = []
for c in range(2, 7):
    f = FuzzyCMeans(c=c, m=2.0, seed=42).fit(Xs.values)
    fcm_scan.append({"c": c, "FPC": f.fpc_, "silhouette_dure": silhouette_score(Xs, f.labels()), "iterations": f.n_iter_})
display(pd.DataFrame(fcm_scan).round(3))
fcm = FuzzyCMeans(c=k, m=2.0, seed=42).fit(Xs.values); lab_fcm = fcm.labels()
agg = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Xs); lab_agg = agg.labels_
print("Taille des clusters :", {"KMeans": np.bincount(lab_km).tolist(), "KMedoids": np.bincount(lab_kmed).tolist(),
      "FCM": np.bincount(lab_fcm).tolist(), "Ward": np.bincount(lab_agg).tolist()})'''))
C.append(code(r'''Z = linkage(Xs, method="ward")
fig, ax = plt.subplots(figsize=(11, 4))
dendrogram(Z, truncate_mode="lastp", p=24, ax=ax, color_threshold=Z[-k + 1, 2], above_threshold_color="#999")
ax.set_title("Dendrogramme (Ward, 24 derniers regroupements)")
save("10_dendrogramme")'''))
C.append(md('### 10.3 Profil flou (Fuzzy C-Means) : un voyageur appartient à plusieurs profils'))
C.append(code(r'''means = X.groupby(lab_fcm).mean()
names = {}
f = means["score_football"].idxmax(); names[f] = "Fan de foot"
rest = [i for i in means.index if i != f]
cu = means.loc[rest, "score_culture_arabe"].idxmax(); names[cu] = "Passionné de culture"
for i in rest: names.setdefault(i, "Famille & détente")
labels = [names[i] for i in range(k)]
display(means.rename(index=names).round(1)[["age", "budget_jour_QAR", "duree_jours"] + INTERETS + ["t_famille"]])
U = pd.DataFrame(fcm.U_.T * 100, columns=labels).round(1)
display(U.head(8))
print(f"FPC = {fcm.fpc_:.3f}  (1/c = {1/k:.3f} : aucune structure ; 1 : partition nette)")
fig, ax = plt.subplots(figsize=(8, 5))
sns.heatmap(U.head(25), cmap=sns.light_palette(MAROON, as_cmap=True), annot=False, ax=ax, cbar_kws={"label": "% d'appartenance"})
ax.set_title("Appartenance floue des 25 premiers voyageurs")
save("11_fcm_memberships")'''))
C.append(code(r'''P2 = PCA(2).fit_transform(Xs)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for a, lab, t in zip(axes, [lab_km, lab_fcm], ["K-Means", "Fuzzy C-Means (opacité = appartenance max)"]):
    for c in range(k):
        m = lab == c
        alpha = fcm.U_.max(axis=0)[m] if a is axes[1] else 0.8
        a.scatter(P2[m, 0], P2[m, 1], s=40, alpha=alpha, color=PALETTE[c], label=f"cluster {c}")
    a.set_title(t); a.set_xlabel("PC1"); a.set_ylabel("PC2"); a.legend()
save("12_clusters_pca")'''))
C.append(md('### 10.4 DBSCAN (valeurs aberrantes) et comparaison des algorithmes'))
C.append(code(r'''from sklearn.neighbors import NearestNeighbors
dist = np.sort(NearestNeighbors(n_neighbors=5).fit(Xs).kneighbors(Xs)[0][:, -1])
fig, ax = plt.subplots(figsize=(7, 3.5)); ax.plot(dist, color=MAROON); ax.set_title("Distance au 5e voisin (choix de eps)")
save("13_kdistance")
eps = float(np.percentile(dist, 90))
lab_db = DBSCAN(eps=eps, min_samples=5).fit_predict(Xs)
print(f"DBSCAN eps={eps:.2f} -> {len(set(lab_db)) - (1 in lab_db)} cluster(s), {(lab_db == -1).sum()} points de bruit")'''))
C.append(code(r'''def metrics(name, lab):
    ok = len(set(lab)) > 1 and (lab != -1).sum() > 2
    m = lab != -1
    return {"algorithme": name, "clusters": len(set(lab) - {-1}),
            "silhouette": silhouette_score(Xs[m], lab[m]) if ok else np.nan,
            "Davies-Bouldin": davies_bouldin_score(Xs[m], lab[m]) if ok else np.nan}
comp = pd.DataFrame([metrics("K-Means", lab_km), metrics("K-Medoids", lab_kmed), metrics("Hiérarchique (Ward)", lab_agg),
                     metrics("Fuzzy C-Means (hard)", lab_fcm), metrics("DBSCAN", lab_db)]).round(3)
display(comp)
print("Silhouette élevée et Davies-Bouldin faible = meilleure séparation.")'''))
C.append(md('### 10.5 DBSCAN géographique sur les lieux (regroupement par proximité GPS)'))
C.append(code(r'''g = lieux[lieux["type"] != "transport"].copy()
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for a, eps_km in zip(axes, [2, 5, 15]):
    lab = dbscan_geo(g["latitude"], g["longitude"], eps_km=eps_km, min_samples=2)
    for c in sorted(set(lab)):
        m = lab == c
        a.scatter(g.loc[m, "longitude"], g.loc[m, "latitude"], s=60, color="#999" if c == -1 else PALETTE[c % len(PALETTE)], label="bruit" if c == -1 else f"zone {c}")
    a.set_title(f"DBSCAN eps={eps_km} km : {len(set(lab) - {-1})} zones, {(lab == -1).sum()} isolés")
save("14_dbscan_geo")'''))

# ---------------- 11
C.append(md('## 11. Segmentation des hôtels (K-Medoids sur prix + position)'))
C.append(code(r'''Zh = StandardScaler().fit_transform(hotels[["prix_nuit_QAR", "latitude", "longitude"]]) * np.array([1.0, 0.25, 0.25])
med_h, lab_h = kmedoids(Zh, k=3, seed=42)
order = hotels.groupby(lab_h)["prix_nuit_QAR"].mean().sort_values().index.tolist()
seg = dict(zip(order, ["Économique", "Haut de gamme", "Luxe"]))
hotels["segment"] = [seg[l] for l in lab_h]
display(hotels.groupby("segment")["prix_nuit_QAR"].agg(["count", "min", "mean", "max"]).round(0))
print("Hôtels médoïdes (représentants de chaque segment) :", hotels.loc[med_h, "nom"].tolist())
fig, ax = plt.subplots(figsize=(8, 4))
sns.stripplot(x="segment", y="prix_nuit_QAR", data=hotels, order=["Économique", "Haut de gamme", "Luxe"], palette=[MAROON_LIGHT, GOLD, MAROON], size=9, ax=ax)
ax.set_title("Segments d'hôtels (K-Medoids)")
save("15_hotels_segments")'''))

# ---------------- 12
C.append(md('## 12. Régression linéaire multiple : budget journalier typique'))
C.append(code(r'''y = sv["budget_jour_QAR"]
Xr = X.drop(columns=["budget_jour_QAR", "t_seul"])      # t_seul = catégorie de référence
Xtr, Xte, ytr, yte = train_test_split(Xr, y, test_size=0.2, random_state=42)
lr = LinearRegression().fit(Xtr, ytr); pred = lr.predict(Xte)
res = pd.DataFrame({"R2": [r2_score(yte, pred)], "MAE (QAR)": [mean_absolute_error(yte, pred)],
                    "RMSE (QAR)": [mean_squared_error(yte, pred) ** 0.5]}).round(3)
display(res)
cv = cross_val_score(LinearRegression(), Xr, y, cv=5, scoring="r2")
print(f"R2 validation croisée 5-fold : {cv.mean():.3f} +/- {cv.std():.3f}")
rg = Ridge(alpha=1.0).fit(Xtr, ytr); print(f"Ridge (alpha=1) R2 test : {r2_score(yte, rg.predict(Xte)):.3f}")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].scatter(yte, pred, color=MAROON, alpha=.8); lim = [y.min(), y.max()]; axes[0].plot(lim, lim, ls="--", color=GOLD)
axes[0].set_title("Prédit vs réel"); axes[0].set_xlabel("réel"); axes[0].set_ylabel("prédit")
axes[1].scatter(pred, yte - pred, color=MAROON_LIGHT); axes[1].axhline(0, ls="--", color=GOLD); axes[1].set_title("Résidus")
pd.Series(lr.coef_, index=Xr.columns).sort_values().plot.barh(color=MAROON, ax=axes[2]); axes[2].set_title("Coefficients (QAR par unité)")
save("16_regression")'''))

# ---------------- 13
C.append(md('''## 13. Conclusions
- **Qualité** : aucun manquant bloquant ; les valeurs manquantes des événements correspondent aux équipes inconnues des phases finales.
- **Prétraitement** : standardisation (z-score) + one-hot du type de voyage, car les variables ont des échelles très différentes.
- **PCA** : quelques composantes suffisent à résumer l'essentiel de la variance ; utile pour visualiser les clusters.
- **Clustering** : silhouette modérée (~0,3), donc des groupes qui se chevauchent ; k = 3 est retenu pour l'interprétabilité. Le Fuzzy C-Means est retenu pour le profil du voyageur (appartenance à plusieurs profils, FPC > 1/c) ; le K-Medoids segmente les hôtels (représentants réels) ; le DBSCAN géographique isole les lieux éloignés (excursions) ; le K-Means GPS forme les journées.
- **Régression** : le budget journalier typique est prédit à partir du type de voyage, de la durée, des intérêts et de l'âge.
- **Limites** : profils simulés (la bonne séparation des clusters est attendue car les données sont générées avec 3 profils latents), scores des lieux et prix d'hôtels estimés, GPS approximatif. À remplacer par de vraies données (sondage ≥ 50 réponses) avant toute conclusion.'''))

nb = new_notebook(cells=C, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).parent / "01_EDA_pretraitement_clustering.ipynb"
ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
ep.preprocess(nb, {"metadata": {"path": str(Path(__file__).parent)}})
nbf.write(nb, out)
print("OK ->", out)
