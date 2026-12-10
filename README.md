# Qatar Trip Planner

Chatbot guidé qui organise un séjour à Doha autour d'un grand tournoi de football : profil flou du voyageur, hôtel conseillé, matchs à voir, programme jour par jour et budget estimé. Le travail est fait par des algorithmes de **Data Mining** vus en cours.

> Mini-projet Data Mining — 3 DNI — 2026
> Membres : _Nom Prénom_, _Nom Prénom_, _Nom Prénom_ — Classe : _3 DNI_

## Démo rapide

```bash
git clone <url-du-depot>
cd qatar-trip-planner
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501 (pages : Accueil, Chatbot, Explorer, Laboratoire, À propos).

Regénérer le notebook EDA (avec toutes les figures dans `reports/figures/`) :

```bash
python notebooks/build_notebook.py
```

Regénérer le sondage simulé : `python -m src.simulate_survey`

## Utilisation

1. Ouvrir la page **Chatbot** et répondre aux 7 questions (dates, durée, âge, type de voyage, budget par jour, centres d'intérêt de 0 à 10, équipe supportée).
2. Consulter les 5 onglets : **Programme**, **Matchs**, **Hôtels**, **Budget**, **Carte**.
3. La page **Laboratoire** permet de comparer les algorithmes (k, eps, fuzzifier m, modèle de régression) sur les données du projet.

## Captures d'écran

_À ajouter avant le rendu : Accueil, Chatbot (résultats), Explorer, Laboratoire (dossier `docs/`)._

## Algorithmes et rôle dans le projet

| Étape | Algorithme | Rôle |
|---|---|---|
| Profil du voyageur | **Fuzzy C-Means** (implémenté dans `src/algos.py`) | appartenance partielle à plusieurs profils (fan de foot, culture, famille/détente) |
| Choix de l'hôtel | **K-Medoids** (implémenté) sur prix + position | segments Économique / Haut de gamme / Luxe avec hôtel représentatif |
| Journées du programme | **K-Means** sur coordonnées GPS | regrouper les lieux proches |
| Lieux éloignés | **DBSCAN** (haversine) | excursions (bruit géographique) |
| Budget typique | **Régression linéaire multiple** | prédire le budget journalier d'un profil |
| Visualisation | **PCA** | projections 2D |
| Comparaison | Clustering hiérarchique (Ward), silhouette, Davies-Bouldin | page Laboratoire et notebook |

## Démarche Data Mining (notebook `notebooks/01_EDA_pretraitement_clustering.ipynb`)

Inspection → qualité (manquants, doublons, cohérence GPS/scores) → nettoyage → statistiques descriptives → analyse univariée → valeurs aberrantes (IQR, z-score, DBSCAN spatial) → analyse bivariée (corrélations, ANOVA) → EDA lieux/hôtels/événements → prétraitement (one-hot, StandardScaler) → PCA → clustering (K-Means, K-Medoids, Fuzzy C-Means, hiérarchique, DBSCAN) → segmentation des hôtels → régression multiple (train/test, validation croisée, Ridge).

Résultats obtenus (**sur profils simulés**) : FPC = 0,47 (1/c = 0,33) ; silhouette ≈ 0,30 pour K-Means, Ward et FCM (groupes qui se chevauchent, ce qui justifie l'approche floue) ; régression : R² test = 0,68, MAE ≈ 113 QAR, R² validation croisée 5-fold = 0,66.

## Données et statut (important)

| Fichier | Contenu | Statut |
|---|---|---|
| `data/evenements.csv` | 32 matchs de la Coupe arabe 2025 | **Réel** (calendrier Al Jazeera, Wikipedia). Équipes des quarts/demies non renseignées |
| `data/lieux_doha.csv` | 23 lieux (stades, musées, souks...) | Lieux réels ; GPS **approximatif** (±500 m) ; scores 0-10 et coûts **estimés** |
| `data/hotels.csv` | 21 hôtels | Hôtels réels ; **3 prix réels** (marriott.com, « à partir de ») ; 18 prix **estimés** ; GPS = centre de la zone |
| `data/profils_voyageurs.csv` | 150 profils | **Simulés** (`src/simulate_survey.py`) : à remplacer par de vraies réponses |

Les résultats sur les profils simulés valident la méthode, pas des comportements réels. Ne pas présenter les valeurs estimées ou simulées comme des données réelles. Détails dans `data/README_DATASETS.txt`.

## Réutiliser pour un autre tournoi

Le Qatar accueille aussi les éditions 2029 et 2033 de la Coupe arabe. Remplacer `data/evenements.csv` (mêmes colonnes) par le calendrier officiel ; la base de lieux et d'hôtels reste valable.

## Structure

```
qatar-trip-planner/
├── app.py                  application Streamlit (5 pages)
├── requirements.txt
├── .streamlit/config.toml  thème grenat et blanc (identité Qatar)
├── data/                   4 CSV + README_DATASETS.txt (+ processed/)
├── notebooks/              EDA complet (exécuté) + build_notebook.py
├── reports/figures/        16 figures de l'analyse
└── src/
    ├── config.py           chemins, couleurs, colonnes
    ├── data.py             chargement et nettoyage
    ├── algos.py            Fuzzy C-Means, K-Medoids, DBSCAN GPS, haversine
    ├── planner.py          moteur de recommandation
    ├── simulate_survey.py  générateur du sondage simulé
    └── theme.py            identité visuelle Qatar
```

## Limites

- Profils voyageurs simulés, scores et prix en grande partie estimés, GPS approximatif.
- Distances à vol d'oiseau (pas de temps de trajet réel) ; repas et transport = forfait de 150 QAR/jour.
- Billets de match : coût estimé par stade, pas de prix officiels par catégorie.

## Sources

Calendrier de la Coupe arabe 2025 (Al Jazeera, Wikipedia) ; prix d'hôtels (marriott.com) ; noms d'hôtels et de lieux (Hotels.com, Booking, Trip.com). Citer la date de consultation dans le rapport.
