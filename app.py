"""Qatar Trip Planner — application Streamlit (mini-projet Data Mining, 3 DNI, 2026).
Lancer : streamlit run app.py
"""
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import davies_bouldin_score, mean_absolute_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.algos import FuzzyCMeans, dbscan_geo, haversine_km, kmeans_scan, kmedoids
from src.config import CENTRE_DOHA, GOLD, INTERETS, INTERETS_LABELS, MAROON, MAROON_DARK, MAROON_LIGHT, PALETTE, ROSE, TYPES_VOYAGE
from src.data import load_data
from src.planner import REPAS_TRANSPORT_QAR, QatarPlanner
from src.theme import card, hero, inject_css, kpi, map_fig, style_fig

st.set_page_config(page_title="Qatar Trip Planner", page_icon="🏟️", layout="wide")
inject_css()

JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]
fmt_date = lambda t: f"{JOURS[t.weekday()].capitalize()} {t.day} {MOIS[t.month - 1]}"


@st.cache_resource(show_spinner="Chargement des données et entraînement des modèles…")
def load():
    d = load_data()
    return d, QatarPlanner(d)


d, P = load()

# ====================================================================== Accueil
def page_home():
    hero("Qatar Trip Planner", "Organise ton séjour à Doha autour d'un grand tournoi de football, grâce au Data Mining.")
    c = st.columns(4)
    items = [("Lieux à Doha", len(d["lieux"])), ("Hôtels", len(d["hotels"])), ("Matchs (Coupe arabe 2025)", len(d["events"])), ("Profils voyageurs (simulés)", len(d["survey"]))]
    for col, (lab, v) in zip(c, items):
        col.markdown(kpi(lab, v), unsafe_allow_html=True)
    st.write("")
    a, b, c3 = st.columns(3)
    a.markdown(card("1 · Dis-nous qui tu es", "Le chatbot te pose quelques questions : dates, âge, type de voyage, budget et centres d'intérêt."), unsafe_allow_html=True)
    b.markdown(card("2 · Le Data Mining travaille", "<span class='badge'>Fuzzy C-Means</span><span class='badge'>K-Medoids</span><span class='badge'>K-Means GPS</span><span class='badge gold'>Régression</span><br>Profil flou, hôtels adaptés, journées regroupées par proximité."), unsafe_allow_html=True)
    c3.markdown(card("3 · Ton programme", "Un plan jour par jour : matchs à voir, lieux à visiter, hôtel conseillé et budget estimé."), unsafe_allow_html=True)
    st.subheader("Carte du projet")
    L = d["lieux"][d["lieux"]["type"] != "transport"]
    fig = map_fig([
        dict(df=L[L["type"] == "stade"], name="Stades", color=MAROON, size=15),
        dict(df=L[L["type"] != "stade"], name="Lieux à visiter", color=GOLD, size=11),
        dict(df=P.hotels, name="Hôtels", color=MAROON_LIGHT, size=9),
    ])
    st.plotly_chart(fig)
    ev = d["events"]
    g = ev.groupby([ev["date"].dt.strftime("%d/%m"), "phase"]).size().reset_index(name="matchs")
    st.plotly_chart(style_fig(px.bar(g, x="date", y="matchs", color="phase", title="Calendrier du tournoi : matchs par jour", color_discrete_sequence=PALETTE), 320))
    st.info("Démo sur le calendrier de la **Coupe arabe 2025**. Pour un autre tournoi (le Qatar accueille aussi les éditions 2029 et 2033), il suffit de remplacer `data/evenements.csv`. "
            "Les profils voyageurs sont **simulés**, les scores des lieux et la plupart des prix d'hôtels sont **estimés** : voir la page « À propos ».")


# ====================================================================== Chatbot
STEPS = ["arrivee", "duree", "age", "type", "budget", "interets", "equipe"]
QUESTIONS = {
    "arrivee": "Marhaba ! Je suis ton assistant de voyage pour Doha. Quel jour arrives-tu ? (démonstration sur le calendrier de la Coupe arabe 2025, du 1er au 18 décembre)",
    "duree": "Combien de jours restes-tu ?",
    "age": "Quel âge as-tu ?",
    "type": "Tu voyages comment ?",
    "budget": "Quel est ton budget par jour, en QAR (hébergement, matchs, activités et repas compris) ?",
    "interets": "Qu'est-ce qui te fait vibrer ? Note chaque centre d'intérêt de 0 à 10.",
    "equipe": "Tu supportes une équipe en particulier ?",
}


def ask(key):
    k = f"w_{key}"
    if key == "arrivee":
        v = st.date_input("Date d'arrivée", value=date(2025, 12, 4), min_value=date(2025, 12, 1), max_value=date(2025, 12, 18), key=k)
        return v, fmt_date(pd.Timestamp(v))
    if key == "duree":
        v = st.slider("Durée du séjour (jours)", 2, 12, 5, key=k)
        return v, f"{v} jours"
    if key == "age":
        v = st.slider("Âge", 18, 70, 28, key=k)
        return v, f"{v} ans"
    if key == "type":
        v = st.radio("Type de voyage", TYPES_VOYAGE, horizontal=True, key=k, format_func=lambda x: {"seul": "Seul(e)", "famille": "En famille", "amis": "Entre amis"}[x])
        return v, {"seul": "Seul(e)", "famille": "En famille", "amis": "Entre amis"}[v]
    if key == "budget":
        v = st.slider("Budget par jour (QAR)", 250, 2000, 800, 50, key=k)
        return v, f"{v} QAR par jour"
    if key == "interets":
        v = {c: st.slider(INTERETS_LABELS[c], 0, 10, dflt, key=f"{k}_{c}") for c, dflt in zip(INTERETS, [8, 5, 6, 4])}
        return v, " · ".join(f"{INTERETS_LABELS[c]} {x}/10" for c, x in v.items())
    teams = sorted(set(d["events"]["equipe1"]) | set(d["events"]["equipe2"]) - {""})
    teams = [t for t in teams if t]
    v = st.selectbox("Équipe supportée", ["Aucune"] + teams, key=k)
    return v, v


def reset_chat():
    for k in list(st.session_state.keys()):
        if k.startswith("w_") or k in ("step", "ans", "msgs"):
            del st.session_state[k]


def page_chat():
    hero("Chatbot de voyage", "Réponds à quelques questions : je construis ton séjour à Doha.")
    ss = st.session_state
    if "step" not in ss:
        ss.step, ss.ans, ss.msgs = 0, {}, []
    for role, txt in ss.msgs:
        with st.chat_message(role):
            st.markdown(txt)
    if ss.step < len(STEPS):
        key = STEPS[ss.step]
        with st.chat_message("assistant"):
            st.markdown(QUESTIONS[key])
            val, label = ask(key)
            if st.button("Valider", key=f"ok_{ss.step}"):
                ss.ans[key] = val
                ss.msgs += [("assistant", QUESTIONS[key]), ("user", label)]
                ss.step += 1
                st.rerun()
    else:
        with st.chat_message("assistant"):
            st.markdown("Parfait, j'ai tout ce qu'il me faut. Voici ton séjour sur mesure.")
        show_results(ss.ans)
        st.button("Recommencer", on_click=reset_chat)


def show_results(a):
    user = dict(age=a["age"], type_voyage=a["type"], duree_jours=a["duree"], budget_jour_QAR=a["budget"], **a["interets"])
    arrivee, duree, budget = pd.Timestamp(a["arrivee"]), a["duree"], a["budget"]
    prof = P.profile(user)
    matches = P.select_matches(arrivee, duree, a["interets"]["score_football"], a["equipe"])
    hotels = P.recommend_hotels(budget, matches)
    plan = P.build_itinerary(arrivee, duree, a["interets"], matches)
    best = hotels.iloc[0]
    bud = P.trip_budget(best["prix_nuit_QAR"], duree, matches, plan)

    st.subheader("Ton profil de voyageur")
    c1, c2 = st.columns([3, 2])
    with c1:
        f = px.bar(x=prof.values.round(1), y=prof.index, orientation="h", text=prof.values.round(0).astype(int).astype(str) + " %",
                   labels={"x": "Appartenance (%)", "y": ""}, title="Profil flou (Fuzzy C-Means)")
        f.update_traces(marker_color=[MAROON, MAROON_LIGHT, ROSE]).update_yaxes(autorange="reversed")
        st.plotly_chart(style_fig(f, 260))
    with c2:
        typ = P.typical_budget(user)
        st.markdown(kpi("Profil dominant", prof.index[0]), unsafe_allow_html=True)
        st.write("")
        st.markdown(kpi("Budget typique de ce profil (régression)", f"{typ:,.0f} QAR/jour".replace(",", " ")), unsafe_allow_html=True)
        st.caption(f"Ton budget : {budget} QAR/jour. Régression entraînée sur les profils simulés (R² test = {P.reg_metrics['R2']:.2f}).")

    t1, t2, t3, t4, t5 = st.tabs(["Programme", "Matchs", "Hôtels", "Budget", "Carte"])
    with t1:
        for p in plan:
            with st.expander(f"Jour {p['jour']} · {fmt_date(p['date'])}", expanded=p["jour"] == 1):
                m = p["match"]
                if m is not None:
                    st.markdown(f"**Match** : {m['affiche']} · {m['stade']} ({m['ville']}) à {m['heure_locale']}")
                for _, r in p["lieux"].iterrows():
                    dist = haversine_km(*CENTRE_DOHA, r["latitude"], r["longitude"])
                    exc = f" · *excursion, ~{dist:.0f} km de Doha*" if dist > 30 else ""
                    st.markdown(f"- **{r['nom']}** ({r['type']}) · ~{r['duree_visite_h']:g} h · ~{r['cout_estime_QAR']:.0f} QAR{exc}")
    with t2:
        if len(matches):
            show = matches[["date", "heure_locale", "affiche", "stade", "ville", "phase"]].copy()
            show["date"] = show["date"].map(fmt_date)
            show.columns = ["Date", "Heure", "Match", "Stade", "Ville", "Phase"]
            st.dataframe(show, hide_index=True)
        else:
            st.info("Aucun match retenu (intérêt pour le football faible, ou aucun match pendant ton séjour).")
    with t3:
        h = hotels.copy()
        h["prix"] = h["prix_nuit_QAR"].astype(int).astype(str) + " QAR"
        h["distance"] = h["dist_km"].round(1).astype(str) + " km"
        h["note"] = (h["score"] * 100).round(0).astype(int).astype(str) + " / 100"
        h["prix fiable ?"] = np.where(h["statut_prix"].str.startswith("reel"), "réel", "estimé")
        st.dataframe(h[["nom", "zone", "segment", "prix", "distance", "note", "prix fiable ?"]].rename(columns={"nom": "Hôtel", "zone": "Zone", "segment": "Segment (K-Medoids)", "distance": "Distance moy. aux stades"}), hide_index=True)
        st.caption("Score = 65 % adéquation prix/budget + 35 % proximité des stades de tes matchs.")
    with t4:
        parts = {k: v for k, v in bud.items() if k != "Total"}
        fig = px.bar(x=list(parts), y=list(parts.values()), text=[f"{v:,.0f}".replace(",", " ") for v in parts.values()], labels={"x": "", "y": "QAR"}, title="Répartition du budget estimé")
        fig.update_traces(marker_color=[MAROON, MAROON_LIGHT, GOLD, MAROON_DARK])
        st.plotly_chart(style_fig(fig, 340))
        k1, k2, k3 = st.columns(3)
        k1.metric("Total estimé", f"{bud['Total']:,.0f} QAR".replace(",", " "))
        k2.metric("Par jour", f"{bud['Total'] / duree:,.0f} QAR".replace(",", " "), delta=f"{bud['Total'] / duree - budget:+,.0f} vs ton budget".replace(",", " "), delta_color="inverse")
        k3.metric("Hôtel choisi", best["nom"][:28])
        st.caption(f"Hébergement : prix par nuit × {duree} (prix {'réel' if str(best['statut_prix']).startswith('reel') else 'estimé'}). Billets, activités : estimations du dataset ; repas et transport : forfait {REPAS_TRANSPORT_QAR} QAR/jour.")
    with t5:
        rows = []
        for p in plan:
            x = p["lieux"].copy(); x["jour"] = p["jour"]; rows.append(x)
        pl = pd.concat(rows)
        layers = [dict(df=pl[pl["jour"] == j], name=f"Jour {j}", color=PALETTE[(j - 1) % len(PALETTE)], size=13) for j in sorted(pl["jour"].unique())]
        if len(matches):
            st_ = P.stadiums()
            layers.append(dict(df=st_[st_["nom"].isin(matches["stade"])], name="Stades (tes matchs)", color="#000000", size=15))
        layers.append(dict(df=hotels.head(1), name="Hôtel conseillé", color="#B8935A", size=18))
        st.plotly_chart(map_fig(layers))


# ====================================================================== Explorer
def page_explorer():
    hero("Explorer les données", "Clusters de lieux, segments d'hôtels, profils de voyageurs et calendrier.")
    t1, t2, t3, t4 = st.tabs(["Lieux", "Hôtels", "Profils voyageurs", "Calendrier"])
    with t1:
        L = d["lieux"][d["lieux"]["type"] != "transport"].reset_index(drop=True)
        k = st.slider("Nombre de clusters (K-Means)", 2, 6, 4)
        X = StandardScaler().fit_transform(L[INTERETS + ["score_famille"]])
        L["cluster"] = "Groupe " + (KMeans(k, n_init=10, random_state=42).fit_predict(X) + 1).astype(str)
        P2 = PCA(2).fit_transform(X)
        L["PC1"], L["PC2"] = P2[:, 0], P2[:, 1]
        c1, c2 = st.columns(2)
        c1.plotly_chart(style_fig(px.scatter(L, x="PC1", y="PC2", color="cluster", hover_name="nom", title="Lieux dans le plan PCA", color_discrete_sequence=PALETTE, symbol="type"), 430))
        c2.plotly_chart(map_fig([dict(df=L[L["cluster"] == g], name=g, color=PALETTE[i % len(PALETTE)], size=12) for i, g in enumerate(sorted(L["cluster"].unique()))], height=430))
        st.dataframe(L.groupby("cluster")[INTERETS + ["score_famille", "cout_estime_QAR"]].mean().round(1).rename(columns=INTERETS_LABELS), )
        st.caption("Chaque groupe rassemble des lieux au « profil » d'intérêts proche (football, culture, divertissement, détente, famille).")
    with t2:
        H = P.hotels
        c1, c2 = st.columns([3, 2])
        fig = go.Figure()
        for s, col in zip(["Économique", "Haut de gamme", "Luxe"], [MAROON_LIGHT, GOLD, MAROON]):
            x = H[H["segment"] == s]
            fig.add_trace(go.Scattermap(lat=x["latitude"], lon=x["longitude"], mode="markers", name=s, text=x["nom"] + " · " + x["prix_nuit_QAR"].astype(str) + " QAR",
                                        marker=dict(size=x["prix_nuit_QAR"] / 70 + 8, color=col), hoverinfo="text"))
        fig.update_layout(map=dict(style="carto-positron", center=dict(lat=25.31, lon=51.50), zoom=8.6), margin=dict(l=0, r=0, t=0, b=0), height=430, legend=dict(orientation="h", y=1.02))
        c1.plotly_chart(fig)
        c2.dataframe(H.groupby("segment")["prix_nuit_QAR"].agg(["count", "min", "mean", "max"]).round(0).astype(int).rename(columns={"count": "hôtels", "min": "min", "mean": "moyen", "max": "max"}))
        c2.caption("Segmentation K-Medoids sur le prix (dominant) et la position. Hôtels médoïdes : " + ", ".join(H.loc[H["medoide"], "nom"].str[:22]))
        st.dataframe(H[["nom", "zone", "segment", "prix_nuit_QAR", "statut_prix"]].sort_values("prix_nuit_QAR"), hide_index=True)
    with t3:
        X = P.scaler.transform(P.X_survey)
        U = P.fcm.U_.T
        P2 = PCA(2).fit_transform(X)
        df = pd.DataFrame({"PC1": P2[:, 0], "PC2": P2[:, 1], "profil": np.array(P.profile_labels)[U.argmax(1)], "appartenance max": U.max(1).round(2)})
        c1, c2 = st.columns([3, 2])
        c1.plotly_chart(style_fig(px.scatter(df, x="PC1", y="PC2", color="profil", opacity=0.85, size=(df["appartenance max"] * 10), hover_data=["appartenance max"], title="Profils voyageurs (taille = appartenance maximale)", color_discrete_sequence=PALETTE), 430))
        m = P.X_survey.assign(profil=df["profil"]).groupby("profil")[["age", "budget_jour_QAR", "duree_jours"] + INTERETS + ["t_famille"]].mean().round(1)
        c2.dataframe(m.rename(columns=INTERETS_LABELS))
        c2.caption(f"FPC = {P.fcm.fpc_:.2f} (1/3 = aucune structure, 1 = partition nette). Données simulées.")
    with t4:
        ev = d["events"]
        eq = st.multiselect("Filtrer par équipe", sorted(set(ev["equipe1"]) | set(ev["equipe2"]) - {""}))
        e = ev[(ev["equipe1"].isin(eq)) | (ev["equipe2"].isin(eq))] if eq else ev
        c1, c2 = st.columns(2)
        c1.plotly_chart(style_fig(px.histogram(e, x="stade", color="phase", title="Matchs par stade", color_discrete_sequence=PALETTE), 340))
        c2.plotly_chart(style_fig(px.histogram(e, x="heure_h", nbins=9, title="Heures de coup d'envoi", color_discrete_sequence=[MAROON]), 340))
        s = e[["date", "heure_locale", "affiche", "stade", "ville", "phase"]].copy()
        s["date"] = s["date"].dt.strftime("%d/%m/%Y")
        st.dataframe(s.rename(columns={"affiche": "match"}), hide_index=True)


# ====================================================================== Laboratoire
def lab_matrix(name):
    if name == "Profils voyageurs":
        return P.scaler.transform(P.X_survey)
    L = d["lieux"][d["lieux"]["type"] != "transport"]
    return StandardScaler().fit_transform(L[INTERETS + ["score_famille"]])


@st.cache_data(show_spinner=False)
def fpc_curve():
    X = P.scaler.transform(P.X_survey)
    return pd.DataFrame([{"c": c, "FPC": FuzzyCMeans(c=c, seed=42).fit(X).fpc_} for c in range(2, 7)])


def page_lab():
    hero("Laboratoire de Data Mining", "Compare les algorithmes du cours sur les données du projet.")
    t1, t2, t3, t4 = st.tabs(["K-Means · K-Medoids · Hiérarchique", "Fuzzy C-Means", "DBSCAN (GPS)", "Régression"])
    with t1:
        ds = st.radio("Jeu de données", ["Profils voyageurs", "Lieux (scores)"], horizontal=True)
        X = lab_matrix("Profils voyageurs" if ds.startswith("Profils") else "Lieux")
        kmax = min(8, len(X) - 1)
        scan = pd.DataFrame(kmeans_scan(X, range(2, kmax + 1)))
        c1, c2 = st.columns(2)
        c1.plotly_chart(style_fig(px.line(scan, x="k", y="inertie", markers=True, title="Méthode du coude", color_discrete_sequence=[MAROON]), 300))
        c2.plotly_chart(style_fig(px.line(scan, x="k", y="silhouette", markers=True, title="Silhouette", color_discrete_sequence=[GOLD]), 300))
        k = st.slider("k", 2, kmax, 3)
        labs = {"K-Means": KMeans(k, n_init=10, random_state=42).fit_predict(X), "K-Medoids": kmedoids(X, k)[1],
                "Hiérarchique (Ward)": AgglomerativeClustering(k, linkage="ward").fit_predict(X)}
        tab = pd.DataFrame([{"algorithme": n, "silhouette": silhouette_score(X, l), "Davies-Bouldin": davies_bouldin_score(X, l), "tailles": str(np.bincount(l).tolist())} for n, l in labs.items()])
        st.dataframe(tab.round(3), hide_index=True)
        algo = st.selectbox("Visualiser", list(labs))
        P2 = PCA(2).fit_transform(X)
        st.plotly_chart(style_fig(px.scatter(x=P2[:, 0], y=P2[:, 1], color=(labs[algo] + 1).astype(str), labels={"x": "PC1", "y": "PC2", "color": "cluster"}, title=f"{algo} (k = {k}) dans le plan PCA", color_discrete_sequence=PALETTE), 380))
        st.caption("Silhouette élevée et Davies-Bouldin faible = clusters mieux séparés.")
    with t2:
        X = P.scaler.transform(P.X_survey)
        c1, c2 = st.columns(2)
        c = c1.slider("Nombre de clusters c", 2, 6, 3)
        m = c2.slider("Fuzzifier m", 1.2, 3.0, 2.0, 0.1)
        f = FuzzyCMeans(c=c, m=m, seed=42).fit(X)
        k1, k2, k3 = st.columns(3)
        k1.metric("FPC", f"{f.fpc_:.3f}", help="1/c = aucune structure ; 1 = partition nette")
        k2.metric("Silhouette (hard)", f"{silhouette_score(X, f.labels()):.3f}")
        k3.metric("Itérations", f.n_iter_)
        U = pd.DataFrame(f.U_.T[:30] * 100, columns=[f"cluster {i + 1}" for i in range(c)])
        fig = px.imshow(U.T, color_continuous_scale=[[0, "#ffffff"], [1, MAROON]], aspect="auto", labels=dict(x="voyageur", y="", color="%"), title="Appartenance floue des 30 premiers voyageurs")
        st.plotly_chart(style_fig(fig, 280))
        st.plotly_chart(style_fig(px.line(fpc_curve(), x="c", y="FPC", markers=True, title="FPC selon c (m = 2)", color_discrete_sequence=[MAROON]), 280))
        st.caption("Plus m est grand, plus les appartenances sont floues (m → 1 : clustering dur).")
    with t3:
        G = d["lieux"][d["lieux"]["type"] != "transport"].reset_index(drop=True)
        c1, c2 = st.columns(2)
        eps = c1.slider("eps (km)", 0.5, 30.0, 5.0, 0.5)
        ms = c2.slider("minPts", 2, 5, 2)
        lab = dbscan_geo(G["latitude"], G["longitude"], eps, ms)
        layers = [dict(df=G[lab == u], name="Isolés (bruit)" if u == -1 else f"Zone {u + 1}", color="#777777" if u == -1 else PALETTE[u % len(PALETTE)], size=13) for u in sorted(set(lab))]
        st.plotly_chart(map_fig(layers, height=440))
        st.metric("Zones trouvées / lieux isolés", f"{len(set(lab) - {-1})} / {(lab == -1).sum()}")
        if (lab == -1).any():
            st.write("Lieux isolés :", ", ".join(G.loc[lab == -1, "nom"]))
        st.caption("Les lieux isolés (bruit) deviennent des excursions dans le programme. Le programme journalier utilise ensuite un K-Means sur les coordonnées GPS.")
    with t4:
        c1, c2 = st.columns(2)
        ts = c1.slider("Part du jeu de test", 0.1, 0.5, 0.2, 0.05)
        mod = c2.radio("Modèle", ["Linéaire", "Ridge"], horizontal=True)
        Xr = P.X_survey.drop(columns=["budget_jour_QAR", "t_seul"]); y = P.X_survey["budget_jour_QAR"]
        Xtr, Xte, ytr, yte = train_test_split(Xr, y, test_size=ts, random_state=42)
        r = (LinearRegression() if mod == "Linéaire" else Ridge(alpha=1.0)).fit(Xtr, ytr)
        pred = r.predict(Xte)
        k1, k2 = st.columns(2)
        k1.metric("R² (test)", f"{r2_score(yte, pred):.3f}")
        k2.metric("MAE (QAR)", f"{mean_absolute_error(yte, pred):.0f}")
        a, b = st.columns(2)
        fig = px.scatter(x=yte, y=pred, labels={"x": "réel", "y": "prédit"}, title="Prédit vs réel", color_discrete_sequence=[MAROON])
        fig.add_shape(type="line", x0=y.min(), y0=y.min(), x1=y.max(), y1=y.max(), line=dict(color=GOLD, dash="dash"))
        a.plotly_chart(style_fig(fig, 340))
        co = pd.Series(r.coef_, index=Xr.columns).sort_values()
        b.plotly_chart(style_fig(px.bar(x=co.values, y=co.index, orientation="h", title="Coefficients (QAR par unité)", color_discrete_sequence=[MAROON]), 340))
        st.caption("Régression sur profils simulés : le budget a été généré avec une relation linéaire + bruit, donc un bon R² valide la méthode mais ne prouve rien sur le monde réel.")


# ====================================================================== À propos
def page_about():
    hero("À propos", "Méthodologie, sources et limites du projet.")
    st.markdown("""
### Pipeline
`Données (4 CSV)` → **nettoyage** → **EDA** (notebook) → **normalisation + PCA** → **Data Mining** (Fuzzy C-Means, K-Medoids, K-Means, DBSCAN, régression) → **moteur de recommandation** → **chatbot guidé**.

### Rôle de chaque algorithme
| Étape du chatbot | Algorithme | Pourquoi |
|---|---|---|
| Profil du voyageur | **Fuzzy C-Means** | un voyageur est rarement « 100 % foot » : appartenance partielle à plusieurs profils |
| Choix de l'hôtel | **K-Medoids** (prix + position) | segments avec un hôtel représentatif réel (médoïde) |
| Journées du programme | **K-Means sur GPS** | regrouper les lieux proches pour limiter les trajets |
| Lieux éloignés | **DBSCAN (haversine)** | détecter les excursions (bruit géographique) |
| Budget typique | **Régression linéaire multiple** | prédire le budget journalier d'un profil |
| Visualisation | **PCA** | projeter profils, lieux et hôtels en 2D |

### Statut des données (à citer dans le rapport)
| Fichier | Statut |
|---|---|
| `evenements.csv` | **Réel** : calendrier de la Coupe arabe 2025 (Al Jazeera, Wikipedia). Équipes des quarts/demies non renseignées. |
| `lieux_doha.csv` | Lieux réels · GPS **approximatif** (à vérifier) · scores 0-10 et coûts **estimés** |
| `hotels.csv` | Hôtels réels · **3 prix réels** (marriott.com, « à partir de ») · 18 prix **estimés** · GPS = centre de zone |
| `profils_voyageurs.csv` | **Simulé** (`src/simulate_survey.py`) : à remplacer par de vraies réponses (≥ 50) |

### Limites
- Les résultats sur les profils simulés valident la méthode, pas des comportements réels.
- Distances à vol d'oiseau (haversine), pas de temps de trajet réel.
- Forfait repas et transport fixe (150 QAR/jour) : hypothèse documentée.

### Réutiliser pour un autre tournoi
Remplacer `data/evenements.csv` (mêmes colonnes) par le calendrier officiel ; la base de lieux et d'hôtels reste valable.
""")


# ====================================================================== Navigation
st.sidebar.markdown("### Qatar Trip Planner")
st.sidebar.caption("Mini-projet Data Mining · 3 DNI · 2026")
page = st.sidebar.radio("Navigation", ["Accueil", "Chatbot", "Explorer", "Laboratoire", "À propos"], label_visibility="collapsed")
{"Accueil": page_home, "Chatbot": page_chat, "Explorer": page_explorer, "Laboratoire": page_lab, "À propos": page_about}[page]()
