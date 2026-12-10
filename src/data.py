"""Chargement et nettoyage des 4 datasets."""
import numpy as np
import pandas as pd
from .config import DATA, INTERETS, QATAR_BBOX


def load_raw() -> dict:
    """Lit les CSV tels quels (sans nettoyage) : utile pour l'EDA."""
    rd = lambda f, **k: pd.read_csv(DATA / f, encoding="utf-8-sig", **k)
    return {
        "lieux": rd("lieux_doha.csv"),
        "hotels": rd("hotels.csv"),
        "events": rd("evenements.csv"),
        "survey": rd("profils_voyageurs.csv"),
    }


def clean(raw: dict) -> dict:
    """Nettoyage : doublons, types, bornes, libellés."""
    lieux = raw["lieux"].drop_duplicates(subset="nom").copy()
    for c in INTERETS + ["score_famille", "cout_estime_QAR", "duree_visite_h", "latitude", "longitude"]:
        lieux[c] = pd.to_numeric(lieux[c], errors="coerce")
    for c in INTERETS + ["score_famille"]:
        lieux[c] = lieux[c].clip(0, 10)
    lieux["cout_estime_QAR"] = lieux["cout_estime_QAR"].fillna(0)

    hotels = raw["hotels"].drop_duplicates(subset="nom").copy()
    for c in ["prix_nuit_QAR", "latitude", "longitude"]:
        hotels[c] = pd.to_numeric(hotels[c], errors="coerce")
    hotels = hotels[hotels["prix_nuit_QAR"] > 0].reset_index(drop=True)

    ev = raw["events"].copy()
    ev["date"] = pd.to_datetime(ev["date"])
    for c in ["equipe1", "equipe2", "groupe", "remarque"]:
        ev[c] = ev[c].fillna("")
    ev["affiche"] = np.where(
        ev["equipe1"] != "", ev["equipe1"] + " - " + ev["equipe2"],
        ev["phase"] + " (" + ev["remarque"] + ")",
    )
    ev["heure_h"] = ev["heure_locale"].str[:2].astype(int)

    sv = raw["survey"].drop_duplicates().copy()
    sv["type_voyage"] = sv["type_voyage"].str.lower().str.strip()
    sv = sv[sv["type_voyage"].isin(["seul", "famille", "amis"])]
    for c in INTERETS:
        sv[c] = sv[c].clip(0, 10)
    sv = sv.reset_index(drop=True)
    return {"lieux": lieux.reset_index(drop=True), "hotels": hotels, "events": ev, "survey": sv}


def load_data() -> dict:
    return clean(load_raw())


def in_qatar(df: pd.DataFrame) -> pd.Series:
    la0, la1, lo0, lo1 = QATAR_BBOX
    return df["latitude"].between(la0, la1) & df["longitude"].between(lo0, lo1)
