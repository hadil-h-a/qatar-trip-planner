"""Constantes du projet : chemins, couleurs (identité Qatar), colonnes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "reports" / "figures"

# Identité visuelle inspirée du drapeau du Qatar (grenat + blanc)
MAROON = "#8A1538"
MAROON_DARK = "#5E0E27"
MAROON_LIGHT = "#C0587A"
ROSE = "#D9A5B5"
WHITE = "#FFFFFF"
SAND = "#F7F1EA"
INK = "#2A1A1F"
GOLD = "#B8935A"
PALETTE = [MAROON, MAROON_LIGHT, GOLD, MAROON_DARK, ROSE, "#6B6B6B", "#3B1B26", "#E8C9D2"]

INTERETS = ["score_football", "score_culture_arabe", "score_divertissement", "score_detente"]
INTERETS_LABELS = {
    "score_football": "Football",
    "score_culture_arabe": "Culture arabe",
    "score_divertissement": "Divertissement",
    "score_detente": "Détente",
}
TYPES_VOYAGE = ["seul", "famille", "amis"]
QATAR_BBOX = (24.4, 26.3, 50.7, 51.7)  # lat_min, lat_max, lon_min, lon_max
CENTRE_DOHA = (25.2870, 51.5330)       # Souq Waqif
