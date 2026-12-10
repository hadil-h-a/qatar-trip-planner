"""Identité visuelle Qatar : grenat (#8A1538) + blanc, bord dentelé du drapeau, motif géométrique."""
from urllib.parse import quote

import plotly.graph_objects as go
import streamlit as st

from .config import GOLD, INK, MAROON, MAROON_DARK, PALETTE, SAND

_STAR = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64'><g fill='none' stroke='white' "
    "stroke-opacity='0.13' stroke-width='1.2'><rect x='16' y='16' width='32' height='32'/>"
    "<rect x='16' y='16' width='32' height='32' transform='rotate(45 32 32)'/></g></svg>"
)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap');
html, body, [class*="css"], .stMarkdown {{ font-family: 'Cairo','Segoe UI',Tahoma,sans-serif; }}
section[data-testid="stSidebar"] {{ background: linear-gradient(180deg,{MAROON} 0%,{MAROON_DARK} 100%); }}
section[data-testid="stSidebar"] * {{ color:#fff !important; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{ padding:.35rem .2rem; }}
.hero {{ background:{MAROON}; background-image:url("data:image/svg+xml,{quote(_STAR)}"),linear-gradient(135deg,{MAROON} 0%,{MAROON_DARK} 100%);
  color:#fff; padding:2rem 2rem 1.4rem; border-radius:14px 14px 0 0; }}
.hero h1 {{ color:#fff; margin:.1rem 0 .3rem; font-weight:700; font-size:2.1rem; }}
.hero p {{ color:#f3dfe5; margin:0; font-size:1.05rem; }}
.hero .ar {{ direction:rtl; font-size:1.35rem; color:#fff; opacity:.9; }}
.hero-wrap {{ margin-bottom:1.2rem; }}
.kpi {{ background:{SAND}; border-left:5px solid {MAROON}; padding:.7rem 1rem; border-radius:8px; }}
.kpi b {{ display:block; font-size:1.7rem; color:{MAROON}; line-height:1.1; }}
.kpi span {{ color:{INK}; font-size:.9rem; }}
.card {{ background:#fff; border:1px solid #ead9df; border-top:4px solid {MAROON}; border-radius:10px; padding:1rem 1.1rem; height:100%; }}
.card h4 {{ color:{MAROON}; margin:.1rem 0 .4rem; }}
.badge {{ display:inline-block; background:{MAROON}; color:#fff; border-radius:999px; padding:.15rem .7rem; font-size:.8rem; margin-right:.3rem; }}
.badge.gold {{ background:{GOLD}; }}
.badge.sand {{ background:{SAND}; color:{MAROON}; border:1px solid {MAROON}; }}
h2, h3 {{ color:{MAROON}; }}
.stButton > button {{ background:{MAROON}; color:#fff; border:0; border-radius:8px; font-weight:600; }}
.stButton > button:hover {{ background:{MAROON_DARK}; color:#fff; }}
div[data-baseweb="tab-list"] button[aria-selected="true"] {{ color:{MAROON}; border-bottom:3px solid {MAROON}; }}
[data-testid="stChatMessage"] {{ border-radius:12px; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def serrated_edge(n: int = 40, h: int = 18, color: str = MAROON) -> str:
    """Bande dentelée (clin d'œil au bord du drapeau)."""
    w = 900 / n
    pts = ["0,0", "900,0"]
    for i in range(n):
        pts += [f"{900 - (i + 0.5) * w:.1f},{h}", f"{900 - (i + 1) * w:.1f},0"]
    return (f'<svg viewBox="0 0 900 {h}" preserveAspectRatio="none" width="100%" height="{h}" '
            f'style="display:block"><polygon points="{" ".join(pts)}" fill="{color}"/></svg>')


def hero(title: str, subtitle: str, arabic: str = "رحلة قطر"):
    st.markdown(
        f'<div class="hero-wrap"><div class="hero"><div class="ar">{arabic}</div><h1>{title}</h1><p>{subtitle}</p></div>'
        f"{serrated_edge()}</div>",
        unsafe_allow_html=True,
    )


def kpi(label: str, value) -> str:
    return f'<div class="kpi"><b>{value}</b><span>{label}</span></div>'


def card(title: str, body: str) -> str:
    return f'<div class="card"><h4>{title}</h4>{body}</div>'


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        font=dict(family="Cairo, Segoe UI, sans-serif", color=INK),
        colorway=PALETTE, plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=10, r=10, t=45, b=10), height=height,
        title=dict(font=dict(color=MAROON, size=16)),
    )
    fig.update_xaxes(gridcolor="#eee"); fig.update_yaxes(gridcolor="#eee")
    return fig


def map_fig(layers: list, zoom: float = 8.6, center=(25.30, 51.50), height: int = 480) -> go.Figure:
    """layers : liste de dicts {df, name, color, size, text}"""
    fig = go.Figure()
    for L in layers:
        d = L["df"]
        fig.add_trace(go.Scattermap(
            lat=d["latitude"], lon=d["longitude"], mode="markers", name=L["name"], text=L.get("text", d.get("nom")),
            marker=dict(size=L.get("size", 11), color=L.get("color", MAROON)), hoverinfo="text",
        ))
    fig.update_layout(map=dict(style="carto-positron", center=dict(lat=center[0], lon=center[1]), zoom=zoom),
                      margin=dict(l=0, r=0, t=0, b=0), height=height, legend=dict(orientation="h", y=1.02, bgcolor="rgba(255,255,255,.85)"))
    return fig
