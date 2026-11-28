"""Shared styling: a light, modern look. Colors live in config.py; layout/CSS lives here."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

import config

FONT = "Inter, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

# --- Plotly template ---------------------------------------------------------
_axis = dict(
    gridcolor="#EEF1F6",
    linecolor="rgba(0,0,0,0)",
    zeroline=False,
    ticks="",
    tickfont=dict(color="#64748B", size=12),
    title=dict(font=dict(color="#64748B", size=12)),
    automargin=True,
)
_layout = dict(
    font=dict(family=FONT, color="#334155", size=13),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    colorway=config.COLOR_SEQUENCE,
    xaxis=_axis,
    yaxis=_axis,
    margin=dict(l=16, r=36, t=48, b=52),
    title=dict(font=dict(size=15, color="#0F172A"), x=0.02, xanchor="left"),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.02, x=0, yanchor="bottom", title=dict(text="")),
    hoverlabel=dict(bgcolor="white", bordercolor="#E7ECF3", font=dict(family=FONT, color="#0F172A", size=12)),
    coloraxis=dict(colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(size=11, color="#64748B"))),
)
try:
    _template = go.layout.Template(layout=go.Layout(**_layout, barcornerradius=6))
except Exception:  # older Plotly without rounded bars
    _template = go.layout.Template(layout=go.Layout(**_layout))
pio.templates["dashboard"] = _template
pio.templates.default = "dashboard"

# --- CSS ---------------------------------------------------------------------
_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --primary: #4F5BD5; --ink: #0F172A; --text: #334155; --muted: #64748B;
  --line: #E7ECF3; --bg: #F6F8FB; --card: #FFFFFF;
  --shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -12px rgba(15,23,42,.10);
}

/* Base */
.stApp {
  background: radial-gradient(900px 420px at 8% -8%, #E8ECFF 0%, rgba(246,248,251,0) 70%), var(--bg);
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp button,
.stApp input, .stApp textarea, .stApp [data-baseweb="tab"], .stApp [data-testid="stMetric"] *,
.stApp [data-baseweb="select"] *, .hero, .hero div, .chip, .note {
  font-family: 'Inter', -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif;
}
.stApp, .stApp p, .stApp li { color: var(--text); }
.block-container { padding: 2.2rem 2rem 4rem; max-width: 1180px; }

/* Hide default Streamlit chrome */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }

/* Hero */
.hero {
  background: linear-gradient(135deg, #FFFFFF 0%, #EEF1FF 55%, #E4F6F2 100%);
  border: 1px solid var(--line); border-radius: 22px; padding: 2rem 2.2rem 1.7rem;
  box-shadow: var(--shadow); margin-bottom: 1.4rem;
}
.hero-eyebrow {
  color: var(--primary); font-size: .74rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase;
}
.hero-title {
  color: var(--ink); font-size: 2.15rem; font-weight: 700; letter-spacing: -0.025em; line-height: 1.15; margin: .35rem 0 .5rem;
}
.hero-sub { color: var(--muted); font-size: 1.02rem; max-width: 46rem; line-height: 1.55; }
.chips { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1.1rem; }
.chip {
  background: rgba(79,91,213,.09); color: #3A45B8; border-radius: 999px; padding: .28rem .8rem;
  font-size: .8rem; font-weight: 500;
}
.chip.warn { background: #FFF1E6; color: #B4531F; }

/* Tabs as a segmented control. Uses role attributes so it works across Streamlit versions. */
.stTabs div[data-orientation="horizontal"] { border-bottom: none !important; box-shadow: none; }
.stTabs div[role="tablist"] {
  gap: 6px; background: var(--card); border: 1px solid var(--line) !important; border-radius: 14px; padding: 5px;
  width: fit-content; max-width: 100%; box-shadow: var(--shadow) !important;
}
.stTabs [role="tab"] {
  height: 40px; padding: 0 18px; border-radius: 10px; background: transparent; color: var(--muted);
  font-weight: 500; transition: all .15s ease; display: flex; align-items: center;
}
.stTabs [role="tab"] p { color: inherit; font-size: .93rem; font-weight: 500; margin: 0; }
.stTabs [role="tab"]:hover { background: #F1F4FA; color: var(--ink); }
.stTabs [role="tab"][aria-selected="true"], .stTabs [role="tab"][aria-selected="true"]:hover {
  background: var(--primary) !important; color: #fff !important; box-shadow: 0 6px 14px -6px rgba(79,91,213,.6);
}
.stTabs [role="tab"][aria-selected="true"] p { color: #fff !important; }
/* Hide the default underline highlight/border (differs by Streamlit version) */
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"],
.stTabs [role="tab"] > div:not([data-testid="stMarkdownContainer"]) { display: none !important; }
.stTabs [role="tabpanel"] { padding-top: 1.6rem; }

/* Headings */
.stApp h2 { font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em; color: var(--ink); padding: 0 0 .4rem; }
.stApp h3 { font-size: 1.08rem; font-weight: 600; letter-spacing: -0.01em; color: #1E293B; padding-top: 1rem; }

/* Cards: charts, tables, metrics, expanders */
div[data-testid="stPlotlyChart"], div.stPlotlyChart {
  background: var(--card); border: 1px solid var(--line); border-radius: 18px; padding: .7rem .9rem;
  box-shadow: var(--shadow);
}
div[data-testid="stDataFrame"] {
  border: 1px solid var(--line); border-radius: 14px; overflow: hidden; box-shadow: var(--shadow);
}
div[data-testid="stMetric"] {
  background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.2rem;
  box-shadow: var(--shadow);
}
[data-testid="stMetricLabel"] p {
  text-transform: uppercase; letter-spacing: .06em; font-size: .72rem !important; font-weight: 600; color: var(--muted);
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
  font-size: 1.85rem; font-weight: 700; letter-spacing: -0.02em; color: var(--ink);
}
div[data-testid="stExpander"] {
  background: var(--card); border: 1px solid var(--line) !important; border-radius: 14px; box-shadow: var(--shadow);
}
div[data-testid="stAlert"] { border-radius: 14px; }

/* Inputs */
div[data-baseweb="select"] > div { border-radius: 10px; background: var(--card); border-color: var(--line); }
div[data-testid="stRadio"] label p { font-size: .92rem; }

/* Info cards */
.card {
  background: var(--card); border: 1px solid var(--line); border-radius: 18px; padding: 1.1rem 1.3rem;
  box-shadow: var(--shadow); height: 100%;
}
.card-title { color: var(--muted); font-size: .72rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; }
.card-big { color: var(--ink); font-size: 1.5rem; font-weight: 700; letter-spacing: -0.02em; margin: .25rem 0 .3rem; line-height: 1.2; }
.card-body { color: var(--text); font-size: .93rem; line-height: 1.5; }
.card-body ul { padding-left: 1.1rem; margin: .3rem 0 0; }
.tag-good { color: #0F8F7E; } .tag-bad { color: #C2410C; } .tag-mid { color: var(--muted); }

/* Callout */
.note {
  background: #EEF1FF; border: 1px solid #DCE2FF; border-left: 4px solid var(--primary);
  border-radius: 12px; padding: .8rem 1.1rem; color: #2B3A8F; font-size: .94rem; line-height: 1.5;
}
.note code { background: rgba(79,91,213,.12); color: #2B3A8F; border-radius: 6px; padding: .05rem .35rem; }
</style>
"""


def apply_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, chips: list[tuple[str, str]] | None = None) -> None:
    """Page header. chips is a list of (text, kind) where kind is '' or 'warn'."""
    chip_html = "".join(f'<span class="chip {kind}">{text}</span>' for text, kind in (chips or []))
    st.markdown(
        f'<div class="hero"><div class="hero-eyebrow">Machine learning project</div>'
        f'<div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div>'
        f'<div class="chips">{chip_html}</div></div>',
        unsafe_allow_html=True,
    )


def card(title: str, big: str = "", body: str = "") -> None:
    """A small white info card. big/body accept simple HTML."""
    big_html = f'<div class="card-big">{big}</div>' if big else ""
    body_html = f'<div class="card-body">{body}</div>' if body else ""
    st.markdown(f'<div class="card"><div class="card-title">{title}</div>{big_html}{body_html}</div>',
                unsafe_allow_html=True)


def empty_state(title: str, body: str) -> None:
    """Shown when a data file for a tab hasn't been added yet."""
    note(f"<b>{title}</b><br>{body}")


def note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)
