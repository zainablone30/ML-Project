"""Reusable Streamlit UI components and styling (accessible professional healthcare theme)."""
from __future__ import annotations
import streamlit as st

CSS = """
<style>
/* Refreshed Medical Blue theme */
:root {
  --navy: #163A63;
  --navy-2: #1E4D7A;
  --teal: #246BCE;
  --teal-dark: #174E9B;
  --surface: #FFFFFF;
  --page: #EDF4FA;
  --text: #000000;
  --muted: #26384A;
  --border: #BDD0DF;
  --warning-bg: #FFF8E5;
}
html, body, [class*="css"] { font-family: "Segoe UI", Inter, Arial, sans-serif; }
.stApp,
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(circle at 95% 4%, rgba(36,107,206,.12), transparent 260px),
    radial-gradient(circle at 5% 92%, rgba(30,77,122,.08), transparent 300px),
    #EDF4FA !important;
  color: #000000 !important;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
.block-container { max-width: 1180px !important; padding: 1.2rem 2rem 3rem 2rem; }
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] span,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] li,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li { color: var(--text); }
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4 { color: var(--navy); }

section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #F8FBFE 0%, #EDF4FA 100%) !important;
  border-right: 1px solid #BFD1DF;
}
section[data-testid="stSidebar"] > div { padding-top: 1.4rem; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] [data-testid="stMetricLabel"],
section[data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #000000 !important; }
section[data-testid="stSidebar"] [data-testid="stMetricDelta"] { color: #CDECEB !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.16); }
section[data-testid="stSidebar"] [data-baseweb="select"] > div { background: #FFFFFF !important; }
section[data-testid="stSidebar"] [data-baseweb="select"] span { color: var(--text) !important; }

/* High-contrast text override: keep all displayed data and labels visibly black. */
[data-testid="stAppViewContainer"] *,
[data-testid="stSidebar"] * {
  text-shadow: none !important;
}
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] span,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] li,
[data-testid="stAppViewContainer"] small,
[data-testid="stAppViewContainer"] strong,
[data-testid="stAppViewContainer"] div,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"] p,
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
  color: #000000 !important;
}
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4 {
  color: #000000 !important;
}

/* The header remains dark but uses white text for strong contrast. */
.app-header h1,
.app-header p,
.app-header .header-kicker,
.app-header h1 *,
.app-header p * {
  color: #FFFFFF !important;
}

/* Make every form control and selected value black on white. */
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-baseweb="select"] > div,
[data-baseweb="select"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] svg,
[data-testid="stNumberInput"] button,
[data-testid="stNumberInput"] button svg {
  color: #000000 !important;
  -webkit-text-fill-color: #000000 !important;
  background: #FFFFFF !important;
  fill: #000000 !important;
  opacity: 1 !important;
}
[data-testid="stNumberInput"] input::placeholder,
[data-testid="stTextInput"] input::placeholder {
  color: #777777 !important;
  -webkit-text-fill-color: #777777 !important;
}

/* Use a light sidebar so black text is readable and the layout stays professional. */
section[data-testid="stSidebar"] {
  background: #F8FAFB !important;
  border-right: 1px solid #C9D6DD;
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] [data-testid="stMetricLabel"],
section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
  color: #000000 !important;
}
section[data-testid="stSidebar"] div.stButton > button {
  background: #FFFFFF !important;
  color: #000000 !important;
  border: 1px solid #AEBFC8 !important;
}

/* Keep primary action text white and all result/disclaimer text clear. */
div.stButton > button:first-child {
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
}
.result-card .label,
.result-card .value,
.result-card .conf,
.prob-name,
.prob-val,
.metric-box .metric-label,
.metric-box .metric-value,
.info-card,
.info-card strong,
.disclaimer {
  color: #000000 !important;
  -webkit-text-fill-color: #000000 !important;
}

.app-header {
  position: relative;
  overflow: hidden;
  background: linear-gradient(125deg, #102F52 0%, #1E4D7A 72%, #246BCE 100%) !important;
  color: #fff;
  padding: 28px 32px;
  border-radius: 18px;
  margin: 0 0 16px 0;
  border: 1px solid rgba(255,255,255,.12);
  box-shadow: 0 12px 28px rgba(16,47,82,.16) !important;
}
.app-header::before {
  content: "";
  position: absolute;
  width: 150px; height: 150px;
  right: 150px; bottom: -112px;
  border: 20px solid rgba(255,255,255,.055);
  border-radius: 50%;
}
.app-header::after {
  content: "";
  position: absolute;
  width: 220px; height: 220px;
  right: -75px; top: -130px;
  border: 28px solid rgba(255,255,255,.08);
  border-radius: 50%;
}
.app-header h1 { color: #fff !important; margin: 0; font-size: 2rem; line-height: 1.2; letter-spacing: -.02em; }
.app-header p { color: #E4F1F5 !important; margin: 8px 0 0 0; max-width: 780px; font-size: 1rem; line-height: 1.55; }
.header-kicker { display:inline-block; color:#BEE7E5 !important; text-transform:uppercase; letter-spacing:.12em;
  font-size:.74rem; font-weight:800; margin-bottom:7px; }

.section-title {
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--navy) !important;
  font-weight: 800;
  font-size: 1.15rem;
  margin: 14px 0 8px 0;
}
.section-title::before { content:""; width:5px; height:24px; border-radius:4px; background:var(--teal); }
[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] { color: var(--muted) !important; }
[data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(255,255,255,.78);
  border: 1px solid var(--border) !important;
  border-radius: 16px;
  padding: 16px 18px;
  box-shadow: 0 6px 18px rgba(22,58,99,.07) !important;
}

[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input,
[data-baseweb="select"] > div {
  color: var(--text) !important;
  background: #FFFFFF !important;
  border-radius: 9px !important;
}
[data-testid="stNumberInput"] input { min-height: 44px; }
[data-testid="stWidgetLabel"] p { color: var(--text) !important; font-weight: 700; }

div.stButton > button, div[data-testid="stDownloadButton"] > button {
  min-height: 48px;
  border-radius: 10px;
  border: 1px solid var(--teal);
  background: var(--teal);
  color: #FFFFFF !important;
  font-weight: 800;
  letter-spacing: .01em;
  box-shadow: 0 6px 16px rgba(36,107,206,.18) !important;
}
div.stButton > button:hover, div[data-testid="stDownloadButton"] > button:hover {
  border-color: var(--teal-dark);
  background: var(--teal-dark);
  color: #FFFFFF !important;
}
section[data-testid="stSidebar"] div.stButton > button {
  min-height: 42px;
  background: #FFFFFF !important;
  color: #000000 !important;
  border: 1px solid #AFC5D4 !important;
  box-shadow:none;
}
section[data-testid="stSidebar"] div.stButton > button:hover {
  background:#FFFFFF;
  color:var(--navy) !important;
  border-color:#FFFFFF;
}

.result-card {
  background: linear-gradient(145deg, #F3F8FD 0%, #FFFFFF 100%) !important;
  border: 1px solid #B9CDDC !important;
  border-left: 6px solid #246BCE !important;
}
.result-card .label { color: var(--muted) !important; font-size: .82rem; letter-spacing: .08em; text-transform: uppercase; font-weight:800; }
.result-card .value { color: var(--navy) !important; font-size: 3.2rem; font-weight: 850; line-height: 1.15; margin:12px 0 8px 0; }
.result-card .conf { color: var(--text) !important; font-size: 1rem; }
.confidence-track { height: 8px; background:#DDE9EB; border-radius:20px; margin:18px auto 0; max-width:280px; overflow:hidden; }
.confidence-fill { height:100%; background:var(--teal); border-radius:20px; }

.result-panel, .info-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 18px 20px;
  color: var(--text) !important;
  box-shadow: 0 6px 18px rgba(22,58,99,.07) !important;
}
.prob-row { display:flex; align-items:center; margin:9px 0; font-size:.92rem; }
.prob-name { width:72px; font-weight:750; color:var(--text) !important; }
.prob-bar { flex:1; background:#EAF0F3; border-radius:8px; height:18px; overflow:hidden; margin:0 10px; }
.prob-fill { background: #7FA0BE !important; height:100%; }
.prob-fill.top { background:var(--teal); }
.prob-val { width:58px; text-align:right; color:var(--text) !important; font-variant-numeric:tabular-nums; }

.metric-strip { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:14px 0 18px 0; }
.metric-box { background:#fff; border:1px solid var(--border); border-radius:12px; padding:12px 14px; box-shadow:0 4px 14px rgba(18,59,93,.04); }
.metric-box .metric-label { color:var(--muted) !important; font-size:.76rem; text-transform:uppercase; letter-spacing:.06em; font-weight:800; }
.metric-box .metric-value { color:var(--navy) !important; font-size:1.35rem; font-weight:850; margin-top:3px; }

.disclaimer { background: #FFF8E5 !important; border: 1px solid #E8CB88 !important; border-left: 5px solid #D49A24 !important;
  padding:14px 16px; border-radius:12px; color:#65502E !important; font-size:.88rem; line-height:1.45; margin-top:24px; }
[data-testid="stAlert"] { border-radius:10px; color:var(--text) !important; }
[data-testid="stTable"] { border-radius:10px; overflow:hidden; color:var(--text) !important; }
[data-testid="stTable"] td, [data-testid="stTable"] th { padding:.55rem .75rem; }

@media (max-width: 700px) {
  .block-container { padding: 1rem .8rem 2rem .8rem; }
  .app-header { padding:22px 20px; }
  .app-header h1 { font-size:1.55rem; }
  .metric-strip { grid-template-columns:1fr 1fr; }
}
</style>
"""

EXPLANATIONS = {
    "0-35": "Severely reduced vision (0-35 ETDRS letters, roughly 6/60 Snellen or worse).",
    "36-52": "Moderately-to-severely reduced vision (36-52 ETDRS letters, approximately 6/60 to 6/30 Snellen).",
    "53-69": "Mildly-to-moderately reduced vision (53-69 ETDRS letters, approximately 6/30 to 6/12 Snellen).",
    "ge70": "Good vision (70 or more ETDRS letters, approximately 6/12 Snellen or better).",
}


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str):
    st.markdown(f'<div class="app-header"><div class="header-kicker">Clinical decision-support tool</div>'
                f'<h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def metric_strip(items: list[tuple[str, str]]):
    boxes = "".join(f'<div class="metric-box"><div class="metric-label">{label}</div>'
                    f'<div class="metric-value">{value}</div></div>' for label, value in items)
    st.markdown(f'<div class="metric-strip">{boxes}</div>', unsafe_allow_html=True)


def result_card(label: str, confidence: float):
    st.markdown(
        f'<div class="result-card"><div class="label">Predicted Visual Acuity Group</div>'
        f'<div class="value">{label}</div>'
        f'<div class="conf">Model confidence <b>{confidence:.1%}</b></div>'
        f'<div class="confidence-track"><div class="confidence-fill" style="width:{confidence*100:.1f}%"></div></div></div>',
        unsafe_allow_html=True)


def probability_bars(probs: dict, top: str):
    html = '<div class="result-panel"><b style="color:#123B5D">Class probability overview</b>'
    for k, v in probs.items():
        cls = "prob-fill top" if k == top else "prob-fill"
        html += (f'<div class="prob-row"><div class="prob-name">{k}</div><div class="prob-bar">'
                 f'<div class="{cls}" style="width:{v*100:.1f}%"></div></div>'
                 f'<div class="prob-val">{v:.1%}</div></div>')
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def disclaimer():
    st.markdown('<div class="disclaimer"><b>Responsible use:</b> This application is an academic '
                'machine-learning decision-support prototype. It is <b>not</b> a medical device and must '
                '<b>not</b> be used for diagnosis or treatment decisions. Always consult a qualified '
                'ophthalmologist.</div>', unsafe_allow_html=True)
