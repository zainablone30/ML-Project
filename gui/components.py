"""Reusable Streamlit UI components and styling (white / blue healthcare theme)."""
from __future__ import annotations
import streamlit as st

CSS = """
<style>
:root { --blue:#0b5ed7; --blue-dark:#084298; --blue-light:#e7f1ff; --text:#1b2a41; }
.stApp { background:#ffffff; }
.block-container { max-width: 1100px; padding-top: 1.2rem; }
.app-header { background:linear-gradient(90deg,#084298,#0b5ed7); color:#fff; padding:22px 28px;
  border-radius:14px; margin-bottom:18px; }
.app-header h1 { color:#fff; margin:0; font-size:1.9rem; }
.app-header p { color:#dbe9ff; margin:4px 0 0 0; }
.section-title { color:var(--blue-dark); font-weight:700; font-size:1.2rem; border-left:5px solid var(--blue);
  padding-left:10px; margin:22px 0 10px 0; }
.result-card { background:var(--blue-light); border:2px solid var(--blue); border-radius:14px;
  padding:22px; text-align:center; margin-top:10px; }
.result-card .label { color:#355; font-size:.95rem; letter-spacing:.06em; text-transform:uppercase; }
.result-card .value { color:var(--blue-dark); font-size:2.6rem; font-weight:800; line-height:1.2; }
.result-card .conf { color:#1b2a41; font-size:1.05rem; }
.prob-row { display:flex; align-items:center; margin:6px 0; font-size:.95rem; }
.prob-name { width:70px; font-weight:600; color:var(--text); }
.prob-bar { flex:1; background:#e9eef6; border-radius:8px; height:18px; overflow:hidden; margin:0 10px; }
.prob-fill { background:var(--blue); height:100%; }
.prob-fill.top { background:#084298; }
.prob-val { width:60px; text-align:right; color:var(--text); }
.disclaimer { background:#fff8e1; border-left:5px solid #f0ad00; padding:12px 16px; border-radius:8px;
  color:#5b4a00; font-size:.92rem; margin-top:18px; }
div.stButton > button:first-child { background:var(--blue); color:#fff; font-weight:700; font-size:1.1rem;
  border-radius:10px; padding:.6rem 1.2rem; border:none; width:100%; }
div.stButton > button:first-child:hover { background:var(--blue-dark); color:#fff; }
</style>
"""

EXPLANATIONS = {
    "0-35": "Severely reduced vision (0-35 ETDRS letters, roughly 6/60 Snellen or worse).",
    "36-52": "Moderately-to-severely reduced vision (36-52 ETDRS letters, approx. 6/60 to 6/30 Snellen).",
    "53-69": "Mildly-to-moderately reduced vision (53-69 ETDRS letters, approx. 6/30 to 6/12 Snellen).",
    "ge70": "Good vision (70 or more ETDRS letters, approx. 6/12 Snellen or better).",
}


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str):
    st.markdown(f'<div class="app-header"><h1>🩺 {title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def result_card(label: str, confidence: float):
    st.markdown(
        f'<div class="result-card"><div class="label">Predicted Visual Acuity Group (grouped_VA)</div>'
        f'<div class="value">{label}</div>'
        f'<div class="conf">Model confidence: <b>{confidence:.1%}</b></div></div>',
        unsafe_allow_html=True)


def probability_bars(probs: dict, top: str):
    html = ""
    for k, v in probs.items():
        cls = "prob-fill top" if k == top else "prob-fill"
        html += (f'<div class="prob-row"><div class="prob-name">{k}</div><div class="prob-bar">'
                 f'<div class="{cls}" style="width:{v*100:.1f}%"></div></div>'
                 f'<div class="prob-val">{v:.1%}</div></div>')
    st.markdown(html, unsafe_allow_html=True)


def disclaimer():
    st.markdown('<div class="disclaimer"><b>Disclaimer:</b> This application is an academic machine-'
                'learning decision-support prototype developed for a university course. It is '
                '<b>not</b> a medical device and must <b>not</b> be used for diagnosis or treatment '
                'decisions. Always consult a qualified ophthalmologist.</div>', unsafe_allow_html=True)
