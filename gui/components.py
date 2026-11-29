"""Reusable GUI pieces: constants, HTML blocks and charts.

Colours and widget styling come from .streamlit/config.toml.  The CSS below only styles
our own elements (``va-*`` classes and keyed containers); it never overrides widgets globally.
"""
from __future__ import annotations
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from src.config import CLASS_ORDER

BLUE = "#1C5CAB"
BLUE_SOFT = "#9EC5F4"
INK = "#172536"
MUTED = "#5B6B7F"

CLASS_LABEL = {"0-35": "0–35", "36-52": "36–52", "53-69": "53–69", "ge70": "70+"}
CLASS_NAME = {"0-35": "Severely reduced", "36-52": "Moderately reduced",
              "53-69": "Mildly reduced", "ge70": "Good"}
EXPLANATIONS = {
    "0-35": "Severely reduced vision: 35 ETDRS letters or fewer (about 6/60 Snellen or worse).",
    "36-52": "Moderately reduced vision: 36 to 52 ETDRS letters (about 6/60 to 6/30 Snellen).",
    "53-69": "Mildly reduced vision: 53 to 69 ETDRS letters (about 6/24 to 6/15 Snellen).",
    "ge70": "Good vision: 70 or more ETDRS letters (about 6/12 Snellen or better).",
}

CSS = f"""
<style>
.block-container {{ max-width: 1240px; padding-top: 2.2rem; padding-bottom: 3rem; }}

.va-header {{ background: linear-gradient(120deg, #0D366B 0%, {BLUE} 100%); border-radius: 16px;
  padding: 22px 28px; margin-bottom: 8px; display: flex; justify-content: space-between;
  align-items: center; gap: 20px; flex-wrap: wrap; }}
.va-header h1 {{ color: #fff; font-size: 1.65rem; margin: 0; padding: 0; line-height: 1.25; }}
.va-header p {{ color: #DCE9F8; margin: 6px 0 0 0; font-size: .95rem; }}
.va-badge {{ color: #fff; border: 1px solid rgba(255,255,255,.45); border-radius: 999px;
  padding: 5px 14px; font-size: .8rem; white-space: nowrap; }}

[class*="st-key-card_"] {{ background: #fff; }}

.va-title {{ font-weight: 700; font-size: 1.02rem; color: {INK}; margin: 0; }}
.va-sub {{ color: {MUTED}; font-size: .85rem; margin: 2px 0 0 0; }}

.va-result {{ text-align: center; padding: 6px 0 2px 0; }}
.va-result .kicker {{ color: {MUTED}; font-size: .75rem; letter-spacing: .09em;
  text-transform: uppercase; font-weight: 700; }}
.va-result .value {{ color: {BLUE}; font-size: 3.6rem; font-weight: 800; line-height: 1.1; }}
.va-result .name {{ color: {INK}; font-size: 1.05rem; font-weight: 600; }}
.va-result .desc {{ color: {MUTED}; font-size: .88rem; margin-top: 4px; }}

.va-scale {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 2px; margin: 8px 0 2px 0; }}
.va-scale div {{ background: #E8EDF3; color: {MUTED}; text-align: center; padding: 8px 2px;
  font-size: .85rem; font-weight: 600; }}
.va-scale div:first-child {{ border-radius: 8px 0 0 8px; }}
.va-scale div:last-child {{ border-radius: 0 8px 8px 0; }}
.va-scale div.on {{ background: {BLUE}; color: #fff; }}
.va-ends {{ display: flex; justify-content: space-between; color: {MUTED}; font-size: .75rem; }}

.va-row {{ display: grid; grid-template-columns: 52px 1fr 56px; align-items: center; gap: 10px;
  margin: 7px 0; font-size: .9rem; color: {INK}; }}
.va-track {{ background: #EEF2F7; border-radius: 4px; height: 14px; overflow: hidden; }}
.va-fill {{ background: {BLUE_SOFT}; height: 100%; border-radius: 0 4px 4px 0; }}
.va-row.top {{ font-weight: 700; }}
.va-row.top .va-fill {{ background: {BLUE}; }}
.va-row span:last-child {{ text-align: right; font-variant-numeric: tabular-nums; }}

.va-empty {{ text-align: center; padding: 44px 12px; color: {MUTED}; }}
.va-empty .icon {{ font-size: 2.6rem; }}

.va-disclaimer {{ background: #FFF7E3; border: 1px solid #EBCB85; border-radius: 12px;
  color: #5A4415; font-size: .85rem; padding: 12px 16px; margin-top: 18px; }}

@media (min-width: 900px) and (min-height: 960px) {{
  .st-key-card_result {{ position: sticky; top: 3.5rem; }}
}}
</style>
"""


def inject_css():
    st.html(CSS)


def header(title: str, subtitle: str, badge: str):
    st.html(f'<div class="va-header"><div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>'
            f'<span class="va-badge">{escape(badge)}</span></div>')


def card_title(title: str, subtitle: str = ""):
    sub = f'<p class="va-sub">{escape(subtitle)}</p>' if subtitle else ""
    st.html(f'<p class="va-title">{escape(title)}</p>{sub}')


def empty_result():
    st.html('<div class="va-empty"><div class="icon">👁️</div>'
            '<p><b>No prediction yet</b></p>'
            '<p>Enter the patient and retinal values, then press '
            '<b>Predict Visual Acuity Group</b>.</p></div>')


def result_headline(label: str):
    st.html(f'<div class="va-result"><div class="kicker">Predicted Visual Acuity Group</div>'
            f'<div class="value">{CLASS_LABEL[label]}</div>'
            f'<div class="name">{CLASS_NAME[label]} vision</div>'
            f'<div class="desc">{escape(EXPLANATIONS[label].split(": ", 1)[1])}</div></div>')


def acuity_scale(label: str):
    cells = "".join(f'<div class="{"on" if c == label else ""}">{CLASS_LABEL[c]}</div>'
                    for c in CLASS_ORDER)
    st.html(f'<div class="va-scale">{cells}</div>'
            '<div class="va-ends"><span>Worse vision</span><span>Better vision</span></div>')


def probability_bars(probs: dict, top: str):
    rows = "".join(
        f'<div class="va-row{" top" if k == top else ""}"><span>{CLASS_LABEL[k]}</span>'
        f'<div class="va-track"><div class="va-fill" style="width:{v * 100:.1f}%"></div></div>'
        f'<span>{v:.1%}</span></div>' for k, v in probs.items())
    st.html(rows)


def disclaimer():
    st.html('<div class="va-disclaimer"><b>Responsible use:</b> an academic machine-learning '
            'prototype. It is <b>not</b> a medical device and must <b>not</b> be used for '
            'diagnosis or treatment decisions. Consult a qualified ophthalmologist.</div>')


def cv_chart(summary: pd.DataFrame, selected: str):
    """Mean cross-validated macro-F1 per model with +/- 1 standard deviation."""
    d = summary.reset_index()
    d["low"] = d["f1_macro"] - d["f1_macro_std"]
    d["high"] = d["f1_macro"] + d["f1_macro_std"]
    order = d.sort_values("f1_macro", ascending=False)["model"].tolist()
    base = alt.Chart(d).encode(y=alt.Y("model:N", sort=order, title=None,
                                       axis=alt.Axis(labelLimit=220)))
    tips = [alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("f1_macro:Q", title="Mean macro-F1", format=".4f"),
            alt.Tooltip("f1_macro_std:Q", title="Std. dev.", format=".4f")]
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=alt.X("f1_macro:Q", title="Macro F1-score (mean ± 1 std. dev.)",
                scale=alt.Scale(domain=[0, float(d["high"].max()) * 1.15])),
        color=alt.condition(alt.datum.model == selected, alt.value(BLUE), alt.value(BLUE_SOFT)),
        tooltip=tips)
    whiskers = base.mark_rule(color=INK, strokeWidth=2).encode(x="low:Q", x2="high:Q", tooltip=tips)
    text = base.mark_text(align="left", dx=6, color=INK).encode(
        x="high:Q", text=alt.Text("f1_macro:Q", format=".3f"))
    return (bars + whiskers + text).properties(height=34 * len(d), background="#FFFFFF")


def confusion_chart(matrix: pd.DataFrame):
    """Row-normalised confusion matrix from long-format counts (true, predicted, count)."""
    d = matrix.copy()
    d["share"] = d["count"] / d.groupby("true")["count"].transform("sum")
    d["True group"] = d["true"].map(CLASS_LABEL)
    d["Predicted group"] = d["predicted"].map(CLASS_LABEL)
    order = [CLASS_LABEL[c] for c in CLASS_ORDER]
    base = alt.Chart(d).encode(
        x=alt.X("Predicted group:N", sort=order, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("True group:N", sort=order),
        tooltip=["True group", "Predicted group", alt.Tooltip("count:Q", title="Visits", format=","),
                 alt.Tooltip("share:Q", title="Share of true group", format=".1%")])
    cells = base.mark_rect(stroke="#fff", strokeWidth=2, opacity=1).encode(
        color=alt.Color("share:Q", legend=None,
                        scale=alt.Scale(domain=[0, 0.5, 1],
                                        range=["#F0F6FD", "#3987E5", "#0D366B"])))
    text = base.mark_text(fontSize=14).encode(
        text=alt.Text("share:Q", format=".0%"),
        color=alt.condition(alt.datum.share > 0.4, alt.value("#fff"), alt.value(INK)))
    return (cells + text).properties(height=330, background="#FFFFFF")
