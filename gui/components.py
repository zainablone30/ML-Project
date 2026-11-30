"""Reusable GUI pieces: constants, HTML blocks and charts (design: design/index.html).

Theme colours come from .streamlit/config.toml.  The CSS below styles our own elements
(``va-*`` classes and keyed containers) and adjusts a few Streamlit widgets to match.
"""
from __future__ import annotations
from base64 import b64encode
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from src.config import CLASS_ORDER

NAVY = "#071A2B"
TEAL = "#176E66"
TEAL_SOFT = "#97B8B0"
INK = "#173344"
MUTED = "#5C7079"
CARD = "#FFFEFA"
FONT = "Inter, ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif"

CLASS_LABEL = {"0-35": "0–35", "36-52": "36–52", "53-69": "53–69", "ge70": "70+"}
CLASS_NAME = {"0-35": "Severely reduced", "36-52": "Moderately reduced",
              "53-69": "Mildly reduced", "ge70": "Good"}
CLASS_SHORT = {"0-35": "Severe", "36-52": "Moderate", "53-69": "Mild", "ge70": "Good"}
SNELLEN = {"0-35": "6/60 or worse", "36-52": "6/60 to 6/30",
           "53-69": "6/24 to 6/15", "ge70": "6/12 or better"}

CSS = """
<style>
/* ---------- page ---------- */
.stApp { background: radial-gradient(ellipse at 86% 6%, #E5EEE4 0, transparent 28%), #F3F2EC; }
[data-testid="stMainBlockContainer"] { max-width: 1280px; padding: 3.4rem 30px 38px; }
[data-testid="stHeader"] { background: transparent; }

/* ---------- header ---------- */
.va-header { position: relative; overflow: hidden; color: #fff; border-radius: 26px;
  padding: 28px 34px 24px; box-shadow: 0 20px 48px rgba(7,35,43,.15);
  background: linear-gradient(118deg, #0A2232 0%, #103E45 70%, #13574F 100%); }
.va-header::after { content: ""; position: absolute; width: 340px; height: 220px; right: 40px;
  top: -95px; border: 1px solid #C6F1C633; border-radius: 50%; pointer-events: none;
  box-shadow: 0 0 0 22px #C6F1C60B, 0 0 0 48px #C6F1C60A, 0 0 0 76px #C6F1C609; }
.va-brand { display: flex; align-items: center; gap: 12px; margin-bottom: 23px; }
.va-brand-icon { width: 36px; height: 36px; border-radius: 12px; background: #FFFFFF15;
  display: grid; place-items: center; }
.va-eyebrow { font-size: 11px; letter-spacing: .15em; text-transform: uppercase; font-weight: 750;
  color: #91CEC0; }
.va-headline { display: flex; align-items: flex-start; justify-content: space-between; gap: 20px;
  position: relative; z-index: 1; }
.va-header h1 { color: #fff; font-size: clamp(26px, 3vw, 36px); font-weight: 750; margin: 0 0 8px;
  padding: 0; letter-spacing: -.04em; line-height: 1.08; }
.va-header p { margin: 0; color: #C2D4DD; font-size: 15px; }
.va-badge { border: 1px solid #8CE3C455; color: #D9F6EB; background: #FFFFFF0A;
  border-radius: 999px; padding: 7px 12px; font-size: 11px; white-space: nowrap; font-weight: 700; }

/* ---------- tabs ---------- */
[data-testid="stTabs"] [role="tablist"] { gap: 5px; border-bottom: 1px solid #D8E0D9;
  margin-bottom: 8px; }
[data-testid="stTabs"] [role="tab"] { padding: 11px 16px 13px; border-radius: 10px 10px 0 0;
  color: #5C7079; height: auto; }
[data-testid="stTabs"] [role="tab"] p { font-size: 15px; font-weight: 700; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { color: #176E66; }

/* ---------- cards ---------- */
[class*="st-key-card_"] { background: #FFFEFA; border-radius: 18px !important; padding: 22px;
  box-shadow: 0 8px 24px rgba(25,54,53,.045); }
.st-key-card_result { border-top: 4px solid #D9EF77 !important;
  box-shadow: 0 12px 34px rgba(18,77,69,.09); }
.va-card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 14px; }
.va-title { font-weight: 750; font-size: 19px; color: #173344; margin: 0; letter-spacing: -.035em;
  line-height: 1.3; }
.va-title .step { color: #237D70; margin-right: 6px; }
.va-sub { color: #5C7079; font-size: 13px; margin: 2px 0 0; }
.va-aside { color: #5C7079; font-size: 13px; white-space: nowrap; }
.va-pill { background: #E8F2C8; color: #3F5611; border-radius: 10px; padding: 7px 10px;
  font-size: 13px; font-weight: 800; white-space: nowrap; }
.va-rule { height: 1px; background: #DFE4DC; margin: 4px 0; }
.va-subhead { font-size: 11px; text-transform: uppercase; letter-spacing: .1em; font-weight: 800;
  color: #38756D; margin: 0; }

/* ---------- widgets ---------- */
[data-testid="stWidgetLabel"] p { font-weight: 700; font-size: 13px; }
[data-testid="stSelectbox"] [role="group"] { background: #FFFEFA; }
[data-testid="stNumberInputContainer"], [data-testid="stNumberInputContainer"] input,
[data-testid="stNumberInputContainer"] button { background-color: #FFFEFA; }
[data-testid="stNumberInputContainer"] input { font-variant-numeric: tabular-nums; }
[data-testid="stNumberInputContainer"] button:hover:enabled { background-color: #176E66; }
[data-testid="stButtonGroup"] button { background: #F7F9F8; }
[data-testid="stButtonGroup"] button p { font-size: 13px; font-weight: 650; white-space: nowrap; }
[data-testid="stButtonGroup"] button[data-selected="true"] { background: #071A2B !important;
  border-color: #071A2B !important; color: #fff !important; }
[data-testid="stButtonGroup"] button[data-selected="true"] p { color: #fff !important; }
[data-testid="stBaseButton-secondary"] { background: #FFFEFA; }
.stButton button, .stDownloadButton button { min-height: 42px; }
.stButton button p, .stDownloadButton button p { font-size: 13px; font-weight: 750; }
.st-key-download_result button:enabled, .st-key-download_predictions button:enabled {
  background: #071A2B; border-color: #071A2B; color: #fff; }
.st-key-card_result [data-testid="stAlertContainer"] p { font-size: 13px; }
.st-key-card_inputs [data-testid="stElementContainer"]:has([data-testid="stCaptionContainer"]) {
  margin-top: -10px; }
.st-key-card_upload [data-testid="stFileUploaderDropzone"] { background: transparent; border: 0;
  justify-content: center; align-items: center; }
.st-key-card_upload [data-testid="stFileUploaderDropzone"] > span { width: auto; }
.st-key-card_upload [data-testid="stFileUploaderDropzoneInstructions"] { flex: 0 0 auto; }

/* ---------- result ---------- */
.va-empty-art { height: 125px; border-radius: 14px; display: grid; place-items: center;
  margin-bottom: 15px; overflow: hidden;
  background: radial-gradient(circle at center, #FFFEFA 0, #EFF7ED 66%, #E9F1EC 100%); }
.va-empty-art img { width: 240px; max-width: 100%; }
.va-result-top { display: flex; justify-content: space-between; gap: 10px;
  align-items: flex-start; }
.va-label { font-size: 11px; text-transform: uppercase; letter-spacing: .12em; font-weight: 800;
  color: #5C7079; }
.va-result-name { font-size: 28px; line-height: 1.1; letter-spacing: -.04em; font-weight: 750;
  color: #123C40; margin: 4px 0 6px; }
.va-scale { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin: 18px 0 7px; }
.va-scale div { height: 10px; background: #E1E8E5; border-radius: 10px; }
.va-scale div.on { background: #D9EF77; box-shadow: inset 0 0 0 1px #B7D14D; }
.va-ends { display: flex; justify-content: space-between; font-size: 11px; color: #5C7079; }
.va-prob-title { font-size: 13px; font-weight: 800; margin: 0 0 10px; }
.va-row { display: grid; grid-template-columns: 118px 1fr 44px; align-items: center; gap: 8px;
  margin: 9px 0; font-size: 12px; }
.va-track { height: 8px; border-radius: 8px; background: #EDF1EF; overflow: hidden; }
.va-fill { height: 100%; border-radius: 8px; background: #95AAA6; }
.va-row.top { font-weight: 800; }
.va-row.top .va-fill { background: #176E66; }
.va-row span:last-child { text-align: right; font-variant-numeric: tabular-nums; }

/* ---------- sections, tiles, notes ---------- */
.va-section .va-eyebrow { color: #176E66; }
.va-section h2 { margin: 8px 0 3px; padding: 0; font-size: 26px; font-weight: 750;
  letter-spacing: -.04em; line-height: 1.2; color: #173344; }
.va-section p { margin: 0; color: #5C7079; font-size: 13px; }
.va-metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.va-metrics.three { grid-template-columns: repeat(3, 1fr); }
.va-metric { border: 1px solid #DFE4DC; border-radius: 18px; padding: 17px;
  background: linear-gradient(145deg, #FFFEFA, #F9FAF5);
  box-shadow: 0 5px 17px rgba(25,54,53,.04); min-width: 0; }
.va-metric .k { color: #5C7079; font-size: 11px; font-weight: 750; letter-spacing: .06em;
  text-transform: uppercase; }
.va-metric .v { font-size: 28px; font-weight: 800; letter-spacing: -.04em; margin-top: 3px;
  color: #123C40; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.va-metric .d { font-size: 11px; color: #176E66; font-weight: 700; }
.va-alert { border-left: 4px solid #D28B31; background: #FFF3DF; padding: 13px 15px;
  border-radius: 0 11px 11px 0; color: #66400F; font-size: 13px; }

/* ---------- tables ---------- */
.va-table-wrap { overflow: auto; max-height: 460px; }
table.va-table { border-collapse: collapse; width: 100%; font-size: 12px; margin: 0; }
.va-table th, .va-table td { text-align: left; padding: 9px 8px; white-space: nowrap;
  border: 0; border-bottom: 1px solid #EDF1EF; }
.va-table th { color: #5C7079; font-weight: 800; border-bottom-color: #DFE4DC;
  position: sticky; top: 0; background: #FFFEFA; }
.va-table tr.selected td { background: #EAF6F1; color: #104B47; font-weight: 750; }
.va-table tr.empty td { color: #6F807B; white-space: normal; }

/* ---------- confusion matrix ---------- */
table.va-matrix { width: 100%; table-layout: fixed; border-collapse: separate;
  border-spacing: 4px; margin: 0; font-size: 12px; }
.va-matrix th, .va-matrix td { height: 40px; padding: 2px; text-align: center; border: 0;
  border-radius: 5px; overflow-wrap: anywhere; }
.va-matrix th { color: #5C7079; font-weight: 750; font-size: 11px; }
.va-matrix td.heat1 { background: #E6F4EF; }
.va-matrix td.heat2 { background: #ACD9CA; }
.va-matrix td.heat3 { background: #3F8F7D; color: #fff; }
.va-matrix td.heat4 { background: #11685F; color: #fff; font-weight: 800; }

/* ---------- upload, about, disclaimer ---------- */
.va-upload-head { text-align: center; }
.va-upload-head strong { display: block; margin: 8px 0 4px; }
.va-upload-head span { color: #5C7079; font-size: 13px; }
.st-key-card_upload { border-style: dashed !important; border-color: #AABDB6 !important;
  background: #F9FBFA; }
.va-about p, .va-about li { color: #425967; font-size: 15px; }
.va-about h3 { font-size: 15px; font-weight: 750; padding: 0; margin: 0 0 6px; }
.va-about ul { padding-left: 19px; line-height: 1.7; margin: 0; }
.va-about li { font-size: 13px; margin: 0 0 4px; }
.va-disclaimer { margin-top: 12px; background: #E9EEE7; border: 1px solid #D9E2D8;
  border-radius: 18px; padding: 15px 18px; display: flex; gap: 11px; align-items: flex-start;
  color: #344C59; font-size: 13px; }
.va-disclaimer strong { color: #071A2B; }
.va-disclaimer img { flex: none; margin-top: 1px; }
.va-footer { margin: 10px 2px 0; text-align: right; color: #6F807B; font-size: 11px; }

/* ---------- responsive ---------- */
@media (min-width: 901px) and (min-height: 960px) {
  .st-key-card_result { position: sticky; top: 3.8rem; }
}
@media (max-width: 900px) {
  .va-metrics { grid-template-columns: repeat(2, 1fr); }
  [class*="st-key-stack_"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"]
    { flex-wrap: wrap; }
  [class*="st-key-stack_"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"]
    > [data-testid="stColumn"] { min-width: 100%; }
}
@media (max-width: 580px) {
  [data-testid="stMainBlockContainer"] { padding: 3.4rem 13px 24px; }
  .va-header { padding: 22px 20px; }
  .va-headline { display: block; }
  .va-badge { display: inline-block; margin-top: 14px; }
  [data-testid="stTabs"] [role="tab"] { padding: 10px 8px; }
  [data-testid="stTabs"] [role="tab"] p { font-size: 13px; }
  [class*="st-key-card_"] { padding: 17px; }
  .va-metrics { gap: 8px; }
  .va-metric { padding: 13px; }
  .va-metric .v { font-size: 24px; }
  .va-result-name { font-size: 25px; }
  .va-aside { white-space: normal; text-align: right; }
}
</style>
"""

_EYE_ICON = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" '
    'fill="none"><path d="M2.5 12s3.3-6.1 9.5-6.1 9.5 6.1 9.5 6.1-3.3 6.1-9.5 6.1S2.5 12 2.5 12Z" '
    'stroke="#b4f0dd" stroke-width="1.5"/><circle cx="12" cy="12" r="3.4" stroke="#d4f36a" '
    'stroke-width="1.5"/><circle cx="12" cy="12" r="1" fill="#d4f36a"/></svg>')
_EMPTY_ART = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="260" height="130" viewBox="0 0 260 130" '
    'fill="none"><path d="M20 65c25-35 60-49 110-49s85 14 110 49c-25 35-60 49-110 49S45 100 20 65Z" '
    'stroke="#95b9ad" stroke-width="2"/><circle cx="130" cy="65" r="28" stroke="#1c8277" '
    'stroke-width="2"/><circle cx="130" cy="65" r="14" fill="#d4f36a" stroke="#1c8277" '
    'stroke-width="2"/><path d="M48 65h34M178 65h34M130 9v22m0 68v22" stroke="#a8c9be" '
    'stroke-width="1.5"/><circle cx="130" cy="65" r="47" stroke="#cde3da" '
    'stroke-dasharray="3 5"/></svg>')
_UPLOAD_ICON = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 24 24" '
    'fill="none"><path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M4 15v4a1 1 0 001 1h14a1 1 0 001-1v-4" '
    'stroke="#0e756e" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>')
_INFO_ICON = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" '
    'fill="none" stroke="#176e66" stroke-width="1.8" stroke-linecap="round"><circle cx="12" '
    'cy="12" r="9.5"/><path d="M12 11v6M12 7.5v.1"/></svg>')


def _img(svg: str, alt_text: str = "") -> str:
    """SVG as a data URI, so st.html's sanitiser does not strip it."""
    data = b64encode(svg.encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{data}" alt="{escape(alt_text)}">'


def inject_css():
    st.html(CSS)


def header(title: str, subtitle: str, badge: str, eyebrow: str):
    st.html(f'<div class="va-header"><div class="va-brand"><div class="va-brand-icon">'
            f'{_img(_EYE_ICON)}</div><span class="va-eyebrow">{escape(eyebrow)}</span></div>'
            f'<div class="va-headline"><div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>'
            f'<span class="va-badge">{escape(badge)}</span></div></div>')


def section_head(eyebrow: str, title: str, caption: str):
    st.html(f'<div class="va-section"><span class="va-eyebrow">{escape(eyebrow)}</span>'
            f'<h2>{escape(title)}</h2><p>{escape(caption)}</p></div>')


def card_title(title: str, subtitle: str = "", *, step: str = "", aside: str = "",
               pill: str = ""):
    number = f'<span class="step">{escape(step)} ·</span>' if step else ""
    sub = f'<p class="va-sub">{escape(subtitle)}</p>' if subtitle else ""
    right = f'<span class="va-aside">{escape(aside)}</span>' if aside else ""
    if pill:
        right = f'<span class="va-pill">{escape(pill)}</span>'
    st.html(f'<div class="va-card-head"><div><p class="va-title">{number}{escape(title)}</p>{sub}'
            f'</div>{right}</div>')


def rule():
    st.html('<div class="va-rule"></div>')


def subhead(text: str):
    st.html(f'<p class="va-subhead">{escape(text)}</p>')


def alert(text: str):
    st.html(f'<div class="va-alert">{escape(text)}</div>')


def empty_result():
    st.html(f'<div class="va-empty-art">{_img(_EMPTY_ART)}</div>'
            '<p class="va-title">No prediction yet</p>'
            '<p class="va-sub">Load a test record or enter the details, then press '
            '<b>Predict Visual Acuity Group</b>. The predicted group and the model probabilities '
            'will appear here.</p>')


def result_headline(label: str, probability: float):
    st.html(f'<div class="va-result-top"><div><div class="va-label">Predicted group · '
            f'{CLASS_LABEL[label]} letters</div><div class="va-result-name">{CLASS_NAME[label]}'
            f'</div><div class="va-sub">Approximate Snellen: {SNELLEN[label]}</div></div>'
            f'<span class="va-pill">{probability:.1%} probability</span></div>')


def acuity_scale(label: str):
    cells = "".join(f'<div class="{"on" if c == label else ""}"></div>' for c in CLASS_ORDER)
    position = CLASS_ORDER.index(label) + 1
    st.html(f'<div class="va-scale" role="img" aria-label="Group {position} of {len(CLASS_ORDER)}, '
            f'ordered from worse to better vision">{cells}</div>'
            '<div class="va-ends"><span>Worse vision</span><span>Better vision</span></div>')


def probability_bars(probs: dict, top: str):
    rows = "".join(
        f'<div class="va-row{" top" if k == top else ""}"><span>{CLASS_NAME[k]}</span>'
        f'<div class="va-track"><div class="va-fill" style="width:{v * 100:.1f}%"></div></div>'
        f'<span>{v:.1%}</span></div>' for k, v in probs.items())
    st.html(f'<p class="va-prob-title">Model probabilities</p>{rows}')


def metric_tiles(tiles: list):
    """``tiles`` is a list of (label, value, note) strings; an empty note is omitted."""
    cells = "".join(
        f'<div class="va-metric"><div class="k">{escape(label)}</div>'
        f'<div class="v">{escape(value)}</div>'
        + (f'<div class="d">{escape(note)}</div>' if note else "") + "</div>"
        for label, value, note in tiles)
    variant = " three" if len(tiles) == 3 else ""
    st.html(f'<div class="va-metrics{variant}">{cells}</div>')


def table_html(headers: list, rows: list, selected: int | None = None, empty: str = "") -> str:
    """A scrollable HTML table; every header and cell is escaped."""
    head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join(
        f'<tr class="{"selected" if i == selected else ""}">'
        + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for i, row in enumerate(rows))
    if not rows:
        body = f'<tr class="empty"><td colspan="{len(headers)}">{escape(empty)}</td></tr>'
    return (f'<div class="va-table-wrap"><table class="va-table"><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def data_table(headers: list, rows: list, selected: int | None = None, empty: str = ""):
    st.html(table_html(headers, rows, selected, empty))


def confusion_matrix(matrix: pd.DataFrame):
    """Row-normalised confusion matrix from long-format counts (true, predicted, count)."""
    counts = (matrix.pivot_table(index="true", columns="predicted", values="count",
                                 aggfunc="sum")
              .reindex(index=CLASS_ORDER, columns=CLASS_ORDER).fillna(0))
    head = "".join(f'<th scope="col">{CLASS_SHORT[c]}</th>' for c in CLASS_ORDER)
    body = ""
    for true in CLASS_ORDER:
        total = counts.loc[true].sum()
        cells = ""
        for predicted in CLASS_ORDER:
            count = counts.loc[true, predicted]
            share = count / total if total else 0.0
            heat = 1 + sum(share >= limit for limit in (0.2, 0.35, 0.5))
            tip = (f"Actual {CLASS_NAME[true]}, predicted {CLASS_NAME[predicted]}: "
                   f"{count:,.0f} visits")
            cells += f'<td class="heat{heat}" title="{tip}">{share:.0%}</td>'
        body += f'<tr><th scope="row">{CLASS_SHORT[true]}</th>{cells}</tr>'
    st.html('<table class="va-matrix" aria-label="Normalised confusion matrix; rows are actual '
            f'groups, columns are predicted groups"><thead><tr><td></td>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table>')


def upload_heading():
    st.html(f'<div class="va-upload-head">{_img(_UPLOAD_ICON)}<strong>Upload a CSV file</strong>'
            '<span>One visit per row, using the template columns.</span></div>')


def disclaimer():
    st.html('<div class="va-footer">Academic prototype · OCT biomarkers · visual acuity group estimation</div>')


def cv_chart(summary: pd.DataFrame, selected: str):
    """Mean cross-validated macro-F1 per model with +/- 1 standard deviation."""
    d = summary.reset_index()
    d.loc[:, "low"] = d["f1_macro"] - d["f1_macro_std"]
    d.loc[:, "high"] = d["f1_macro"] + d["f1_macro_std"]
    order = d.sort_values("f1_macro", ascending=False)["model"].tolist()
    base = alt.Chart(d).encode(y=alt.Y("model:N", sort=order, title=None,
                                       axis=alt.Axis(labelLimit=180, ticks=False, domain=False)))
    tips = [alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("f1_macro:Q", title="Mean macro-F1", format=".4f"),
            alt.Tooltip("f1_macro_std:Q", title="Std. dev.", format=".4f")]
    bars = base.mark_bar(cornerRadius=5, height=16).encode(
        x=alt.X("f1_macro:Q", title="Macro F1 (mean ± 1 std. dev.)", axis=alt.Axis(tickCount=6),
                scale=alt.Scale(domain=[0, float(d["high"].max()) * 1.15])),
        color=alt.condition(alt.datum.model == selected, alt.value(TEAL), alt.value(TEAL_SOFT)),
        tooltip=tips)
    whiskers = base.mark_rule(color=INK, strokeWidth=1.5).encode(x="low:Q", x2="high:Q",
                                                                 tooltip=tips)
    caps = [base.mark_tick(color=INK, thickness=1.5, size=8).encode(x=f"{end}:Q", tooltip=tips)
            for end in ("low", "high")]
    text = base.mark_text(align="left", dx=7, color=INK, fontWeight="bold").encode(
        x="high:Q", text=alt.Text("f1_macro:Q", format=".3f"))
    return (alt.layer(bars, whiskers, *caps, text)
            .properties(height=30 * len(d), background=CARD)
            .configure(font=FONT)
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK, titleColor=MUTED, labelFontSize=12,
                            gridColor="#E2E9E6", domainColor="#E2E9E6", tickColor="#E2E9E6"))
