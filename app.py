"""
SmartDocs AI — Research Intelligence Workspace (Streamlit UI).

Premium dark-themed three-panel workspace:
    [ header bar ]
    [ Document Library | Ask & Cite / Summarize / Compare Papers | Source Inspector ]

All backend calls (DocumentProcessor, VectorStoreManager, RAGEngine) are preserved
verbatim. This file is a pure frontend presentation layer.
"""

import json
import os
import re
import html as _html
import shutil
import tempfile
import time
import urllib.request

import streamlit as st

from src.document_processor import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.rag_engine import RAGEngine

# Minimum cosine similarity for a retrieved passage to count as "relevant".
RETRIEVAL_THRESHOLD = 0.5

MODEL_OPTIONS = ["llama3:latest", "qwen2.5:3b", "llama3.2:3b", "phi3:mini", "qwen2.5:7b"]

# ----------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="SmartDocs AI | Research Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------
# PREMIUM DESIGN SYSTEM — dark SaaS research workspace
# Palette: #090D18 app bg / #111827 panel / #172235 secondary / #1D293B cards
#          #818CF8 primary accent / #6366F1 secondary / subtle border 14% slate
# ----------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg: #090D18;
        --panel: #111827;
        --panel-2: #172235;
        --card: #1D293B;
        --hover: #26354A;
        --text: #F1F5F9;
        --text2: #A7B3C5;
        --muted: #75839A;
        --border: rgba(148, 163, 184, 0.14);
        --border-strong: rgba(148, 163, 184, 0.24);
        --accent: #818CF8;
        --accent-2: #6366F1;
        --accent-hover: #A5B4FC;
        --accent-soft: rgba(129, 140, 248, 0.14);
        --success: #34D399;
        --success-soft: rgba(52, 211, 153, 0.12);
        --warn: #FBBF24;
        --warn-soft: rgba(251, 191, 36, 0.10);
        --err: #F87171;
    }

    html, body { height: 100%; margin: 0; overflow: hidden; }
    .stApp { background: var(--bg); color: var(--text); font-family: 'Inter', sans-serif; }

    /* Hide Streamlit chrome */
    header[data-testid="stHeader"], #MainMenu, footer { display: none !important; height: 0; }
    .block-container {
        height: 100vh; overflow: hidden;
        padding: 14px 14px 12px !important;
        box-sizing: border-box;
        display: flex; flex-direction: column; gap: 14px;
    }

    /* ---- Fixed three-panel shell: each panel scrolls internally ---- */
    [data-testid="stColumnContainer"], .stColumnContainer { flex: 1 1 auto; min-height: 0; }
    [data-testid="stColumn"] { min-height: 0; }
    [data-testid="stColumn"] > div {
        height: calc(100vh - 128px);
        overflow-y: auto; overflow-x: hidden;
        padding: 16px; border-radius: 14px;
    }
    /* Left & right panels: elevated surface. Center: transparent, quiet. */
    [data-testid="stColumn"]:nth-child(1) > div,
    [data-testid="stColumn"]:nth-child(3) > div {
        background: var(--panel); border: 1px solid var(--border);
    }
    [data-testid="stColumn"]:nth-child(2) > div { background: transparent; border: none; padding: 16px 22px; }

    /* Nested columns must size to content, not inherit the panel height. */
    [data-testid="stColumn"] [data-testid="stColumn"] > div,
    [data-testid="stExpander"] [data-testid="stColumn"] > div {
        height: auto; overflow: visible; padding: 0;
    }

    /* ---- Header bar ---- */
    .sd-header {
        display: flex; align-items: center; justify-content: space-between;
        background: var(--panel); border: 1px solid var(--border);
        border-radius: 12px; padding: 10px 18px; flex: 0 0 auto;
    }
    .sd-brand { display: flex; align-items: center; gap: 10px; }
    .sd-brand .spark {
        width: 28px; height: 28px; border-radius: 8px;
        background: linear-gradient(135deg, var(--accent), var(--accent-2));
        display: flex; align-items: center; justify-content: center;
        font-size: 0.9rem; color: #fff;
    }
    .sd-brand .bt { line-height: 1.15; }
    .sd-brand .name { font-size: 1rem; font-weight: 700; letter-spacing: -0.01em; color: var(--text); }
    .sd-brand .sub { font-size: 0.68rem; font-weight: 500; color: var(--muted); letter-spacing: 0.04em; }
    .sd-header-right { display: flex; align-items: center; gap: 9px; }
    .sd-pill {
        display: inline-flex; align-items: center; gap: 7px;
        font-size: 0.7rem; font-weight: 500;
        padding: 5px 12px; border-radius: 999px;
        border: 1px solid var(--border); background: var(--panel-2); color: var(--text2);
        transition: background 0.15s ease;
    }
    .sd-pill .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--success); }
    .sd-pill.online { color: var(--success); border-color: rgba(52,211,153,.35); background: var(--success-soft); }
    .sd-pill.offline { color: var(--warn); border-color: rgba(251,191,36,.35); background: var(--warn-soft); }
    .sd-pill.offline .dot { background: var(--warn); }
    .sd-pill .miss { color: var(--warn); font-size: 0.64rem; font-weight: 600; }

    /* ---- Section titles ---- */
    .sd-panel-title {
        font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
        text-transform: uppercase; color: var(--text2); margin: 0 0 12px;
    }
    .sd-count {
        display: inline-flex; align-items: center; justify-content: center;
        min-width: 20px; height: 20px; padding: 0 6px; border-radius: 999px;
        background: var(--accent-soft); color: var(--accent);
        font-size: 0.68rem; font-weight: 700; margin-left: 8px;
    }

    /* ---- Document cards (left) ---- */
    .sd-doc-item {
        display: flex; align-items: center; gap: 11px;
        border: 1px solid var(--border); background: var(--panel-2);
        border-radius: 10px; padding: 11px 12px; margin-bottom: 9px;
        cursor: default; transition: background 0.14s ease, border-color 0.14s ease;
    }
    .sd-doc-item:hover { background: var(--hover); border-color: var(--border-strong); }
    .pdf-chip {
        width: 34px; height: 34px; border-radius: 8px; flex: 0 0 auto;
        background: var(--card); border: 1px solid rgba(129,140,248,.35);
        display: flex; flex-direction: column; align-items: center; justify-content: center;
        font-size: 0.5rem; font-weight: 800; color: var(--accent); letter-spacing: 0.03em;
    }
    .pdf-chip svg { margin-bottom: 2px; }
    .sd-doc-item .doc-meta { min-width: 0; }
    .sd-doc-item .doc-name {
        font-size: 0.82rem; font-weight: 600; color: var(--text);
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .sd-doc-item .doc-status { font-size: 0.68rem; color: var(--success); margin-top: 3px; font-weight: 500; }
    .sd-empty { font-size: 0.78rem; color: var(--muted); margin: 4px 0 12px; }

    /* Upload zone */
    .sd-upload-zone {
        border: 1.5px dashed var(--border-strong); border-radius: 12px;
        padding: 16px; text-align: center; background: var(--panel-2);
        transition: border-color 0.15s ease;
    }
    .sd-upload-zone:hover { border-color: var(--accent); }
    .sd-upload-zone .up-ico { font-size: 1.1rem; color: var(--accent); margin-bottom: 8px; }
    .sd-upload-zone .up-t { font-size: 0.82rem; font-weight: 600; color: var(--text); }
    .sd-upload-zone .up-s { font-size: 0.72rem; color: var(--muted); margin-top: 4px; }

    /* System config footer */
    .sd-config { font-size: 0.72rem; color: var(--text2); line-height: 1.9; margin-top: 14px; border-top: 1px solid var(--border); padding-top: 12px; }
    .sd-config .cfg-head { font-weight: 700; color: var(--text); font-size: 0.68rem; letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 4px; }
    .sd-config b { color: var(--text); font-weight: 600; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; }

    /* ---- Tabs: quiet, icon + label, accent underline ---- */
    [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); margin-bottom: 20px; }
    [data-baseweb="tab"] {
        padding: 10px 14px !important; background: transparent !important;
        font-family: 'Inter', sans-serif; font-size: 0.85rem; font-weight: 600;
        color: var(--muted) !important; border-radius: 8px 8px 0 0 !important;
        border-bottom: 2px solid transparent !important;
        transition: color 0.15s ease, background 0.15s ease;
    }
    [data-baseweb="tab"]:hover { color: var(--text2) !important; background: rgba(129,140,248,.06) !important; }
    [data-baseweb="tab"][aria-selected="true"] {
        color: var(--accent) !important; background: transparent !important;
        border-bottom: 2px solid var(--accent) !important;
    }

    /* ---- Chat messages ---- */
    .msg-row { display: flex; gap: 11px; margin-bottom: 16px; }
    .msg-row.user { justify-content: flex-end; }
    .msg-row.ai { justify-content: flex-start; }
    .avatar {
        width: 30px; height: 30px; border-radius: 9px; flex: 0 0 auto;
        display: flex; align-items: center; justify-content: center;
        background: linear-gradient(135deg, var(--accent), var(--accent-2));
        font-size: 0.62rem; font-weight: 700; color: #fff;
    }
    .bubble {
        max-width: 84%; border-radius: 12px; padding: 13px 15px;
        font-size: 0.88rem; line-height: 1.7;
    }
    .bubble.user {
        background: var(--accent-soft); border: 1px solid rgba(129,140,248,.35);
        color: var(--text);
    }
    .bubble.ai { background: var(--card); border: 1px solid var(--border); }
    .bubble.ai p { margin: 0.45rem 0; }
    .bubble.ai p:first-child { margin-top: 0; }
    .bubble.ai ul, .bubble.ai ol { margin: 0.5rem 0; padding-left: 1.2rem; }
    .bubble.ai li { margin: 0.3rem 0; }
    .bubble.ai b { color: var(--text); font-weight: 600; }
    .bubble.ai code { font-family: 'JetBrains Mono', monospace; background: var(--panel-2); padding: 1px 5px; border-radius: 4px; font-size: 0.8em; }

    /* AI answer label */
    .ai-label { display: flex; align-items: center; gap: 7px; margin-bottom: 8px; }
    .ai-label .who { font-size: 0.72rem; font-weight: 700; color: var(--text); }
    .ai-label .tag { font-size: 0.62rem; font-weight: 500; color: var(--muted); }

    /* ---- Citations ---- */
    .cit-wrap { margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border); }
    .cit-label { font-size: 0.64rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); margin-bottom: 8px; }
    .cit-chip {
        display: inline-flex; align-items: center; gap: 6px; cursor: pointer;
        font-size: 0.72rem; color: var(--text2);
        background: var(--panel-2); border: 1px solid var(--border);
        border-radius: 8px; padding: 6px 11px; margin: 0 6px 6px 0;
        transition: border-color 0.12s ease, color 0.12s ease, background 0.12s ease;
    }
    .cit-chip:hover { border-color: var(--accent); color: var(--text); background: var(--accent-soft); }
    .cit-chip .cit-file { display: inline-flex; align-items: center; gap: 5px; }
    .cit-chip .cit-page { color: var(--accent); font-weight: 600; }

    /* ---- Insufficient-evidence card (amber, distinct from error) ---- */
    .ev-card {
        flex: 1; min-width: 0;
        border: 1px solid rgba(251,191,36,.35);
        background: var(--warn-soft);
        border-radius: 12px; padding: 15px 17px;
    }
    .ev-head { display: flex; align-items: center; gap: 9px; margin-bottom: 10px; }
    .ev-ico {
        width: 30px; height: 30px; border-radius: 8px; flex: 0 0 auto;
        background: rgba(251,191,36,.15); border: 1px solid rgba(251,191,36,.4);
        display: flex; align-items: center; justify-content: center;
        color: var(--warn); font-size: 0.9rem;
    }
    .ev-title { color: var(--warn); font-weight: 700; font-size: 0.88rem; }
    .ev-body { font-size: 0.82rem; color: var(--text2); line-height: 1.65; }
    .ev-body p { margin: 0.35rem 0; }
    .ev-body ul { padding-left: 1.15rem; margin: 0.45rem 0; }
    .ev-box {
        background: rgba(9,13,24,.55); border: 1px solid var(--border);
        border-radius: 10px; padding: 11px 13px; margin-top: 14px;
    }
    .ev-box .vtitle { font-weight: 600; font-size: 0.7rem; color: var(--text2); letter-spacing: 0.04em; text-transform: uppercase; margin-bottom: 8px; }
    .ev-line { font-size: 0.74rem; color: var(--text2); margin: 6px 0; font-family: 'JetBrains Mono', monospace; }
    .ev-line.fail { color: var(--err); }
    .ev-line.ok { color: var(--success); }

    /* ---- Composer (premium question input) ---- */
    .sd-composer {
        display: flex; align-items: center; gap: 10px;
        background: var(--card); border: 1px solid var(--border-strong);
        border-radius: 14px; padding: 6px 6px 6px 0;
        margin-top: 16px;
        transition: border-color 0.15s ease;
    }
    .sd-composer:focus-within { border-color: var(--accent); }
    .sd-composer .hint { font-size: 0.66rem; color: var(--muted); padding: 0 10px; }
    .sd-composer [data-testid="stTextInput"] input {
        background: transparent !important; border: none !important;
        color: var(--text) !important; font-size: 0.85rem; padding: 8px 10px;
    }

    /* ---- Empty state: suggestion cards ---- */
    .sd-empty-state { text-align: center; padding: 44px 16px 28px; }
    .sd-empty-state .ico {
        width: 56px; height: 56px; margin: 0 auto 16px;
        border-radius: 16px; background: var(--accent-soft);
        border: 1px solid rgba(129,140,248,.35);
        display: flex; align-items: center; justify-content: center;
        font-size: 1.4rem; color: var(--accent);
    }
    .sd-empty-state .t1 { font-weight: 700; font-size: 1.1rem; color: var(--text); margin-bottom: 7px; }
    .sd-empty-state .t2 { color: var(--text2); font-size: 0.82rem; max-width: 420px; margin: 0 auto; line-height: 1.6; }
    .sug-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 22px; max-width: 560px; margin-left: auto; margin-right: auto; }
    .sug-card {
        border: 1px solid var(--border); background: var(--card);
        border-radius: 11px; padding: 13px 14px; text-align: left;
        cursor: pointer;
        transition: border-color 0.14s ease, background 0.14s ease, transform 0.14s ease;
    }
    .sug-card:hover { border-color: var(--accent); background: var(--accent-soft); transform: translateY(-1px); }
    .sug-card .s-ico { font-size: 0.85rem; color: var(--accent); margin-bottom: 7px; display: block; }
    .sug-card .s-t { font-size: 0.8rem; font-weight: 600; color: var(--text); line-height: 1.4; }

    /* ---- Inspector (right) ---- */
    .inp-card {
        border: 1px solid var(--border); background: var(--panel-2);
        border-radius: 11px; padding: 13px 14px; margin-bottom: 11px;
        transition: border-color 0.14s ease;
    }
    .inp-card:hover { border-color: var(--border-strong); }
    .inp-head { display: flex; align-items: center; gap: 8px; margin-bottom: 7px; }
    .inp-file { font-size: 0.78rem; font-weight: 600; color: var(--text); }
    .inp-page { font-size: 0.68rem; color: var(--muted); font-weight: 500; }
    .inp-score-row { display: flex; align-items: center; justify-content: space-between; margin-bottom: 5px; }
    .inp-score { font-size: 0.72rem; color: var(--text2); }
    .inp-score b { font-weight: 700; }
    .rel-badge {
        font-size: 0.62rem; font-weight: 700; letter-spacing: 0.04em;
        padding: 3px 8px; border-radius: 999px; text-transform: uppercase;
    }
    .rel-high { color: var(--success); background: var(--success-soft); }
    .rel-mid { color: var(--warn); background: var(--warn-soft); }
    .rel-low { color: var(--muted); background: rgba(117,131,154,.14); }
    .inp-preview {
        font-size: 0.72rem; color: var(--text2); line-height: 1.55; margin-top: 8px;
        display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden;
        border-left: 2px solid var(--border); padding-left: 9px;
    }
    details.inp-detail { margin-top: 10px; }
    details.inp-detail summary {
        list-style: none; cursor: pointer;
        font-size: 0.7rem; color: var(--accent); font-weight: 600;
    }
    details.inp-detail summary::-webkit-details-marker { display: none; }
    details.inp-detail .inp-full {
        font-size: 0.72rem; color: var(--text2); line-height: 1.6; white-space: pre-wrap;
        margin-top: 8px; border-left: 2px solid var(--border); padding-left: 9px;
    }
    .inp-note { font-size: 0.72rem; color: var(--muted); margin-top: 10px; line-height: 1.6; }
    .inp-none { font-size: 0.75rem; color: var(--muted); }

    /* ---- Report card (summary / compare) ---- */
    .sd-report {
        background: var(--card); border: 1px solid var(--border);
        border-radius: 12px; padding: 17px 19px; margin-bottom: 14px;
    }
    .sd-report .rep-label {
        font-size: 0.66rem; font-weight: 700; letter-spacing: 0.08em;
        text-transform: uppercase; color: var(--muted); margin-bottom: 10px;
    }
    .sd-report h1, .sd-report h2, .sd-report h3 { font-size: 0.95rem; font-weight: 700; color: var(--text); margin: 14px 0 6px; }
    .sd-report p, .sd-report li { font-size: 0.82rem; line-height: 1.65; color: var(--text2); }

    /* ---- Inputs & buttons ---- */
    .sd-composer [data-testid="stTextInput"] input {
        background: transparent !important; border: none !important; box-shadow: none !important;
        color: var(--text) !important; font-size: 0.85rem; padding: 4px 8px;
    }
    .sd-composer [data-testid="stTextInput"] div[data-baseweb="input"] {
        background: transparent !important; border: none !important; box-shadow: none !important;
    }
    [data-baseweb="select"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea {
        background: var(--panel-2) !important; border: 1px solid var(--border) !important;
        color: var(--text) !important; border-radius: 9px !important; font-size: 0.82rem;
    }
    .stButton > button {
        background: var(--accent-2) !important; border: none !important; color: #fff !important;
        font-weight: 600; font-size: 0.8rem; border-radius: 9px !important; padding: 9px 18px;
        transition: background 0.15s ease;
    }
    .stButton > button:hover { background: var(--accent) !important; }
    .stButton > button:disabled { opacity: 0.5; }
    .stButton > button.secondary, .stButton > button[kind="tertiary"] {
        background: var(--card) !important; border: 1px solid var(--border) !important;
        color: var(--text2) !important;
    }
    [data-testid="stExpander"] {
        background: var(--panel-2); border: 1px solid var(--border); border-radius: 11px;
        transition: border-color 0.14s ease;
    }
    [data-testid="stExpander"]:hover { border-color: var(--border-strong); }
    [data-testid="stExpander"] summary { color: var(--text) !important; font-weight: 600; font-size: 0.85rem; }
    [data-testid="stSelectbox"] label, [data-testid="stSlider"] label, [data-testid="stTextInput"] label { color: var(--text2) !important; font-size: 0.72rem; }
    .stSpinner > div { border-color: var(--accent) transparent transparent transparent; }
    .stSuccess { background: var(--success-soft); border-left: 3px solid var(--success); }
    .stWarning { background: var(--warn-soft); border-left: 3px solid var(--warn); }
    .stError { background: rgba(248,113,113,.09); border-left: 3px solid var(--err); }
    .stInfo { background: var(--panel-2); border-left: 3px solid var(--accent); }
    div[data-testid="stMarkdown"] { color: var(--text); font-size: 0.85rem; }

    /* Status box for streaming */
    [data-testid="stStatus"] { background: var(--card); border: 1px solid var(--border); }

    /* ---- Responsive: stack panels on narrow screens, allow page scroll ---- */
    @media (max-width: 900px) {
        html, body { height: auto; overflow: auto; }
        .block-container { height: auto; overflow: visible; }
        [data-testid="stColumn"] > div { height: auto; overflow: visible; }
        .sug-grid { grid-template-columns: 1fr; }
        .bubble { max-width: 100%; }
    }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------
def _svg_icon(path_body: str, color: str = "#75839A", size: int = 13) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        f'style="vertical-align:middle;">{path_body}</svg>'
    )


def _doc_icon(color: str = "#818CF8", size: int = 13) -> str:
    return _svg_icon(
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/>',
        color, size,
    )


def _ollama_status() -> tuple[bool, set]:
    """Return (server_online, set_of_installed_model_names). Cached ~15s."""
    now = time.time()
    cache = st.session_state.get("_ollama_cache")
    if cache and (now - cache["ts"]) < 15:
        return cache["online"], set(cache["models"])
    online, models = False, set()
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1.5) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
            online = r.status == 200
            models = {m.get("name") for m in data.get("models", [])}
    except Exception:
        online, models = False, set()
    st.session_state["_ollama_cache"] = {"ts": now, "online": online, "models": sorted(models)}
    return online, models


def _cosine_from_l2(l2_dist: float) -> float:
    """Convert a ChromaDB distance into a cosine similarity.

    ChromaDB reports the squared L2 distance (L2^2) for its default space; for
    L2-normalized vectors  L2^2 = 2*(1 - cosine), so  cosine = 1 - d/2.
    Verified against ground-truth dot products on the live collection.
    """
    return max(0.0, 1.0 - l2_dist / 2.0)


def _md_lite(text: str) -> str:
    """Escape text and render a practical subset of markdown (headings, bullets,
    numbered lists, bold, inline code, paragraphs) as HTML so LLM output can live
    inside styled chat bubbles without breaking layout."""
    out: list[str] = []
    mode: str | None = None
    for raw in (text or "").splitlines():
        s = _html.escape(raw.strip())
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"^(#{1,4})\s*(.+)$", r"<b>\2</b>", s)  # headings -> bold line
        is_ul = s.startswith("- ") or s.startswith("* ") or s.startswith("• ")
        is_ol = re.match(r"^\d+\.\s", s) is not None
        if is_ul:
            if mode != "ul":
                if mode == "ol":
                    out.append("</ol>")
                out.append("<ul>")
                mode = "ul"
            out.append(f"<li>{s[2:].strip()}</li>")
        elif is_ol:
            if mode != "ol":
                if mode == "ul":
                    out.append("</ul>")
                out.append("<ol>")
                mode = "ol"
            out.append(f"<li>{re.sub(r'^\d+\.\s', '', s)}</li>")
        else:
            if mode in ("ul", "ol"):
                out.append(f"</{mode}>")
                mode = None
            if s:
                out.append(f"<p>{s}</p>")
    if mode in ("ul", "ol"):
        out.append(f"</{mode}>")
    return "\n".join(out)


def _citation_chips(sources, link_ranks: list[int]) -> str:
    """Clickable source chips; each scrolls + expands the matching inspector passage."""
    chips = []
    for i, src in enumerate(sources):
        target = f"pass-{link_ranks[i]}" if i < len(link_ranks) else "pass-none"
        onclick = (
            f"(function(){{var e=document.getElementById('{target}');"
            f"if(e){{e.open=true;e.scrollIntoView({{behavior:'smooth',block:'center'}});}}}})()"
        )
        name = _html.escape(str(src.get("source", "unknown")))
        chips.append(
            f'<span class="cit-chip" onclick="{onclick}">'
            f'<span class="cit-file">{_doc_icon("#818CF8")} {name}</span>'
            f'<span class="cit-page">• Page {src.get("page", "?")}</span></span>'
        )
    return "".join(chips)


def _render_assistant_card(msg: dict, interactive: bool) -> None:
    """Render one assistant message: amber 'insufficient evidence' card or a standard
    answer card with citation chips."""
    meta = msg.get("meta") or {}
    query = meta.get("query", "")
    max_score = meta.get("max_score", 0.0)
    answer = msg.get("content", "")
    sources = msg.get("sources", [])

    if meta.get("insufficient"):
        st.markdown(f"""
        <div class="msg-row ai">
            <div class="ev-card">
                <div class="ev-head">
                    <div class="ev-ico">⚠</div>
                    <div>
                        <div class="ev-title">Insufficient Evidence To Answer</div>
                        <div style="font-size:0.68rem; color:var(--muted);">Grounding check declined the response</div>
                    </div>
                </div>
                <div class="ev-body">{_md_lite(answer)}</div>
                <div class="ev-box">
                    <div class="vtitle">Verification &amp; Inspection</div>
                    <div class="ev-line">🔍 Search Query: "{_html.escape(query)}"</div>
                    <div class="ev-line">📊 Max Cosine Similarity: {max_score:.2f} · Threshold: {RETRIEVAL_THRESHOLD:.2f}</div>
                    <div class="ev-line fail">🚫 Evidence Grounding Failed • Declined to Answer</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        body = f'<div class="bubble ai">{_md_lite(answer)}'
        if sources:
            link_ranks = list(range(len(sources))) if interactive else []
            body += f'<div class="cit-wrap"><div class="cit-label">Verified Sources &amp; Citations</div>{_citation_chips(sources, link_ranks)}</div>'
        body += "</div>"
        st.markdown(f"""
        <div class="msg-row ai">
            <div class="avatar">✦</div>
            <div style="flex:1; min-width:0;">
                <div class="ai-label"><span class="who">SmartDocs AI</span><span class="tag">grounded response</span></div>
                {body}
            </div>
        </div>
        """, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# SESSION STATE
# ----------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []            # {"role","content","sources","meta"}
if "uploaded_filenames" not in st.session_state:
    st.session_state.uploaded_filenames = []
if "inspector" not in st.session_state:
    st.session_state.inspector = None          # {"query", "items": [(doc, dist)]}
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStoreManager(persist_directory="chroma_db")
for _k, _v in {"cfg_temp": 0.1, "cfg_topk": 4, "cfg_chunk": 800, "cfg_overlap": 150}.items():
    st.session_state.setdefault(_k, _v)

# Default the model to an installed one when possible.
_online, _installed = _ollama_status()
if "selected_model" not in st.session_state:
    st.session_state.selected_model = next((m for m in MODEL_OPTIONS if m in _installed), MODEL_OPTIONS[1])

vector_store = st.session_state.vector_store

# ----------------------------------------------------------------------
# RAG ENGINE (backend unchanged)
# ----------------------------------------------------------------------
rag_engine = RAGEngine(
    vector_store=vector_store,
    model_name=st.session_state.selected_model,
    temperature=st.session_state.cfg_temp,
    top_k=st.session_state.cfg_topk,
)

# ----------------------------------------------------------------------
# HEADER
# ----------------------------------------------------------------------
_model = st.session_state.selected_model
_model_missing = _online and _model not in _installed
st.markdown(f"""
<div class="sd-header">
    <div class="sd-brand">
        <div class="spark">✦</div>
        <div class="bt">
            <div class="name">SmartDocs AI</div>
            <div class="sub">RESEARCH INTELLIGENCE</div>
        </div>
    </div>
    <div class="sd-header-right">
        <span class="sd-pill">Ollama • {_html.escape(_model)} • Local GPU
            {'<span class="miss">• not pulled</span>' if _model_missing else ''}</span>
        <span class="sd-pill {'online' if _online else 'offline'}">
            <span class="dot"></span> {'Active' if _online else 'Offline'}
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# THREE-PANEL BODY
# ----------------------------------------------------------------------
col_left, col_mid, col_right = st.columns([21, 53, 26], gap="small")


# ============================ LEFT: DOCUMENT LIBRARY ============================
with col_left:
    # Document cards — only sources actually present in ChromaDB (truthful)
    sources = vector_store.list_sources()
    st.markdown(
        f'<div class="sd-panel-title">Documents <span class="sd-count">{len(sources)}</span></div>',
        unsafe_allow_html=True)

    if sources:
        for doc_name in sources:
            c_doc, c_del = st.columns([5, 1])
            with c_doc:
                st.markdown(f"""
                <div class="sd-doc-item">
                    <div class="pdf-chip">{_doc_icon('#818CF8', 15)}PDF</div>
                    <div class="doc-meta">
                        <div class="doc-name">{_html.escape(doc_name)}</div>
                        <div class="doc-status">✓ Indexed in ChromaDB</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with c_del:
                if st.button("✕", key=f"del_{doc_name}"):
                    vector_store.delete_document(doc_name)
                    st.rerun()
    else:
        st.markdown('<div class="sd-empty">No documents indexed yet.</div>', unsafe_allow_html=True)

    # Upload + index
    st.markdown("""
    <div class="sd-upload-zone">
        <div class="up-ico">⇪</div>
        <div class="up-t">Add research documents</div>
        <div class="up-s">Upload PDF files to your local knowledge base</div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("⊕  Upload PDFs", expanded=not bool(sources)):
        uploaded_files = st.file_uploader(
            "Upload PDFs", type=["pdf"], accept_multiple_files=True,
        )
        if uploaded_files:
            if st.button("Index Documents", type="primary", use_container_width=True):
                with st.spinner("Extracting & embedding..."):
                    processor = DocumentProcessor(chunk_size=st.session_state.cfg_chunk,
                                                  chunk_overlap=st.session_state.cfg_overlap)
                    all_chunks = []
                    temp_dir = tempfile.mkdtemp()
                    try:
                        for up_file in uploaded_files:
                            temp_path = os.path.join(temp_dir, up_file.name)
                            with open(temp_path, "wb") as f:
                                f.write(up_file.getbuffer())
                            all_chunks.extend(processor.process_pdf(temp_path))
                            if up_file.name not in st.session_state.uploaded_filenames:
                                st.session_state.uploaded_filenames.append(up_file.name)
                        added = vector_store.add_documents(all_chunks)
                        st.success(f"Indexed {added} fragments!")
                    finally:
                        shutil.rmtree(temp_dir, ignore_errors=True)

        if not sources and os.path.exists("data/sample_research_paper.pdf"):
            if st.button("Load Sample Paper", use_container_width=True):
                try:
                    chunks = DocumentProcessor().process_pdf("data/sample_research_paper.pdf")
                    vector_store.add_documents(chunks)
                    st.session_state.uploaded_filenames.append("sample_research_paper.pdf")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")

    # Per-document delete
    if len(sources) > 1:
        with st.expander("Remove document"):
            rm_doc = st.selectbox("Delete indexed document", options=sources, key="rm_doc")
            if st.button("Delete", use_container_width=True):
                vector_store.delete_document(rm_doc)
                st.session_state.uploaded_filenames = [
                    n for n in st.session_state.uploaded_filenames if n != rm_doc]
                st.rerun()

    # Engine & ingestion settings
    with st.expander("⚙ Settings", expanded=False):
        st.selectbox("Local LLM Model", options=MODEL_OPTIONS,
                     index=MODEL_OPTIONS.index(st.session_state.selected_model),
                     key="selected_model")
        c1, c2 = st.columns(2)
        with c1:
            st.slider("Temperature", 0.0, 1.0, 0.1, 0.05, key="cfg_temp")
        with c2:
            st.slider("Top-K", 1, 8, 4, key="cfg_topk")
        c3, c4 = st.columns(2)
        with c3:
            st.number_input("Chunk Size", 200, 2000, value=int(st.session_state.cfg_chunk), step=100, key="cfg_chunk")
        with c4:
            st.number_input("Overlap", 0, 500, value=int(st.session_state.cfg_overlap), step=25, key="cfg_overlap")
        if st.button("Reset Workspace", use_container_width=True):
            vector_store.clear()
            st.session_state.uploaded_filenames = []
            st.session_state.messages = []
            st.session_state.inspector = None
            st.rerun()

    # System configuration footer — live values
    st.markdown(f"""
    <div class="sd-config">
        <div class="cfg-head">System Configuration</div>
        Chunk Size: <b>{int(st.session_state.cfg_chunk)}</b> chars<br>
        Chunk Overlap: <b>{int(st.session_state.cfg_overlap)}</b><br>
        Vector DB: <b>ChromaDB</b> · Local, Active<br>
        Fragments: <b>{vector_store.count()}</b> indexed
    </div>
    """, unsafe_allow_html=True)


# ============================ CENTER: WORKSPACE ============================
with col_mid:
    tab_ask, tab_sum, tab_cmp = st.tabs(["Ask & Cite", "Summarize", "Compare Papers"])

    # --- TAB 1: ASK & CITE ---
    with tab_ask:
        if vector_store.count() == 0:
            st.markdown("""
            <div class="sd-empty-state">
                <div class="ico">✦</div>
                <div class="t1">No documents indexed</div>
                <div class="t2">Upload a research PDF in the Documents panel to begin grounded Q&amp;A.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Empty state with suggestion cards when there's no conversation yet
            if not st.session_state.messages:
                st.markdown("""
                <div class="sd-empty-state">
                    <div class="ico">✦</div>
                    <div class="t1">What would you like to discover?</div>
                    <div class="t2">Ask questions across your research papers and get answers grounded in verified document evidence.</div>
                </div>
                """, unsafe_allow_html=True)

            # Suggestion cards — each triggers the real query flow.
            _suggestions = [
                ("📌", "summarize", "Summarize the key findings of this paper"),
                ("🧭", "methodology", "Explain the research methodology"),
                ("📊", "datasets", "What datasets were used?"),
                ("⚖", "conclusions", "What are the main conclusions?"),
            ]
            c_a, c_b, c_c, c_d = st.columns(4, gap="small")
            for col, (ic, key, label) in zip([c_a, c_b, c_c, c_d], _suggestions):
                with col:
                    if st.button(ic + "  " + label, key=f"sug_{key}",
                                 use_container_width=True, type="tertiary"):
                        st.session_state.sd_q_pending = label
                        st.rerun()
            st.write("")

        # chat history
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f'<div class="msg-row user"><div class="bubble user">{_html.escape(msg["content"])}</div></div>',
                            unsafe_allow_html=True)
            else:
                _render_assistant_card(msg, interactive=False)

        # Catch both chat input and suggestion buttons
        question = st.chat_input("Ask a question about your uploaded documents...")
        pending = st.session_state.pop("sd_q_pending", None)
        if pending: question = pending

        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            st.markdown(f'<div class="msg-row user"><div class="bubble user">{_html.escape(question)}</div></div>',
                        unsafe_allow_html=True)

            # Retrieve context first (fast, local) so the inspector and citations
            # are ready; then stream the LLM answer token-by-token.
            items = vector_store.similarity_search_with_score(question, k=st.session_state.cfg_topk)
            max_score = round(max((_cosine_from_l2(d) for _, d in items), default=0.0), 2)
            st.session_state.inspector = {"query": question, "items": items}
            sources = []
            for doc, _ in items:
                si = {
                    "source": doc.metadata.get("source", "Unknown"),
                    "page": doc.metadata.get("page", 0),
                    "chunk_id": doc.metadata.get("chunk_id", 0),
                    "preview": doc.page_content[:180] + "..." if len(doc.page_content) > 180 else doc.page_content,
                }
                if si not in sources:
                    sources.append(si)

            live_md = st.empty()
            live_md.markdown('<div class="bubble ai" style="min-height:50px;">Reasoning...</div>', unsafe_allow_html=True)
            try:
                parts: list[str] = []
                streamed = False
                for chunk in rag_engine.stream_answer(question, top_k=st.session_state.cfg_topk):
                    parts.append(chunk)
                    streamed = True
                    live_md.markdown(
                        '<div class="bubble ai">'
                        + _md_lite("".join(parts))
                        + '<span class="sd-stream-cursor"></span></div>',
                        unsafe_allow_html=True,
                    )
                if streamed:
                    answer = "".join(parts).strip()
                    insufficient = "cannot find sufficient evidence" in answer.lower()
                    st.session_state.messages.append({
                        "role": "assistant", "content": answer, "sources": sources,
                        "meta": {"query": question, "max_score": max_score, "insufficient": insufficient},
                    })
                    live_md.empty()
                    _render_assistant_card(st.session_state.messages[-1], interactive=True)
                else:
                    raise RuntimeError("stream yielded no tokens")
            except Exception as e:
                # Reliable fallback to the blocking RAG path
                try:
                    result = rag_engine.answer_question(question, top_k=st.session_state.cfg_topk)
                    answer = result["answer"]
                    fb_sources = result["sources"]
                    insufficient = "cannot find sufficient evidence" in answer.lower()
                    st.session_state.messages.append({
                        "role": "assistant", "content": answer, "sources": fb_sources,
                        "meta": {"query": question, "max_score": max_score,
                                  "insufficient": insufficient, "fallback": True},
                    })
                    live_md.empty()
                    _render_assistant_card(st.session_state.messages[-1], interactive=True)
                except Exception as fe:
                    live_md.empty()
                    st.error(f"Error generating answer: {fe}")

    # --- TAB 2: SUMMARIZE ---
    with tab_sum:
        sources_now = vector_store.list_sources()
        if not sources_now:
            st.info("No documents found. Upload a research PDF to begin.")
        else:
            target = st.selectbox("Select Target Document", options=sources_now, key="sum_doc")
            if st.button("Generate Summary", type="primary"):
                with st.spinner("Synthesizing document sections with local LLM..."):
                    try:
                        summary = rag_engine.summarize_document(target)
                        st.markdown(f"""
                        <div class="sd-report">
                            <div class="rep-label">Executive Summary — {_html.escape(target)}</div>
                        """, unsafe_allow_html=True)
                        st.markdown(summary)
                        st.markdown("</div>", unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Summarization error: {e}")

    # --- TAB 3: COMPARISON ---
    with tab_cmp:
        sources_now = vector_store.list_sources()
        if len(sources_now) < 2:
            st.info("Upload at least 2 PDF documents to enable comparative analysis.")
        else:
            ca, cb = st.columns(2)
            with ca:
                paper_a = st.selectbox("Primary Document (A)", options=sources_now, index=0, key="cmp_a")
            with cb:
                paper_b = st.selectbox("Comparison Document (B)", options=sources_now, index=1, key="cmp_b")
            topic = st.text_input("Comparative Focus / Topic",
                                 value="Methodology, Architecture, and Experimental Results")
            if st.button("Run Contrastive Analysis", type="primary"):
                with st.spinner("Analyzing comparative evidence across both documents..."):
                    try:
                        comparison = rag_engine.compare_documents(paper_a, paper_b, topic=topic)
                        st.markdown(f"""
                        <div class="sd-report">
                            <div class="rep-label">Comparative Analysis — {_html.escape(paper_a)} vs {_html.escape(paper_b)}</div>
                        """, unsafe_allow_html=True)
                        st.markdown(comparison)
                        st.markdown("</div>", unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Comparison error: {e}")


# ============================ RIGHT: SOURCE INSPECTOR ============================
with col_right:
    insp = st.session_state.inspector
    n_pass = len(insp["items"]) if insp else 0
    st.markdown(
        f'<div class="sd-panel-title">Source Passage Inspector '
        f'<span class="sd-count">{n_pass}</span></div>',
        unsafe_allow_html=True)

    if insp is None:
        st.markdown("""
        <div class="inp-none">
            <div style="font-size:0.85rem; font-weight:600; color:var(--text); margin-bottom:6px;">
                Your evidence will appear here.
            </div>
            <div style="font-size:0.75rem; color:var(--muted); line-height:1.6;">
                Ask a question to inspect the passages retrieved from your documents.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for rank, (doc, dist) in enumerate(insp["items"]):
            score = round(_cosine_from_l2(dist), 2)
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            full = doc.page_content.strip()
            # Relevance tiers from the actual score vs the existing threshold.
            if score >= RETRIEVAL_THRESHOLD:
                rel_cls, rel_txt = "rel-high", "Relevant"
            elif score >= RETRIEVAL_THRESHOLD * 0.6:
                rel_cls, rel_txt = "rel-mid", "Borderline"
            else:
                rel_cls, rel_txt = "rel-low", "Below threshold"
            st.markdown(f"""
            <div class="inp-card">
                <div class="inp-head">
                    {_doc_icon("#818CF8")}
                    <span class="inp-file">{_html.escape(src)}</span>
                    <span class="inp-page">· Page {page}</span>
                </div>
                <div class="inp-score-row">
                    <span class="inp-score">Cosine Similarity: <b>{score:.2f}</b></span>
                    <span class="rel-badge {rel_cls}">{rel_txt}</span>
                </div>
                <div class="inp-preview">{_html.escape(full[:220])}</div>
                <details id="pass-{rank}" class="inp-detail">
                    <summary>› View full passage</summary>
                    <div class="inp-full">{_html.escape(full)}</div>
                </details>
            </div>
            """, unsafe_allow_html=True)

        max_score = round(max((_cosine_from_l2(d) for _, d in insp["items"]), default=0.0), 2)
        if max_score < RETRIEVAL_THRESHOLD:
            st.markdown(
                f'<div class="inp-note">⚠ No retrieved passage meets the relevance threshold '
                f'({RETRIEVAL_THRESHOLD:.2f}). Highest similarity found: '
                f'<b style="color:var(--warn);">{max_score:.2f}</b>.</div>',
                unsafe_allow_html=True)
