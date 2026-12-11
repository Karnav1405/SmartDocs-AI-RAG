"""
SmartDocs AI — Premium Research Intelligence Workspace
A high-performance, privacy-first RAG system for academic document analysis.
Refined UI/UX following professional AI SaaS standards (Linear / Perplexity / ChatGPT).
"""

import os
import shutil
import base64
import tempfile
import streamlit as st

from src.document_processor import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.rag_engine import RAGEngine


# ----------------------------------------------------------------------
# ICON SYSTEM (lightweight inline SVGs, Lucide-style — no dependencies)
# ----------------------------------------------------------------------
ICONS = {
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10"/>',
    "lock": '<rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "bulb": '<path d="M9 18h6M10 22h4"/><path d="M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.4 1 2.3h6c0-.9.4-1.8 1-2.3A7 7 0 0 0 12 2z"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
}


# Concrete hex colors (CSS variables do not resolve inside an isolated SVG document).
_ICON_HEX = {
    "var(--accent-blue)": "#477BFF",
    "var(--accent-violet)": "#8B7CFF",
    "var(--success)": "#18C79A",
    "var(--text-dim)": "#A8B3C7",
    "var(--text-main)": "#F4F6FC",
    "var(--text-muted)": "#7F8CA5",
    "#ffffff": "#ffffff",
}


def _icon_data_uri(name: str, size: int, color: str) -> str:
    hex_color = _ICON_HEX.get(color, color)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
           f'viewBox="0 0 24 24" fill="none" stroke="{hex_color}" stroke-width="2" '
           f'stroke-linecap="round" stroke-linejoin="round">{ICONS.get(name, "")}</svg>')
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{data}"


def icon(name: str, size: int = 16, color: str = "var(--accent-blue)") -> str:
    """
    Returns a Lucide-style icon as a base64 <img> data-URI for use inside
    st.markdown(unsafe_allow_html=True).

    Streamlit's markdown HTML sanitizer escapes raw <svg> elements, which made
    icons render as visible source text. A data-URI <img> passes the sanitizer
    and always renders as a real icon.
    """
    uri = _icon_data_uri(name, size, color)
    return (f'<img src="{uri}" width="{size}" height="{size}" '
            f'style="vertical-align: middle; display: inline-block;" alt=""/>')


def icon_md(name: str, size: int = 16, color: str = "var(--accent-blue)") -> str:
    """
    Returns a markdown image string for icons inside st.button labels.

    Button labels are markdown, not HTML — raw <img> tags get escaped and show
    as source text, but markdown image syntax renders correctly. The alt is
    empty so the icon is decorative and the button's accessible name is just
    its text label.
    """
    uri = _icon_data_uri(name, size, color)
    return f"![]({uri})"

# ----------------------------------------------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="SmartDocs AI | Research Intelligence",
    page_icon="none",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------------------
# 2. PREMIUM CSS DESIGN SYSTEM (Linear / Perplexity / ChatGPT Inspired)
# ----------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-dark: #0B1020;
        --sidebar-dark: #111A2B;
        --card-bg: #151F32;
        --card-hover: #1B2840;
        --accent-blue: #477BFF;
        --accent-violet: #8B7CFF;
        --text-main: #F4F6FC;
        --text-dim: #A8B3C7;
        --text-muted: #7F8CA5;
        --border-color: #2B3950;
        --success: #18C79A;
    }

    /* Global App Container */
    .stApp {
        background-color: var(--bg-dark);
        color: var(--text-main);
        font-family: 'Inter', sans-serif;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: var(--sidebar-dark);
        border-right: 1px solid var(--border-color);
        padding: 0.85rem 0.9rem 1.25rem 0.9rem;
    }

    /* Move branding to top left */
    [data-testid="stSidebarUserContent"] {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    /* Responsive adjustments */
    @media (max-width: 640px) {
        .sidebar-brand {
            padding: 0.5rem 0.25rem 0.8rem 0.25rem;
        }
        .dashboard-hero {
            padding: 1rem;
        }
        .hero-title {
            font-size: 1.4rem;
        }
        .metric-grid {
            grid-template-columns: 1fr 1fr;
        }
    }

    /* Tighten sidebar element spacing */
    section[data-testid="stSidebar"] .stVerticalBlock {
        gap: 0.25rem;
    }
    section[data-testid="stSidebar"] .stMarkdown {
        margin-bottom: 0.25rem;
    }
    section[data-testid="stSidebar"] .stSelectbox,
    section[data-testid="stSidebar"] .stSlider,
    section[data-testid="stSidebar"] .stNumberInput,
    section[data-testid="stSidebar"] .stButton,
    section[data-testid="stSidebar"] .stFileUploader,
    section[data-testid="stSidebar"] .stExpander {
        margin-top: 0.15rem;
        margin-bottom: 0.25rem;
    }

    /* Compact expander for Advanced Ingestion */
    section[data-testid="stSidebar"] .stExpander {
        border: 1px solid var(--border-color);
        border-radius: 8px;
        background-color: var(--card-bg);
        overflow: hidden;
        margin-top: 0.2rem !important;
        margin-bottom: 0.4rem !important;
    }
    section[data-testid="stSidebar"] details summary {
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        color: var(--text-dim) !important;
        padding: 8px 12px !important;
        gap: 8px !important;
        border-radius: 8px !important;
        transition: background 0.15s;
    }
    section[data-testid="stSidebar"] details summary:hover {
        background-color: var(--card-hover) !important;
        color: var(--text-main) !important;
    }
    section[data-testid="stSidebar"] details[open] summary {
        border-bottom: 1px solid var(--border-color);
        margin-bottom: 8px;
        padding-bottom: 8px;
    }

    /* Sidebar select box */
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] {
        background-color: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
        padding: 6px 10px !important;
        min-height: 36px;
        box-shadow: none !important;
    }
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"]:hover {
        border-color: var(--accent-blue) !important;
        background-color: var(--card-hover) !important;
    }
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"][data-state="open"] {
        border-color: var(--accent-blue) !important;
        box-shadow: 0 0 0 2px rgba(71, 123, 255, 0.22) !important;
    }
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select-control"] {
        color: var(--text-main) !important;
        font-size: 0.85rem;
    }
    section[data-testid="stSidebar"] .stSelectbox label {
        font-size: 0.78rem !important;
        color: var(--text-dim) !important;
        font-weight: 500 !important;
    }

    /* Sidebar sliders: compact, value chip visible */
    section[data-testid="stSidebar"] .stSlider {
        background: var(--card-bg);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 6px 10px 2px;
    }
    section[data-testid="stSidebar"] .stSlider label {
        font-size: 0.72rem !important;
        color: var(--text-dim) !important;
        font-weight: 600;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
    }
    section[data-testid="stSidebar"] .stSlider [data-testid="stSliderValue"] {
        background: rgba(71, 123, 255, 0.16);
        color: #ffffff;
        border: 1px solid rgba(71, 123, 255, 0.4);
        border-radius: 4px;
        padding: 1px 8px;
        font-size: 0.78rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }
    section[data-testid="stSidebar"] .stSlider div[data-testid="stSliderContainer"] {
        margin: 2px 2px 0;
    }
    section[data-testid="stSidebar"] .stSlider div[role="slider"] {
        background-color: var(--accent-blue) !important;
        border: none !important;
        box-shadow: none !important;
        cursor: pointer;
    }

    /* Sidebar number inputs */
    section[data-testid="stSidebar"] .stNumberInput div[data-baseweb="input"] {
        background-color: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
    }
    section[data-testid="stSidebar"] .stNumberInput input {
        background-color: transparent !important;
        color: var(--text-main) !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem !important;
    }
    section[data-testid="stSidebar"] .stNumberInput label {
        font-size: 0.78rem !important;
        color: var(--text-dim) !important;
        font-weight: 500 !important;
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 0 0 1rem 0;
        border-bottom: 1px solid var(--border-color);
        margin-bottom: 1rem;
        justify-content: flex-start;
    }

    .sidebar-logo {
        width: 32px;
        height: 32px;
        border-radius: 8px;
        background: linear-gradient(135deg, var(--accent-blue), var(--accent-violet));
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1rem;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
    }

    .sidebar-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--text-main);
        letter-spacing: -0.02em;
        line-height: 1.2;
    }

    .sidebar-subtitle {
        font-size: 0.7rem;
        color: var(--text-dim);
    }

    .privacy-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.2);
        border-radius: 9999px;
        color: var(--success);
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-bottom: 1rem;
    }

    .privacy-dot {
        width: 5px;
        height: 5px;
        background-color: var(--success);
        border-radius: 50%;
        box-shadow: 0 0 6px var(--success);
    }

    /* Compact Hero Section (Reduced whitespace) */
    .dashboard-hero {
        background: linear-gradient(180deg, rgba(20, 28, 45, 0.7) 0%, rgba(9, 13, 22, 0) 100%);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 1.25rem 1.75rem;
        margin-bottom: 1.25rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: var(--text-main);
        margin-bottom: 0.2rem;
    }

    .hero-subtitle {
        font-size: 0.92rem;
        color: var(--text-dim);
        font-weight: 400;
    }

    /* Polished Metric Cards */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.85rem;
        margin-bottom: 1.5rem;
    }

    @media (max-width: 900px) {
        .metric-grid {
            grid-template-columns: repeat(2, 1fr);
        }
    }

    @media (max-width: 480px) {
        .metric-grid {
            grid-template-columns: 1fr;
        }
    }

    .metric-card {
        background-color: var(--card-bg);
        border: 1px solid var(--border-color);
        border-radius: 10px;
        padding: 1rem 1.25rem;
        transition: all 0.2s ease;
        position: relative;
        overflow: hidden;
    }

    .metric-card:hover {
        border-color: var(--accent-blue);
        transform: translateY(-1px);
        background-color: var(--card-hover);
    }

    .metric-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.35rem;
    }

    .metric-title {
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--text-dim);
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .metric-icon {
        font-size: 0.9rem;
        opacity: 0.8;
    }

    .metric-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: var(--text-main);
        letter-spacing: -0.02em;
    }

    .metric-sub {
        font-size: 0.75rem;
        color: var(--text-dim);
        margin-top: 0.2rem;
    }

    /* Premium Navigation Tabs (Clean underline style, no background highlight) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 32px;
        background-color: transparent;
        padding: 0;
        border-bottom: 1px solid var(--border-color);
        margin-bottom: 1.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        height: 42px;
        background-color: transparent !important;
        border: none !important;
        padding: 0 2px !important;
        color: var(--text-dim) !important;
        font-weight: 500;
        font-size: 0.95rem;
        transition: all 0.2s ease;
        border-radius: 0 !important;
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-main) !important;
    }

    .stTabs [aria-selected="true"] {
        color: var(--accent-blue) !important;
        font-weight: 600;
        border-bottom: 2px solid var(--accent-blue) !important;
    }

    .stTabs [data-baseweb="tab"]:focus {
        outline: none !important;
        box-shadow: none !important;
    }

    /* Suggested research inquiry section */
    .inquiry-card {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 12px 16px;
        border: 1px solid var(--border-color);
        border-radius: 10px;
        background: var(--card-bg);
        margin-bottom: 0.75rem;
    }

    .inquiry-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: var(--text-main);
    }

    .inquiry-sub {
        font-size: 0.8rem;
        color: var(--text-dim);
        margin-top: 1px;
    }

    /* Compact welcome empty state */
    .welcome-empty {
        text-align: center;
        padding: 2.25rem 2rem;
        border: 1px solid var(--border-color);
        border-radius: 12px;
        background: var(--card-bg);
    }

    /* Query composer prominence */
    [data-testid="stChatInput"] {
        border: 1px solid var(--border-color) !important;
        border-radius: 12px !important;
        background-color: var(--card-bg) !important;
        padding: 6px 8px;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: var(--accent-blue) !important;
        box-shadow: 0 0 0 2px rgba(71, 123, 255, 0.2);
    }

    [data-testid="stChatInput"] textarea {
        background-color: transparent !important;
        color: var(--text-main) !important;
        font-size: 0.95rem !important;
        min-height: 52px !important;
    }

    /* Chat Messages */
    .stChatMessage {
        background-color: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 12px !important;
        padding: 1.25rem !important;
        margin-bottom: 1rem !important;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.15);
    }

    /* Citation Cards */
    .citation-wrapper {
        margin-top: 0.85rem;
        padding-top: 0.85rem;
        border-top: 1px solid var(--border-color);
    }

    .citation-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
        gap: 10px;
        margin-top: 6px;
    }

    .citation-card {
        background: rgba(59, 130, 246, 0.04);
        border: 1px solid rgba(59, 130, 246, 0.18);
        border-left: 3px solid var(--accent-blue);
        padding: 10px 12px;
        border-radius: 6px;
        transition: all 0.2s ease;
    }

    .citation-card:hover {
        background: rgba(59, 130, 246, 0.08);
        border-color: rgba(59, 130, 246, 0.35);
    }

    .citation-header {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 600;
        color: var(--accent-blue);
        margin-bottom: 4px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    .citation-snippet {
        font-size: 0.8rem;
        color: var(--text-dim);
        line-height: 1.35;
        font-style: italic;
    }

    /* Buttons & Inputs */
    .stButton > button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1rem !important;
        font-size: 0.88rem !important;
        background-color: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        color: var(--text-dim) !important;
        transition: all 0.18s ease !important;
    }

    .stButton > button:hover {
        color: var(--text-main) !important;
        border-color: var(--accent-blue) !important;
        background-color: var(--card-hover) !important;
    }

    /* Primary action = full-width pill only where it is the main CTA */
    .stButton > button[kind="primary"] {
        background: var(--accent-blue) !important;
        border: none !important;
        color: #fff !important;
        box-shadow: 0 4px 14px rgba(71, 123, 255, 0.28);
    }

    .stButton > button[kind="primary"]:hover {
        opacity: 0.9;
        background: var(--accent-blue) !important;
        color: #fff !important;
    }

    /* Suggested-question buttons: card-style, subtle, not stretched pills */
    .stButton > button[kind="tertiary"] {
        text-align: left !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: flex-start !important;
        gap: 5px !important;
        padding: 12px 14px !important;
        background-color: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
        line-height: 1.4 !important;
        color: var(--text-dim) !important;
        transition: all 0.18s ease !important;
        width: 100%;
    }

    .stButton > button[kind="tertiary"]:hover {
        background-color: var(--card-hover) !important;
        border-color: var(--accent-blue) !important;
        color: var(--text-main) !important;
        transform: translateY(-1px);
    }

    .stButton > button[kind="tertiary"] img {
        margin-bottom: 2px;
    }

    .stTextInput input, .stSelectbox select {
        border-radius: 8px !important;
        border-color: var(--border-color) !important;
        background-color: var(--card-bg) !important;
        color: var(--text-main) !important;
    }

    /* File Uploader (compact, framed) */
    section[data-testid="stFileUploader"] {
        padding: 0.9rem;
        background: var(--card-bg);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        text-align: center;
    }

    section[data-testid="stFileUploader"]:hover {
        border-color: var(--accent-blue);
    }

    /* Document Library items */
    .doc-item {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 7px 10px;
        background: var(--card-bg);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        margin-bottom: 5px;
        font-size: 0.8rem;
    }

    /* Destructive reset button hover */
    section[data-testid="stSidebar"] .stButton:last-of-type > button:hover {
        background: rgba(242, 109, 126, 0.1) !important;
        border-color: var(--danger) !important;
        color: var(--danger) !important;
    }

    .doc-item-name {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        min-width: 0;
        flex: 1;
        display: flex;
        align-items: center;
        gap: 6px;
        font-weight: 500;
        color: var(--text-main);
    }

    .doc-item-name span {
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .doc-item-status {
        flex-shrink: 0;
        font-size: 0.62rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: var(--success);
        display: flex;
        align-items: center;
        gap: 4px;
    }

    .doc-empty {
        display: flex;
        align-items: flex-start;
        gap: 8px;
        padding: 10px;
        background: rgba(21, 31, 50, 0.5);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        margin-bottom: 6px;
    }

    .doc-empty-text {
        font-size: 0.76rem;
        color: var(--text-dim);
        line-height: 1.45;
    }

    .doc-empty-text strong {
        display: block;
        color: var(--text-main);
        font-weight: 600;
        margin-bottom: 2px;
    }

    /* Hide Streamlit Default UI */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    /* header kept visible for sidebar toggle */
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# 3. INITIALIZATION & SESSION STATE
# ----------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_filenames" not in st.session_state:
    st.session_state.uploaded_filenames = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStoreManager(persist_directory="chroma_db")

# ----------------------------------------------------------------------
# 4. COMPACT PROFESSIONAL SIDEBAR
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"""
    <div class="sidebar-brand">
        <div class="sidebar-logo">{icon("cpu", 18, "#ffffff")}</div>
        <div>
            <div class="sidebar-title">SmartDocs AI</div>
            <div class="sidebar-subtitle">Research Workspace</div>
        </div>
    </div>
    <div class="privacy-badge">
        <div class="privacy-dot"></div>
        100% LOCAL • SECURE
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### **Intelligence Engine**")
    selected_model = st.selectbox(
        "Local LLM Model",
        options=["llama3:latest", "qwen2.5:3b", "llama3.2:3b", "phi3:mini", "qwen2.5:7b"],
        index=0,
        help="Local model running via Ollama."
    )

    col_t, col_k = st.columns(2)
    with col_t:
        temperature = st.slider("Temp", 0.0, 1.0, 0.1, 0.05, help="Creativity vs Strictness")
    with col_k:
        top_k = st.slider("Top-K", 1, 8, 4, help="Retrieved Chunks")

    st.divider()
    st.markdown("### **Document Library**")

    # Document Context List (truthful: only docs actually indexed into ChromaDB)
    all_active_docs = st.session_state.uploaded_filenames

    if all_active_docs:
        for doc_name in all_active_docs:
            st.markdown(f"""
            <div class="doc-item">
                <span class="doc-item-name" title="{doc_name}">{icon("file", 13, "var(--accent-blue)")}<span>{doc_name}</span></span>
                <span class="doc-item-status">{icon("shield", 11, "var(--success)")}&nbsp;Indexed</span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="doc-empty">
            <span style="flex-shrink:0; margin-top:1px;">{icon("file", 15, "var(--text-muted)")}</span>
            <span class="doc-empty-text"><strong>Your library is empty</strong><br>Upload research papers to build your private knowledge base.</span>
        </div>
        """, unsafe_allow_html=True)

    with st.expander("Advanced Ingestion Settings", expanded=False):
        chunk_size = st.number_input("Chunk Size", min_value=200, max_value=2000, value=800, step=100)
        chunk_overlap = st.number_input("Overlap", min_value=0, max_value=500, value=150, step=25)

    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Max 200MB each. Processed locally."
    )

    if uploaded_files:
        if st.button("Index Documents", type="primary", use_container_width=True):
            with st.spinner("Extracting & embedding..."):
                processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                all_new_chunks = []
                temp_dir = tempfile.mkdtemp()
                try:
                    for up_file in uploaded_files:
                        temp_path = os.path.join(temp_dir, up_file.name)
                        with open(temp_path, "wb") as f:
                            f.write(up_file.getbuffer())
                        chunks = processor.process_pdf(temp_path)
                        all_new_chunks.extend(chunks)
                        if up_file.name not in st.session_state.uploaded_filenames:
                            st.session_state.uploaded_filenames.append(up_file.name)

                    added_count = st.session_state.vector_store.add_documents(all_new_chunks)
                    st.success(f"Indexed {added_count} fragments!")
                finally:
                    shutil.rmtree(temp_dir, ignore_errors=True)

    # Quick sample paper loader button if empty
    if not st.session_state.uploaded_filenames and os.path.exists("data/sample_research_paper.pdf"):
        if st.button("Load Sample Paper", use_container_width=True):
            try:
                processor = DocumentProcessor(chunk_size=800, chunk_overlap=150)
                chunks = processor.process_pdf("data/sample_research_paper.pdf")
                st.session_state.vector_store.add_documents(chunks)
                st.session_state.uploaded_filenames.append("sample_research_paper.pdf")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()
    doc_count = st.session_state.vector_store.count()

    # Footer Action
    if st.button("Reset Workspace", use_container_width=True):
        st.session_state.vector_store.clear()
        st.session_state.uploaded_filenames = []
        st.session_state.messages = []
        st.rerun()

# ----------------------------------------------------------------------
# 5. INITIALIZE RAG ENGINE
# ----------------------------------------------------------------------
rag_engine = RAGEngine(
    vector_store=st.session_state.vector_store,
    model_name=selected_model,
    temperature=temperature,
    top_k=top_k
)

# ----------------------------------------------------------------------
# 6. POLISHED HERO SECTION & STATISTICS
# ----------------------------------------------------------------------
st.markdown(f"""
<div class="dashboard-hero">
    <div>
        <div class="hero-title">Research Intelligence Workspace</div>
        <div class="hero-subtitle">Ask questions, synthesize literature, and compare findings with exact page citations.</div>
    </div>
    <div style="background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.3); padding: 8px 16px; border-radius: 8px; text-align: right; display: flex; align-items: center; gap: 10px;">
        <span>{icon("lock", 20, "var(--success)")}</span>
        <div style="text-align: left;">
            <div style="font-size: 0.7rem; color: var(--text-dim); text-transform: uppercase; font-weight: 600;">Privacy Mode</div>
            <div style="font-size: 0.85rem; font-weight: 700; color: var(--success);">100% Local Inference</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Polished Metrics Grid (truthful: counts distinct sources actually indexed in ChromaDB)
try:
    _all_records = st.session_state.vector_store._vector_store._collection.get(include=["metadatas"])
    unique_sources = {m.get("source") for m in _all_records.get("metadatas", [])}
    active_docs_count = len(unique_sources)
except Exception:
    active_docs_count = len(st.session_state.uploaded_filenames)
st.markdown(f"""
<div class="metric-grid">
    <div class="metric-card">
        <div class="metric-top">
            <span class="metric-title">Active Documents</span>
            <span class="metric-icon">{icon("file", 15)}</span>
        </div>
        <div class="metric-value">{active_docs_count}</div>
        <div class="metric-sub">Loaded PDFs in workspace</div>
    </div>
    <div class="metric-card">
        <div class="metric-top">
            <span class="metric-title">Vector Fragments</span>
            <span class="metric-icon">{icon("zap", 15)}</span>
        </div>
        <div class="metric-value">{doc_count}</div>
        <div class="metric-sub">Indexed in ChromaDB</div>
    </div>
    <div class="metric-card">
        <div class="metric-top">
            <span class="metric-title">AI Engine</span>
            <span class="metric-icon">{icon("cpu", 15)}</span>
        </div>
        <div class="metric-value" style="font-size: 1.15rem; margin-top: 2px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="{selected_model}">{selected_model}</div>
        <div class="metric-sub">Local Ollama Model</div>
    </div>
    <div class="metric-card">
        <div class="metric-top">
            <span class="metric-title">System Health</span>
            <span class="metric-icon">{icon("shield", 15)}</span>
        </div>
        <div class="metric-value" style="color: var(--success); font-size: 1.2rem; margin-top: 4px; display: flex; align-items: center; gap: 6px;">
            <span style="width: 8px; height: 8px; background: var(--success); border-radius: 50%; display: inline-block;"></span> Active
        </div>
        <div class="metric-sub">Zero Cloud Latency</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# 7. WORKSPACE NAVIGATION TABS (Preserving all 4 tabs & functionality)
# ----------------------------------------------------------------------
tab_qa, tab_summary, tab_compare, tab_inspector = st.tabs([
    "Intelligence Workspace",
    "Paper Summarizer",
    "Cross-Paper Analysis",
    "Vector Inspector"
])

# --- TAB 1: Intelligence Workspace (RAG Chat with Sophisticated Empty State) ---
with tab_qa:
    if not st.session_state.messages:
        if st.session_state.vector_store.count() == 0:
            st.markdown(f"""
            <div class="welcome-empty">
                <div style="margin-bottom: 0.75rem;">{icon("file", 28, "var(--text-dim)")}</div>
                <h3 style="margin-bottom: 0.35rem; font-weight: 600; font-size: 1.15rem;">Welcome to SmartDocs AI</h3>
                <p style="color: var(--text-dim); max-width: 420px; margin: 0 auto; font-size: 0.88rem;">
                    Upload a research PDF in the sidebar (or load the sample paper) to begin asking grounded questions with exact page citations.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Suggested research questions when database is populated
            suggested_questions = [
                ("search", "What was the main objective and core methodology?"),
                ("cpu", "What GPU hardware was used and what was the VRAM consumption?"),
                ("zap", "Which embedding model was used and what is the vector dimensionality?"),
                ("bulb", "What chunk size and overlap parameters were used during ingestion?"),
            ]

            st.markdown(f"""
            <div class="inquiry-card">
                <span>{icon("bulb", 18, "var(--accent-violet)")}</span>
                <div>
                    <div class="inquiry-title">Suggested Research Inquiries</div>
                    <div class="inquiry-sub">Explore your indexed documents with these research questions.</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            c1, c2 = st.columns(2, gap="medium")
            for i, (ic_name, q) in enumerate(suggested_questions):
                key = f"sug_q_{i}"
                col = c1 if i % 2 == 0 else c2
                with col:
                    if st.button(f"{icon_md(ic_name, 16, 'var(--accent-blue)')} {q}",
                                 key=key, use_container_width=True, type="tertiary"):
                        st.session_state.pending_query = q
            st.write("")

    # Chat history display
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                st.markdown('<div class="citation-wrapper"><div style="font-size: 0.72rem; font-weight: 600; color: var(--text-dim); margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.05em;">Verified Source Citations</div><div class="citation-grid">', unsafe_allow_html=True)
                for idx, src in enumerate(msg["sources"], 1):
                    st.markdown(f"""
                    <div class="citation-card">
                        <div class="citation-header">
                            <span>[{idx}] {src['source']}</span>
                            <span style="background: rgba(71, 123, 255, 0.15); padding: 2px 6px; border-radius: 4px; color: var(--accent-blue);">Page {src['page']}</span>
                        </div>
                        <div class="citation-snippet">"{src['preview']}"</div>
                    </div>
                    """, unsafe_allow_html=True)
                st.markdown('</div></div>', unsafe_allow_html=True)

    # Query Input (handles both chat input and suggested query button clicks)
    chat_input_val = st.chat_input("Ask a question about your research papers...")
    prompt = st.session_state.pop("pending_query", None) or chat_input_val

    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            if st.session_state.vector_store.count() == 0:
                warning_msg = "Knowledge base is empty. Please upload a research PDF in the sidebar first."
                st.warning(warning_msg)
                st.session_state.messages.append({"role": "assistant", "content": warning_msg})
            else:
                with st.spinner(f"Analyzing vector context & reasoning with {selected_model}..."):
                    try:
                        result = rag_engine.answer_question(prompt)
                        answer = result["answer"]
                        sources = result["sources"]

                        st.markdown(answer)

                        if sources:
                            st.markdown('<div class="citation-wrapper"><div style="font-size: 0.72rem; font-weight: 600; color: var(--text-dim); margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.05em;">Verified Source Citations</div><div class="citation-grid">', unsafe_allow_html=True)
                            for idx, src in enumerate(sources, 1):
                                st.markdown(f"""
                                <div class="citation-card">
                                    <div class="citation-header">
                                        <span>[{idx}] {src['source']}</span>
                                        <span style="background: rgba(59, 130, 246, 0.15); padding: 2px 6px; border-radius: 4px; color: var(--accent-blue);">Page {src['page']}</span>
                                    </div>
                                    <div class="citation-snippet">"{src['preview']}"</div>
                                </div>
                                """, unsafe_allow_html=True)
                            st.markdown('</div></div>', unsafe_allow_html=True)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        })
                    except Exception as e:
                        st.error(f"Error generating answer: {e}")

# --- TAB 2: Paper Summarizer ---
with tab_summary:
    st.markdown("### **Research Paper Summarizer**")
    st.markdown("Generate structured academic syntheses covering objectives, methodology, findings, and conclusions.")

    available_docs = st.session_state.uploaded_filenames
    if not available_docs and os.path.exists("data/sample_research_paper.pdf"):
        available_docs = ["sample_research_paper.pdf"]

    if not available_docs:
        st.info("No documents found. Upload a research PDF in the sidebar to begin.")
    else:
        target_doc = st.selectbox("Select Target Document", options=available_docs)
        if st.button("Generate Executive Synthesis", type="primary"):
            with st.spinner("Synthesizing document sections with local LLM..."):
                try:
                    summary = rag_engine.summarize_document(target_doc)
                    st.markdown("""
                    <div style="background: var(--card-bg); border: 1px solid var(--border-color); border-radius: 12px; padding: 2rem; margin-top: 1.5rem;">
                        <h3 style="margin-top: 0; color: var(--accent-blue); margin-bottom: 1rem; border-bottom: 1px solid var(--border-color); padding-bottom: 0.75rem;">Executive Summary</h3>
                    """, unsafe_allow_html=True)
                    st.markdown(summary)
                    st.markdown("</div>", unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Summarization error: {e}")

# --- TAB 3: Cross-Paper Analysis ---
with tab_compare:
    st.markdown("### **Cross-Document Comparative Analysis**")
    st.markdown("Contrast methodologies, architectures, and results between two research papers side-by-side.")

    if len(available_docs) < 2:
        st.info("Upload at least 2 PDF documents in the sidebar to enable comparative analysis.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            paper_a = st.selectbox("Primary Document (A)", options=available_docs, index=0)
        with col2:
            paper_b = st.selectbox("Comparison Document (B)", options=available_docs, index=1)

        compare_topic = st.text_input(
            "Comparative Focus / Topic",
            value="Methodology, Architecture, and Experimental Results"
        )

        if st.button("Run Contrastive Analysis", type="primary"):
            with st.spinner("Analyzing comparative evidence across both documents..."):
                try:
                    comparison = rag_engine.compare_documents(paper_a, paper_b, topic=compare_topic)
                    st.markdown("""
                    <div style="background: var(--card-bg); border: 1px solid var(--border-color); border-radius: 12px; padding: 2rem; margin-top: 1.5rem;">
                        <h3 style="margin-top: 0; color: var(--accent-blue); margin-bottom: 1rem; border-bottom: 1px solid var(--border-color); padding-bottom: 0.75rem;">Comparative Analysis Report</h3>
                    """, unsafe_allow_html=True)
                    st.markdown(comparison)
                    st.markdown("</div>", unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Comparison error: {e}")

# --- TAB 4: Vector Space Inspector ---
with tab_inspector:
    st.markdown("### **ChromaDB Vector Space Inspector**")
    st.markdown("Audit raw chunk embeddings, document metadata, and similarity cosine distance scores.")

    c_query, c_k = st.columns([3, 1])
    with c_query:
        inspect_query = st.text_input("Test Retrieval Query", value="system architecture and dense embeddings")
    with c_k:
        inspect_k = st.number_input("Top-K Chunks", min_value=1, max_value=10, value=4)

    if st.button("Execute Semantic Audit", type="primary"):
        with st.spinner("Querying Chroma vector store..."):
            results = st.session_state.vector_store.similarity_search_with_score(inspect_query, k=inspect_k)
            st.markdown(f"<div style='margin: 1rem 0; font-weight: 600; color: var(--text-dim);'>Retrieved <span style='color: var(--accent-blue);'>{len(results)}</span> semantic fragments for query: <i>'{inspect_query}'</i></div>", unsafe_allow_html=True)

            for rank, (doc, score) in enumerate(results, 1):
                with st.expander(f"Rank {rank} | Source: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')} | Distance Score: {score:.4f}", expanded=(rank==1)):
                    st.markdown(f"**Chunk ID:** `{doc.metadata.get('chunk_id')}`")
                    st.code(doc.page_content, language="text")
