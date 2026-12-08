"""HealthTrack AI - Futuristic ML + RAG + Groq dashboard."""

import streamlit as st

from database import (
    initialize_database,
    save_prediction,
    get_recent_predictions
)
from predictor import predict_conditions
from groq_rag import generate_rag_answer


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="HealthTrack AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

initialize_database()


# ==========================================================
# HELPER: FIX STREAMLIT MARKDOWN BUG
# ==========================================================
# Collapses newlines and extra spaces so Markdown doesn't
# mistakenly render HTML/SVGs as raw code blocks.

def render_html(html_content):
    st.markdown(" ".join(html_content.split()), unsafe_allow_html=True)


# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
    --bg: #030814;
    --panel-blue: #071B34;
    --panel-blue-2: #041226;
    --panel-purple: #0F0B29;
    --panel-purple-2: #080520;
    --cyan: #2ADFFF;
    --cyan-soft: #52E7FF;
    --blue: #167DFF;
    --purple: #923DFF;
    --violet: #B89AFF;
    --text: #F0F6FF;
    --muted: #9DB2CC;
    --muted-2: #7B92B0;
    --border-blue: rgba(42, 180, 255, 0.75);
    --border-purple: rgba(150, 90, 255, 0.80);
    --glow-blue: 0 0 24px rgba(0, 160, 255, 0.28), inset 0 0 30px rgba(0, 130, 255, 0.05);
    --glow-purple: 0 0 24px rgba(140, 70, 255, 0.28), inset 0 0 30px rgba(140, 70, 255, 0.05);
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, sans-serif;
    color: var(--text);
    -webkit-font-smoothing: antialiased;
}

.stApp {
    background:
        radial-gradient(ellipse 60% 40% at 10% 0%, rgba(0, 133, 255, 0.16), transparent 60%),
        radial-gradient(ellipse 60% 40% at 95% 5%, rgba(128, 40, 255, 0.14), transparent 60%),
        radial-gradient(ellipse 60% 40% at 50% 100%, rgba(0, 180, 255, 0.06), transparent 60%),
        var(--bg);
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {
    visibility: hidden;
    height: 0;
}

.block-container {
    max-width: 1480px;
    padding: 1rem 1.5rem 3rem 1.5rem;
}

::selection { background: rgba(42, 223, 255, 0.25); }

/* ============ NAVBAR ============ */

.navbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    padding: 14px 22px;
    margin-bottom: 16px;
    border-bottom: 1px solid rgba(42, 180, 255, 0.22);
    background: linear-gradient(180deg, rgba(3, 8, 20, 0.95), rgba(3, 8, 20, 0.75));
    backdrop-filter: blur(6px);
}

.nav-left {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-shrink: 0;
}

.nav-logo {
    width: 36px;
    height: 36px;
    filter: drop-shadow(0 0 8px rgba(42, 223, 255, 0.7));
}

.nav-brand {
    font-size: 22px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.5px;
}

.nav-brand span {
    color: var(--cyan);
    text-shadow: 0 0 12px rgba(42, 223, 255, 0.55);
}

.nav-items {
    display: flex;
    gap: 26px;
    flex: 1;
    justify-content: center;
    flex-wrap: wrap;
}

.nav-item {
    display: flex;
    align-items: center;
    gap: 7px;
    color: #BFD3EC;
    font-size: 12.5px;
    font-weight: 500;
    white-space: nowrap;
}

.nav-item-icon {
    color: var(--cyan);
    font-size: 13px;
    opacity: 0.9;
}

.nav-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 15px;
    border-radius: 999px;
    border: 1px solid rgba(42, 180, 255, 0.5);
    background: rgba(10, 50, 100, 0.35);
    color: #CFE6FF;
    font-size: 12px;
    font-weight: 600;
    white-space: nowrap;
}

.nav-badge-emoji {
    color: #FFD84A;
    font-size: 13px;
    filter: drop-shadow(0 0 6px rgba(255, 216, 74, 0.7));
}

/* ============ HERO ============ */

.hero {
    position: relative;
    overflow: hidden;
    min-height: 300px;
    padding: 40px 46px 38px;
    margin-bottom: 16px;
    border-radius: 24px;
    border: 1.5px solid rgba(42, 190, 255, 0.85);
    background:
        radial-gradient(circle at 78% 48%, rgba(0, 137, 255, 0.28), transparent 34%),
        radial-gradient(circle at 15% 15%, rgba(20, 100, 220, 0.18), transparent 40%),
        linear-gradient(115deg, #071F3F 0%, #0A1830 52%, #140E36 100%);
    box-shadow:
        0 0 30px rgba(0, 153, 255, 0.28),
        0 0 80px rgba(0, 100, 255, 0.12),
        inset 0 0 40px rgba(0, 150, 255, 0.06);
}

.hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background:
        linear-gradient(90deg, transparent 55%, rgba(18, 125, 255, 0.10)),
        repeating-linear-gradient(45deg, transparent 0 40px, rgba(30, 90, 180, 0.03) 40px 41px);
    pointer-events: none;
}

.hero-content {
    position: relative;
    z-index: 2;
    max-width: 62%;
}

.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    color: #4EE6FF;
    border: 1px solid rgba(30, 204, 255, 0.65);
    border-radius: 999px;
    padding: 7px 14px;
    background: rgba(0, 160, 255, 0.14);
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 2px;
    box-shadow: 0 0 14px rgba(42, 200, 255, 0.22);
}

.hero-tag::before {
    content: "✦";
    font-size: 11px;
    color: var(--cyan);
}

.hero h1 {
    color: #F4F8FF;
    font-size: clamp(38px, 4.6vw, 62px);
    font-weight: 900;
    letter-spacing: -2px;
    line-height: 1.05;
    margin: 16px 0 12px 0;
}

.hero h1 span {
    color: var(--cyan);
    text-shadow:
        0 0 18px rgba(42, 223, 255, 0.75),
        0 0 40px rgba(42, 223, 255, 0.4);
}

.hero p {
    color: #BCD3EE;
    font-size: 14.5px;
    line-height: 1.7;
    margin: 0;
    max-width: 640px;
}

.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 20px;
}

.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    border: 1px solid rgba(40, 192, 255, 0.42);
    background: rgba(0, 130, 220, 0.12);
    border-radius: 999px;
    padding: 8px 15px;
    color: #D6ECFF;
    font-size: 12px;
    font-weight: 500;
}

.hero-pill-icon {
    color: var(--cyan);
    font-size: 12px;
}

.hero-art {
    position: absolute;
    right: 0;
    top: 0;
    width: 52%;
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    padding-right: 20px;
    z-index: 1;
    pointer-events: none;
}

.hero-art svg {
    width: 100%;
    height: auto;
    max-height: 320px;
}

/* ============ NOTICE ============ */

.notice {
    display: flex;
    align-items: center;
    gap: 14px;
    margin: 14px 0 22px;
    padding: 14px 20px;
    border-radius: 14px;
    border: 1px solid rgba(255, 179, 50, 0.75);
    background: linear-gradient(90deg, #251A0E 0%, #1A1922 60%, #181A26 100%);
    box-shadow: 0 0 22px rgba(255, 166, 40, 0.10);
    color: #FFD48A;
    font-size: 12.5px;
    line-height: 1.65;
}

.notice strong { color: #FFE4A8; }

.notice-icon {
    flex-shrink: 0;
    width: 30px;
    height: 30px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 8px;
    color: #FFB43C;
    font-size: 18px;
    filter: drop-shadow(0 0 6px rgba(255, 180, 60, 0.6));
}

/* ============ BORDERED CONTAINERS = (the main cards) ============ */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background:
        radial-gradient(circle at 95% 8%, rgba(0, 170, 255, 0.15), transparent 42%),
        radial-gradient(circle at 0% 100%, rgba(0, 90, 200, 0.10), transparent 45%),
        linear-gradient(150deg, #081E38 0%, #050F22 100%);
    border: 1.5px solid var(--border-blue);
    border-radius: 22px;
    padding: 22px 24px;
    box-shadow: var(--glow-blue);
}

/* Purple variant for RAG card */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.marker-purple) {
    background:
        radial-gradient(circle at 10% 8%, rgba(145, 70, 255, 0.22), transparent 42%),
        radial-gradient(circle at 100% 100%, rgba(90, 40, 200, 0.15), transparent 45%),
        linear-gradient(150deg, #130E30 0%, #070520 100%);
    border: 1.5px solid var(--border-purple);
    box-shadow: var(--glow-purple);
}

/* Marker helper - hidden */
.marker-purple, .marker-blue {
    display: none;
}

/* ============ CARD HEADER ============ */

.card-kicker {
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2.5px;
    color: var(--cyan);
    margin-bottom: 12px;
    text-transform: uppercase;
}

:has(.marker-purple) .card-kicker {
    color: var(--violet);
}

.card-title-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 6px;
}

.card-icon-wrap {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: rgba(0, 120, 220, 0.18);
    border: 1px solid rgba(42, 180, 255, 0.35);
    filter: drop-shadow(0 0 8px rgba(42, 200, 255, 0.35));
}

:has(.marker-purple) .card-icon-wrap {
    background: rgba(120, 60, 220, 0.18);
    border-color: rgba(150, 90, 255, 0.40);
    filter: drop-shadow(0 0 8px rgba(150, 90, 255, 0.4));
}

.card-title {
    color: #F4F7FF;
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.5px;
    line-height: 1.2;
}

.card-desc {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.55;
    margin-bottom: 8px;
    max-width: 90%;
}

.card-art {
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 180px;
    padding: 8px;
}

.card-art svg {
    width: 100%;
    height: auto;
    max-width: 210px;
    filter: drop-shadow(0 0 12px rgba(42, 200, 255, 0.35));
}

/* ============ TEXT INPUTS ============ */

.stTextArea textarea {
    background: rgba(2, 10, 24, 0.85) !important;
    color: #F1F6FF !important;
    border: 1px solid rgba(40, 150, 220, 0.55) !important;
    border-radius: 12px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 13.5px !important;
    padding: 13px 15px !important;
    transition: all 0.18s ease !important;
    box-shadow: inset 0 0 12px rgba(0, 100, 200, 0.06) !important;
}

.stTextArea textarea::placeholder {
    color: #6E85A3 !important;
}

.stTextArea textarea:focus {
    border-color: var(--cyan) !important;
    box-shadow:
        0 0 16px rgba(42, 223, 255, 0.28),
        inset 0 0 12px rgba(0, 150, 255, 0.08) !important;
    outline: none !important;
}

.stTextArea label p {
    color: #D8E9FF !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    letter-spacing: 0.2px !important;
}

:has(.marker-purple) .stTextArea textarea {
    border-color: rgba(150, 90, 255, 0.55) !important;
}

:has(.marker-purple) .stTextArea textarea:focus {
    border-color: var(--purple) !important;
    box-shadow:
        0 0 16px rgba(150, 90, 255, 0.30),
        inset 0 0 12px rgba(120, 60, 220, 0.10) !important;
}

/* ============ BUTTONS ============ */

.stButton > button {
    width: 100%;
    min-height: 48px;
    color: white !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    letter-spacing: 0.1px !important;
    border: 1px solid rgba(120, 200, 255, 0.25) !important;
    border-radius: 12px !important;
    background: linear-gradient(95deg, #0AC5E8 0%, #155EEB 55%, #9635EF 100%) !important;
    box-shadow:
        0 4px 20px rgba(24, 130, 255, 0.30),
        inset 0 1px 0 rgba(255, 255, 255, 0.15) !important;
    transition: all 0.22s ease !important;
}

.stButton > button:hover {
    box-shadow:
        0 6px 26px rgba(24, 179, 255, 0.55),
        0 0 22px rgba(150, 60, 255, 0.30) !important;
    transform: translateY(-1.5px);
    border-color: rgba(88, 230, 255, 0.6) !important;
}

.stButton > button:focus:not(:active) {
    border-color: rgba(88, 230, 255, 0.8) !important;
    box-shadow:
        0 0 0 3px rgba(42, 223, 255, 0.20),
        0 6px 26px rgba(24, 130, 255, 0.4) !important;
}

/* Secondary button (Save report, etc) */

.stButton > button[kind="secondary"] {
    background: linear-gradient(180deg, rgba(10, 35, 65, 0.95), rgba(5, 20, 42, 0.95)) !important;
    border: 1px solid rgba(42, 180, 255, 0.45) !important;
    color: #CFE6FF !important;
    box-shadow: 0 0 14px rgba(0, 130, 220, 0.18) !important;
    min-height: 42px;
    font-size: 13px !important;
}

.stButton > button[kind="secondary"]:hover {
    border-color: var(--cyan) !important;
    color: white !important;
    box-shadow: 0 0 20px rgba(42, 200, 255, 0.35) !important;
}

/* ============ RESULT CARDS ============ */

.result-heading {
    color: #EAF5FF;
    font-size: 15px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin: 18px 0 8px 0;
    text-transform: uppercase;
}

.result-heading::before {
    content: "✦ ";
    color: var(--cyan);
}

.result-card {
    border: 1px solid rgba(53, 168, 255, 0.35);
    border-radius: 12px;
    padding: 12px 14px;
    margin: 10px 0 6px;
    background: rgba(4, 22, 44, 0.65);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    transition: all 0.18s ease;
}

.result-card:hover {
    border-color: rgba(42, 223, 255, 0.65);
    box-shadow: 0 0 14px rgba(42, 180, 255, 0.15);
}

.result-name {
    color: #EAF5FF;
    font-size: 14px;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 10px;
}

.result-rank {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    border-radius: 6px;
    background: rgba(0, 140, 240, 0.20);
    color: var(--cyan);
    font-size: 11px;
    font-weight: 800;
}

.result-score {
    color: var(--cyan);
    font-size: 15px;
    font-weight: 800;
    text-shadow: 0 0 10px rgba(42, 223, 255, 0.4);
    white-space: nowrap;
}

/* Progress bar */

.stProgress > div > div {
    background: rgba(20, 43, 72, 0.9) !important;
    height: 6px !important;
    border-radius: 999px !important;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg, #0ACDF5 0%, #155EEB 55%, #9635EF 100%) !important;
    box-shadow: 0 0 10px rgba(42, 200, 255, 0.4) !important;
    border-radius: 999px !important;
}

/* ============ SOURCES ============ */

.source-card {
    padding: 12px 14px;
    margin: 8px 0;
    border-radius: 11px;
    background: rgba(20, 20, 50, 0.65);
    border: 1px solid rgba(151, 106, 255, 0.35);
    transition: all 0.18s ease;
}

.source-card:hover {
    border-color: rgba(184, 154, 255, 0.65);
    box-shadow: 0 0 14px rgba(150, 90, 255, 0.18);
}

.source-card b {
    color: #E7DDFF;
    font-size: 13px;
}

.source-card a {
    color: var(--cyan) !important;
    text-decoration: none !important;
    font-size: 12px;
    font-weight: 600;
}

.source-card a:hover {
    text-shadow: 0 0 8px rgba(42, 223, 255, 0.6);
}

/* ============ EXPANDER ============ */

div[data-testid="stExpander"] {
    background: linear-gradient(150deg, #081D38 0%, #050F22 100%);
    border: 1.5px solid rgba(42, 180, 255, 0.55) !important;
    border-radius: 16px !important;
    box-shadow: 0 0 18px rgba(0, 150, 240, 0.15);
}

div[data-testid="stExpander"] summary {
    font-weight: 700 !important;
    font-size: 13px !important;
    color: #CFE6FF !important;
    padding: 12px 18px !important;
    border-radius: 16px !important;
}

div[data-testid="stExpander"] summary:hover {
    color: var(--cyan) !important;
}

/* ============ HISTORY PANEL ============ */

.history-shell {
    margin-top: 4px;
    margin-bottom: 12px;
    padding: 22px 26px;
    border-radius: 20px;
    border: 1.5px solid rgba(42, 180, 255, 0.70);
    background:
        radial-gradient(ellipse 60% 100% at 80% 100%, rgba(0, 115, 255, 0.22), transparent 55%),
        radial-gradient(ellipse 60% 100% at 0% 50%, rgba(0, 100, 220, 0.10), transparent 55%),
        linear-gradient(120deg, #08203D 0%, #051028 100%);
    box-shadow:
        0 0 22px rgba(0, 135, 255, 0.20),
        inset 0 0 30px rgba(0, 130, 255, 0.05);
    display: flex;
    align-items: center;
    gap: 24px;
    overflow: hidden;
    position: relative;
}

.history-shell-content {
    flex: 1;
    min-width: 0;
}

.history-kicker {
    color: var(--cyan);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2.5px;
    margin-bottom: 8px;
}

.history-kicker::before {
    content: "◷ ";
    margin-right: 2px;
}

.history-title {
    color: #F3F7FF;
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin-bottom: 4px;
}

.history-caption {
    color: #AFC7E4;
    font-size: 12.5px;
}

.history-art {
    flex-shrink: 0;
    width: 42%;
    max-width: 460px;
}

.history-art svg {
    width: 100%;
    height: auto;
    filter: drop-shadow(0 0 10px rgba(42, 200, 255, 0.35));
}

/* Report card */

.report-card {
    background: rgba(4, 22, 44, 0.65);
    border: 1px solid rgba(42, 180, 255, 0.28);
    border-radius: 13px;
    padding: 16px 18px;
    margin: 10px 0;
    transition: all 0.18s ease;
}

.report-card:hover {
    border-color: rgba(42, 200, 255, 0.55);
    box-shadow: 0 0 14px rgba(0, 140, 220, 0.15);
}

.report-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
}

.report-id {
    color: #EAF5FF;
    font-size: 14px;
    font-weight: 800;
}

.report-date {
    color: var(--muted-2);
    font-size: 11.5px;
}

.report-symptoms {
    color: #BCD3EE;
    font-size: 12.5px;
    padding-bottom: 10px;
    margin-bottom: 8px;
    border-bottom: 1px dashed rgba(42, 180, 255, 0.18);
}

.report-symptoms b { color: #D9E8FA; }

.report-item {
    display: flex;
    justify-content: space-between;
    padding: 3px 0;
    font-size: 12.5px;
    color: #C9DAED;
}

.report-item span:last-child {
    color: var(--cyan);
    font-weight: 700;
}

/* Empty state */

.empty-state {
    background: rgba(4, 22, 44, 0.55);
    border: 1px dashed rgba(42, 180, 255, 0.30);
    border-radius: 12px;
    padding: 26px 20px;
    text-align: center;
    color: var(--muted);
    font-size: 13px;
    line-height: 1.6;
}

.empty-icon {
    font-size: 26px;
    margin-bottom: 8px;
    opacity: 0.55;
}

/* ============ ALERTS ============ */

div[data-testid="stAlert"] {
    border-radius: 11px !important;
    border: 1px solid rgba(42, 180, 255, 0.30) !important;
    font-size: 13px;
    background: rgba(4, 22, 44, 0.7);
}

/* ============ DIVIDER ============ */

hr {
    border: none;
    border-top: 1px solid rgba(42, 180, 255, 0.15);
    margin: 22px 0;
}

/* ============ SPINNER ============ */

.stSpinner > div {
    border-top-color: var(--cyan) !important;
}

/* ============ CAPTION ============ */

[data-testid="stCaptionContainer"] {
    color: var(--muted-2) !important;
    font-size: 11.5px !important;
}

/* ============ FOOTER ============ */

.footer {
    text-align: center;
    padding: 30px 0 8px;
    color: #7A93B2;
    font-size: 11.5px;
    letter-spacing: 1px;
    line-height: 1.9;
}

.footer span {
    color: var(--cyan);
    font-weight: 700;
    text-shadow: 0 0 8px rgba(42, 223, 255, 0.5);
}

/* ============ RESPONSIVE ============ */

@media (max-width: 1100px) {
    .hero-art { width: 46%; opacity: 0.75; }
    .hero-content { max-width: 65%; }
    .nav-items { display: none; }
}

@media (max-width: 900px) {
    .hero { padding: 28px 24px; }
    .hero-content { max-width: 100%; }
    .hero-art { opacity: 0.14; width: 70%; right: -8%; }
    .hero h1 { font-size: 34px; }
    .navbar { flex-wrap: wrap; gap: 12px; padding: 12px 16px; }
    .history-art { display: none; }
    .history-shell { padding: 20px; }
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# SVG ASSETS
# ==========================================================

heart_logo_svg = """
<svg viewBox="0 0 44 44" xmlns="http://www.w3.org/2000/svg">
  <path d="M 22 38 C 12 30 4 30 4 20 C 4 14 10 11 15 14 L 22 20 L 29 14 C 34 11 40 14 40 20 C 40 30 32 30 22 38 Z"
        fill="none" stroke="#2ADFFF" stroke-width="2.2" stroke-linejoin="round"/>
  <path d="M 9 23 L 15 23 L 17 19 L 21 28 L 23 21 L 25 23 L 35 23"
        fill="none" stroke="#2ADFFF" stroke-width="1.6"
        stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

hero_art_svg = """
<svg viewBox="0 0 750 420" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid meet">
  <defs>
    <filter id="aG" x="-50%" y="-50%" width="200%" height="200%">
      <feGaussianBlur stdDeviation="3" result="b"/>
      <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
    <filter id="aGS" x="-50%" y="-50%" width="200%" height="200%">
      <feGaussianBlur stdDeviation="8" result="b"/>
      <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
    <radialGradient id="bodyAura" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#2ADFFF" stop-opacity="0.25"/>
      <stop offset="100%" stop-color="#2ADFFF" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="heartAura" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#FF2A55" stop-opacity="0.8"/>
      <stop offset="100%" stop-color="#FF2A55" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="bodyFill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#2CBEFF" stop-opacity="0.35"/>
      <stop offset="100%" stop-color="#0D4A8C" stop-opacity="0.05"/>
    </linearGradient>
  </defs>

  <!-- Pulse line left -->
  <g filter="url(#aG)" opacity="0.95">
    <path d="M 0 210 L 128 210 L 148 210 L 162 180 L 180 240 L 195 155 L 210 210 L 232 210"
          fill="none" stroke="#2ADFFF" stroke-width="2.4"/>
  </g>

  <!-- Right side short pulse line -->
  <g filter="url(#aG)" opacity="0.9">
    <path d="M 435 210 L 500 210" fill="none" stroke="#2ADFFF" stroke-width="2.4"/>
  </g>

  <!-- Body Aura -->
  <ellipse cx="335" cy="220" rx="160" ry="210" fill="url(#bodyAura)"/>

  <!-- Holographic Human Body -->
  <g transform="translate(335, 160)">
    <!-- Scanning Rings -->
    <ellipse cx="0" cy="60" rx="100" ry="12" fill="none" stroke="#4ADFFF" stroke-width="2" opacity="0.6" filter="url(#aG)"/>
    <ellipse cx="0" cy="-20" rx="120" ry="15" fill="none" stroke="#4ADFFF" stroke-width="1" opacity="0.3" filter="url(#aG)"/>

    <!-- Head -->
    <circle cx="0" cy="-100" r="24" fill="url(#bodyFill)" stroke="#4ADFFF" stroke-width="2" filter="url(#aG)"/>
    <circle cx="0" cy="-100" r="16" fill="none" stroke="#4ADFFF" stroke-width="1" opacity="0.6"/>
    <line x1="0" y1="-124" x2="0" y2="-76" stroke="#4ADFFF" stroke-width="1" opacity="0.5"/>
    <line x1="-24" y1="-100" x2="24" y2="-100" stroke="#4ADFFF" stroke-width="1" opacity="0.5"/>

    <!-- Body Outline -->
    <path d="M -12 -76
             C -30 -76 -45 -60 -50 -30
             L -60 20
             L -50 50
             L -40 50
             L -45 10
             L -30 -10
             L -28 40
             L -35 110
             L -30 180
             L -15 180
             L -10 110
             L 0 80
             L 10 110
             L 15 180
             L 30 180
             L 35 110
             L 28 40
             L 30 -10
             L 45 10
             L 40 50
             L 50 50
             L 60 20
             L 50 -30
             C 45 -60 30 -76 12 -76
             Z" 
          fill="url(#bodyFill)" stroke="#4ADFFF" stroke-width="2" stroke-linejoin="round" filter="url(#aG)"/>

    <!-- Mesh Lines (Horizontal) -->
    <g stroke="#4ADFFF" fill="none" stroke-width="1" opacity="0.4">
      <path d="M -46 -40 Q 0 -30 46 -40"/>
      <path d="M -48 -20 Q 0 -10 48 -20"/>
      <path d="M -48 0 Q 0 10 48 0"/>
      <path d="M -42 20 Q 0 30 42 20"/>
      <path d="M -32 40 Q 0 50 32 40"/>
      <path d="M -30 70 Q 0 80 30 70"/>
      <path d="M -33 100 Q 0 110 33 100"/>
      <path d="M -33 130 Q 0 140 33 130"/>
      <path d="M -30 160 Q 0 170 30 160"/>
    </g>

    <!-- Mesh Lines (Vertical) -->
    <g stroke="#4ADFFF" fill="none" stroke-width="1" opacity="0.4">
      <path d="M -20 -60 L -20 80"/>
      <path d="M 20 -60 L 20 80"/>
      <path d="M 0 -60 L 0 80" stroke-width="1.5" opacity="0.6"/>
      <path d="M -45 10 L -55 45"/>
      <path d="M 45 10 L 55 45"/>
      <path d="M -22 110 L -20 170"/>
      <path d="M 22 110 L 20 170"/>
    </g>

    <!-- Nervous System / Nodes -->
    <g fill="#4ADFFF" filter="url(#aG)">
      <circle cx="0" cy="-100" r="3"/>
      <circle cx="-20" cy="-50" r="2"/>
      <circle cx="20" cy="-50" r="2"/>
      <circle cx="0" cy="-30" r="2"/>
      <circle cx="-30" cy="0" r="2"/>
      <circle cx="30" cy="0" r="2"/>
      <circle cx="0" cy="30" r="2"/>
      <circle cx="-15" cy="80" r="2"/>
      <circle cx="15" cy="80" r="2"/>
      <circle cx="-20" cy="130" r="2"/>
      <circle cx="20" cy="130" r="2"/>
    </g>

    <!-- Heart -->
    <g transform="translate(0, -30)" filter="url(#aGS)">
      <circle cx="0" cy="0" r="40" fill="url(#heartAura)"/>
      <path d="M 0 12 C -16 -8 -38 8 -16 30 L 0 46 L 16 30 C 38 8 16 -8 0 12 Z" fill="#FF2A55"/>
      <path d="M 0 12 C -8 4 -16 10 -8 18 L 0 24 L 8 18 C 16 10 8 4 0 12 Z" fill="#FFB3C6"/>
      <circle cx="0" cy="18" r="4" fill="#FFFFFF" filter="url(#aGS)"/>
    </g>

    <!-- Lungs -->
    <g fill="#FF2A55" opacity="0.5" filter="url(#aG)">
      <path d="M -15 -10 C -25 -10 -30 5 -25 20 C -20 30 -10 20 -12 10 C -14 0 -10 -5 -15 -10 Z" />
      <path d="M 15 -10 C 25 -10 30 5 25 20 C 20 30 10 20 12 10 C 14 0 10 -5 15 -10 Z" />
    </g>
  </g>

  <!-- Icons (Hex Cross, Pill, Medkit, DNA, Droplet) -->
  <g transform="translate(518, 58)" filter="url(#aGS)">
    <polygon points="50,0 100,29 100,86 50,115 0,86 0,29" fill="rgba(10, 60, 130, 0.72)" stroke="#4AD5FF" stroke-width="2"/>
    <rect x="42" y="30" width="16" height="55" rx="2" fill="#4AD5FF"/>
    <rect x="22" y="50" width="56" height="16" rx="2" fill="#4AD5FF"/>
  </g>

  <g transform="translate(472, 182) rotate(-35)" filter="url(#aG)">
    <rect x="-30" y="-13" width="60" height="26" rx="13" fill="rgba(10, 60, 130, 0.6)" stroke="#4AD5FF" stroke-width="2"/>
    <line x1="0" y1="-13" x2="0" y2="13" stroke="#4AD5FF" stroke-width="2"/>
  </g>

  <g transform="translate(512, 250)" filter="url(#aG)">
    <rect x="0" y="14" width="58" height="44" rx="6" fill="rgba(10, 60, 130, 0.65)" stroke="#4AD5FF" stroke-width="2"/>
    <path d="M 19 14 L 19 5 Q 19 0 23 0 L 35 0 Q 39 0 39 5 L 39 14" stroke="#4AD5FF" fill="none" stroke-width="2"/>
    <rect x="25" y="27" width="8" height="20" fill="#4AD5FF"/>
    <rect x="19" y="33" width="20" height="8" fill="#4AD5FF"/>
  </g>

  <g transform="translate(605, 128)" filter="url(#aG)">
    <path d="M 0 0 Q 25 15 0 30 Q -25 45 0 60 Q 25 75 0 90" stroke="#4AD5FF" fill="none" stroke-width="2"/>
    <path d="M 20 0 Q -5 15 20 30 Q 45 45 20 60 Q -5 75 20 90" stroke="#4AD5FF" fill="none" stroke-width="2"/>
    <line x1="3" y1="15" x2="17" y2="15" stroke="#4AD5FF" stroke-width="1.5"/>
    <line x1="3" y1="45" x2="17" y2="45" stroke="#4AD5FF" stroke-width="1.5"/>
    <line x1="3" y1="75" x2="17" y2="75" stroke="#4AD5FF" stroke-width="1.5"/>
  </g>

  <g transform="translate(658, 288)" filter="url(#aG)">
    <path d="M 12 0 Q 26 18 26 30 Q 26 42 12 42 Q -2 42 -2 30 Q -2 18 12 0 Z" fill="rgba(40, 80, 180, 0.5)" stroke="#4AD5FF" stroke-width="2"/>
  </g>
</svg>
"""

body_figure_svg = """
<svg viewBox="0 0 220 300" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="bodyG">
      <feGaussianBlur stdDeviation="2" result="b"/>
      <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
    <filter id="bodyGS">
      <feGaussianBlur stdDeviation="5" result="b"/>
      <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
    <radialGradient id="heartG" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#FF2A55" stop-opacity="0.9"/>
      <stop offset="100%" stop-color="#FF2A55" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="bodyFill2" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#2CBEFF" stop-opacity="0.3"/>
      <stop offset="100%" stop-color="#0D4A8C" stop-opacity="0.05"/>
    </linearGradient>
  </defs>
  <g transform="translate(110, 150)">
    <ellipse cx="0" cy="50" rx="70" ry="10" fill="none" stroke="#4ADFFF" stroke-width="1.5" opacity="0.5" filter="url(#bodyG)"/>
    <ellipse cx="0" cy="-30" rx="85" ry="12" fill="none" stroke="#4ADFFF" stroke-width="1" opacity="0.2" filter="url(#bodyG)"/>

    <!-- Head -->
    <circle cx="0" cy="-90" r="18" fill="url(#bodyFill2)" stroke="#4ADFFF" stroke-width="1.5" filter="url(#bodyG)"/>
    <circle cx="0" cy="-90" r="12" fill="none" stroke="#4ADFFF" stroke-width="1" opacity="0.5"/>
    <line x1="0" y1="-108" x2="0" y2="-72" stroke="#4ADFFF" stroke-width="1" opacity="0.5"/>
    <line x1="-18" y1="-90" x2="18" y2="-90" stroke="#4ADFFF" stroke-width="1" opacity="0.5"/>

    <!-- Body Outline -->
    <path d="M -10 -72
             C -22 -72 -32 -60 -35 -35
             L -42 0
             L -35 20
             L -28 20
             L -32 -10
             L -22 -25
             L -20 10
             L -25 70
             L -20 140
             L -10 140
             L -8 70
             L 0 50
             L 8 70
             L 10 140
             L 20 140
             L 25 70
             L 20 10
             L 22 -25
             L 32 -10
             L 28 20
             L 35 20
             L 42 0
             L 35 -35
             C 32 -60 22 -72 10 -72
             Z" 
          fill="url(#bodyFill2)" stroke="#4ADFFF" stroke-width="1.5" stroke-linejoin="round" filter="url(#bodyG)"/>

    <!-- Mesh -->
    <g stroke="#4ADFFF" fill="none" stroke-width="0.8" opacity="0.4">
      <path d="M -32 -45 Q 0 -35 32 -45"/>
      <path d="M -34 -25 Q 0 -15 34 -25"/>
      <path d="M -34 -5 Q 0 5 34 -5"/>
      <path d="M -28 15 Q 0 25 28 15"/>
      <path d="M -22 35 Q 0 45 22 35"/>
      <path d="M -22 60 Q 0 70 22 60"/>
      <path d="M -23 85 Q 0 95 23 85"/>
      <path d="M -23 110 Q 0 120 23 110"/>
      <path d="M -18 130 Q 0 140 18 130"/>
      
      <path d="M -15 -60 L -15 50"/>
      <path d="M 15 -60 L 15 50"/>
      <path d="M 0 -60 L 0 50" stroke-width="1" opacity="0.6"/>
      <path d="M -32 -10 L -40 15"/>
      <path d="M 32 -10 L 40 15"/>
      <path d="M -15 70 L -12 130"/>
      <path d="M 15 70 L 12 130"/>
    </g>

    <!-- Nodes -->
    <g fill="#4ADFFF" filter="url(#bodyG)">
      <circle cx="0" cy="-90" r="2.5"/>
      <circle cx="-15" cy="-50" r="1.5"/>
      <circle cx="15" cy="-50" r="1.5"/>
      <circle cx="0" cy="-30" r="1.5"/>
      <circle cx="-22" cy="0" r="1.5"/>
      <circle cx="22" cy="0" r="1.5"/>
      <circle cx="0" cy="20" r="1.5"/>
      <circle cx="-10" cy="60" r="1.5"/>
      <circle cx="10" cy="60" r="1.5"/>
      <circle cx="-12" cy="100" r="1.5"/>
      <circle cx="12" cy="100" r="1.5"/>
    </g>

    <!-- Heart -->
    <g transform="translate(0, -30)" filter="url(#bodyGS)">
      <circle cx="0" cy="0" r="30" fill="url(#heartG)"/>
      <path d="M 0 8 C -12 -8 -28 8 -12 24 L 0 36 L 12 24 C 28 8 12 -8 0 8 Z" fill="#FF2A55"/>
      <path d="M 0 8 C -6 2 -12 6 -6 12 L 0 18 L 6 12 C 12 6 6 2 0 8 Z" fill="#FFB3C6"/>
      <circle cx="0" cy="14" r="3" fill="#FFFFFF" filter="url(#bodyGS)"/>
    </g>

    <!-- Lungs -->
    <g fill="#FF2A55" opacity="0.5" filter="url(#bodyG)">
      <path d="M -12 -10 C -20 -10 -24 5 -20 15 C -16 22 -8 15 -10 8 C -12 0 -8 -5 -12 -10 Z" />
      <path d="M 12 -10 C 20 -10 24 5 20 15 C 16 22 8 15 10 8 C 12 0 8 -5 12 -10 Z" />
    </g>
  </g>
</svg>
"""

steth_shield_svg = """
<svg viewBox="0 0 220 240" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="stG" x="-40%" y="-40%" width="180%" height="180%">
      <feGaussianBlur stdDeviation="2.5" result="b"/>
      <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
    <filter id="stGS" x="-40%" y="-40%" width="180%" height="180%">
      <feGaussianBlur stdDeviation="5" result="b"/>
      <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
    <linearGradient id="shieldFill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#5A3FBB" stop-opacity="0.55"/>
      <stop offset="100%" stop-color="#1F1454" stop-opacity="0.25"/>
    </linearGradient>
  </defs>

  <g transform="translate(128, 40)" filter="url(#stGS)">
    <path d="M 42 0 L 84 16 L 84 74 Q 84 118 42 138 Q 0 118 0 74 L 0 16 Z"
          fill="url(#shieldFill)" stroke="#B89AFF" stroke-width="2"/>
    <rect x="34" y="56" width="16" height="42" rx="2" fill="#B89AFF"/>
    <rect x="21" y="69" width="42" height="16" rx="2" fill="#B89AFF"/>
  </g>

  <g filter="url(#stG)">
    <path d="M 42 30 Q 42 62 62 74 Q 82 86 82 118 Q 82 138 66 148"
          fill="none" stroke="#4ADFFF" stroke-width="2.6" stroke-linecap="round"/>
    <circle cx="42" cy="30" r="6" fill="none" stroke="#4ADFFF" stroke-width="2"/>
    <path d="M 62 74 L 104 74 Q 124 74 124 96"
          fill="none" stroke="#4ADFFF" stroke-width="2.6" stroke-linecap="round"/>
    <circle cx="66" cy="148" r="14" fill="none" stroke="#4ADFFF" stroke-width="2.6"/>
    <circle cx="66" cy="148" r="6" fill="#4ADFFF" opacity="0.7"/>
  </g>
</svg>
"""

pulse_history_svg = """
<svg viewBox="0 0 480 90" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="none">
  <defs>
    <filter id="pulseG">
      <feGaussianBlur stdDeviation="2" result="b"/>
      <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
  </defs>
  <g filter="url(#pulseG)">
    <path d="M 0 45 L 130 45 L 155 45 L 172 18 L 188 72 L 205 30 L 220 45 L 250 45 L 320 45"
          fill="none" stroke="#2ADFFF" stroke-width="2.2" stroke-linejoin="round"/>
    <path d="M 375 45 L 400 45" fill="none" stroke="#2ADFFF" stroke-width="2.2"/>
  </g>
  <g filter="url(#pulseG)">
    <path d="M 448 45 C 437 32 415 32 415 45 Q 415 58 448 80 Q 481 58 481 45 Q 481 32 459 32 C 452 32 448 38 448 45 Z"
          fill="none" stroke="#2ADFFF" stroke-width="2.2" stroke-linejoin="round"/>
  </g>
</svg>
"""

small_pulse_icon = """
<svg viewBox="0 0 24 24" width="20" height="20">
  <circle cx="12" cy="12" r="9.5" fill="none" stroke="#2ADFFF" stroke-width="1.4"/>
  <path d="M 4 12 L 9 12 L 11 7 L 14 17 L 16 12 L 20 12"
        fill="none" stroke="#2ADFFF" stroke-width="1.5"
        stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

small_book_icon = """
<svg viewBox="0 0 24 24" width="20" height="20">
  <path d="M 3 5 Q 7.5 3 12 5 Q 16.5 3 21 5 L 21 20 Q 16.5 18 12 20 Q 7.5 18 3 20 Z"
        fill="none" stroke="#B89AFF" stroke-width="1.5" stroke-linejoin="round"/>
  <line x1="12" y1="5" x2="12" y2="20" stroke="#B89AFF" stroke-width="1.4"/>
</svg>
"""


# ==========================================================
# NAVBAR
# ==========================================================

render_html(f"""
<div class="navbar">
  <div class="nav-left">
    <div class="nav-logo">{heart_logo_svg}</div>
    <div class="nav-brand">HealthTrack <span>AI</span></div>
  </div>
  <div class="nav-items">
    <div class="nav-item"><span class="nav-item-icon">◎</span> Smart Insights</div>
    <div class="nav-item"><span class="nav-item-icon">✚</span> Better Health</div>
    <div class="nav-item"><span class="nav-item-icon">✦</span> A Healthier Tomorrow</div>
  </div>
  <div class="nav-badge">
    <span class="nav-badge-emoji">⚡</span> Powered by ML + RAG + Groq
  </div>
</div>
""")


# ==========================================================
# HERO
# ==========================================================

render_html(f"""
<div class="hero">
  <div class="hero-content">
    <div class="hero-tag">INTELLIGENT HEALTHCARE TECHNOLOGY</div>
    <h1>HealthTrack <span>AI</span></h1>
    <p>
      Explore symptom patterns with machine learning and discover
      educational health information through retrieval-augmented
      generation powered by Groq.
    </p>
    <div class="hero-pills">
      <div class="hero-pill"><span class="hero-pill-icon">▥</span> Machine Learning</div>
      <div class="hero-pill"><span class="hero-pill-icon">▣</span> RAG Engine</div>
      <div class="hero-pill"><span class="hero-pill-icon">✦</span> AI Assistant</div>
    </div>
  </div>
  <div class="hero-art">{hero_art_svg}</div>
</div>
""")


# ==========================================================
# NOTICE
# ==========================================================

render_html("""
<div class="notice">
  <div class="notice-icon">⚠</div>
  <div>
    <strong>Educational prototype only</strong> — not a medical diagnosis
    or medical advice. The ML model uses a small synthetic dataset and is not
    clinically validated. RAG answers come from a limited educational knowledge
    base. Seek urgent medical care for emergency symptoms.
  </div>
</div>
""")


# ==========================================================
# MAIN FEATURE PANELS
# ==========================================================

ml_col, rag_col = st.columns(2, gap="medium")


# ------------------- ML CARD -------------------

with ml_col:
    with st.container(border=True):
        render_html('<div class="marker-blue"></div>')

        # Card header
        render_html(f"""
        <div class="card-kicker">01 / PREDICTIVE INTELLIGENCE</div>
        <div class="card-title-row">
          <div class="card-icon-wrap">{small_pulse_icon}</div>
          <div class="card-title">Symptom Analysis</div>
        </div>
        <div class="card-desc">Explore possible patterns identified by the ML model.</div>
        """)

        # Body: art (left) + input (right)
        art_col, input_col = st.columns([1, 1.55], gap="small")

        with art_col:
            render_html(f'<div class="card-art">{body_figure_svg}</div>')

        with input_col:
            symptoms = st.text_area(
                "Describe your symptoms",
                placeholder="e.g. fever, headache, body aches...",
                height=115,
                key="symptoms_input",
                label_visibility="collapsed",
            )
            analyze = st.button(
                "⟿  Analyze Symptoms   →",
                key="predict_button",
                use_container_width=True,
            )

        # Prediction logic
        if analyze:
            if not symptoms.strip():
                st.error("Please enter at least one symptom")
                st.session_state.pop("latest_predictions", None)
            else:
                try:
                    with st.spinner("Analyzing symptom patterns…"):
                        results = predict_conditions(symptoms, top_n=3)

                    st.session_state["latest_predictions"] = {
                        "symptoms": symptoms.strip(),
                        "results": results,
                    }
                except Exception:
                    st.error("Unable to predict conditions at this time")
                    st.session_state.pop("latest_predictions", None)

        # Results
        latest = st.session_state.get("latest_predictions")
        if latest:
            render_html('<div class="result-heading">Analysis Results</div>')
            st.caption(
                "Model scores from the synthetic dataset. "
                "These are not real-world medical probabilities."
            )

            for rank, item in enumerate(latest["results"], start=1):
                score = min(max(float(item["confidence"]), 0.0), 100.0)
                render_html(f"""
                <div class="result-card">
                  <div class="result-name">
                    <span class="result-rank">{rank:02d}</span>
                    {item['condition']}
                  </div>
                  <div class="result-score">{score:.1f}%</div>
                </div>
                """)
                st.progress(int(round(score)))

            if st.button(
                "▣  Save Prediction Report",
                key="save_prediction",
                use_container_width=True,
                type="secondary",
            ):
                try:
                    report_id = save_prediction(
                        latest["symptoms"],
                        latest["results"],
                    )
                    st.success(f"Report #{report_id} saved successfully.")
                except Exception:
                    st.error("Unable to save report at this time.")


# ------------------- RAG CARD -------------------

with rag_col:
    with st.container(border=True):
        render_html('<div class="marker-purple"></div>')

        # Card header
        render_html(f"""
        <div class="card-kicker">02 / KNOWLEDGE INTELLIGENCE</div>
        <div class="card-title-row">
          <div class="card-icon-wrap">{small_book_icon}</div>
          <div class="card-title">AI Health Assistant</div>
        </div>
        <div class="card-desc">Ask educational questions and retrieve information from the health knowledge base.</div>
        """)

        # Body: input (left) + art (right)
        input_col_r, art_col_r = st.columns([1.55, 1], gap="small")

        with input_col_r:
            question = st.text_area(
                "Your question",
                placeholder="e.g. What are the common symptoms of influenza?",
                height=115,
                key="rag_question",
                label_visibility="collapsed",
            )
            ask = st.button(
                "✦  Ask HealthTrack AI   →",
                key="rag_button",
                use_container_width=True,
            )

        with art_col_r:
            render_html(f'<div class="card-art">{steth_shield_svg}</div>')

        # RAG logic
        if ask:
            if not question.strip():
                st.error("Please enter a question.")
                st.session_state.pop("latest_rag_result", None)
            else:
                try:
                    with st.spinner("Searching knowledge base and generating answer…"):
                        result = generate_rag_answer(question)
                    st.session_state["latest_rag_result"] = result
                except Exception:
                    st.error("Unable to generate an answer at this time.")
                    st.session_state.pop("latest_rag_result", None)

        # RAG results
        rag_result = st.session_state.get("latest_rag_result")
        if rag_result:
            render_html('<div class="result-heading">AI Generated Explanation</div>')
            st.markdown(rag_result["answer"])

            st.markdown("#### Retrieved References")

            if rag_result["sources"]:
                for source in rag_result["sources"]:
                    render_html(f"""
                    <div class="source-card">
                      <b>{source['title']}</b><br>
                      <span style="color:#A9BBD7;font-size:11.5px;">
                        {source['source']} &nbsp;•&nbsp; Similarity: {source['score']:.3f}
                      </span><br>
                      <a href="{source['url']}" target="_blank">Read reference ↗</a>
                    </div>
                    """)
            else:
                st.info("No relevant sources were retrieved.")


# ==========================================================
# HISTORY PANEL
# ==========================================================

st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

render_html(f"""
<div class="history-shell">
  <div class="history-shell-content">
    <div class="history-kicker">03 / PERSONAL RECORDS</div>
    <div class="history-title">Prediction History</div>
    <div class="history-caption">Review previously saved ML prediction reports.</div>
  </div>
  <div class="history-art">{pulse_history_svg}</div>
</div>
""")

with st.expander("⌄  View Saved Reports", expanded=False):
    try:
        history = get_recent_predictions()

        if not history:
            render_html("""
            <div class="empty-state">
              <div class="empty-icon">📭</div>
              <div><b>No saved prediction reports yet.</b><br>
              Run an analysis above and click “Save Prediction Report” to store it here.</div>
            </div>
            """)
        else:
            for report in history:
                items_html = "".join(
                    f'<div class="report-item"><span>{item["condition"]}</span>'
                    f'<span>{item["confidence"]:.1f}%</span></div>'
                    for item in report["predictions"]
                )
                render_html(f"""
                <div class="report-card">
                  <div class="report-head">
                    <span class="report-id">Report #{report['id']}</span>
                    <span class="report-date">{report['created_at']}</span>
                  </div>
                  <div class="report-symptoms">
                    <b>Symptoms:</b> {report['symptoms']}
                  </div>
                  {items_html}
                </div>
                """)

    except Exception:
        st.error("Unable to load saved reports.")


# ==========================================================
# FOOTER
# ==========================================================

render_html("""
<div class="footer">
  ♡ &nbsp; <span>HEALTHTRACK AI</span> &nbsp;•&nbsp; POWERED BY ML + RAG + GROQ
  <br>
  Educational demonstration only. Not for clinical use.
</div>
""")