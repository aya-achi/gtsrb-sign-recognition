"""
Global CSS injected into every Streamlit page.
Dark mode + glassmorphism dashboard.
"""

DARK_CSS = """
<style>
/* ── Google Fonts ─────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Inter:wght@300;400;500;600&display=swap');

/* ── Root variables ──────────────────────────────────────────────────────── */
:root {
  --bg-primary:   #050810;
  --bg-secondary: #0d1117;
  --bg-card:      rgba(255,255,255,0.04);
  --border:       rgba(255,255,255,0.08);
  --accent:       #00ff88;
  --accent2:      #00aaff;
  --accent3:      #ff6b6b;
  --text-primary: #e8eaf6;
  --text-muted:   #8892a4;
  --glow:         0 0 20px rgba(0,255,136,0.25);
}

/* ── Global reset ────────────────────────────────────────────────────────── */
html, body, [class*="css"] {
  font-family: 'Inter', sans-serif !important;
  background-color: var(--bg-primary) !important;
  color: var(--text-primary) !important;
}

/* ── App container ───────────────────────────────────────────────────────── */
.main .block-container {
  padding: 1.5rem 2rem 3rem !important;
  max-width: 1400px !important;
}

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0d1117 0%, #060a0f 100%) !important;
  border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
  color: var(--accent) !important;
  font-family: 'Orbitron', monospace !important;
  font-size: 0.75rem !important;
  letter-spacing: 2px !important;
  text-transform: uppercase !important;
}

/* ── Page title ──────────────────────────────────────────────────────────── */
h1 {
  font-family: 'Orbitron', monospace !important;
  font-weight: 900 !important;
  font-size: 1.9rem !important;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
  -webkit-background-clip: text !important;
  -webkit-text-fill-color: transparent !important;
  margin-bottom: 0.2rem !important;
}
h2, h3 { font-family: 'Orbitron', monospace !important; }

/* ── Metric cards ────────────────────────────────────────────────────────── */
[data-testid="metric-container"] {
  background: var(--bg-card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: 1rem 1.2rem !important;
  backdrop-filter: blur(12px) !important;
  transition: transform 0.2s, box-shadow 0.2s;
}
[data-testid="metric-container"]:hover {
  transform: translateY(-3px);
  box-shadow: var(--glow);
}
[data-testid="metric-container"] label {
  color: var(--text-muted) !important;
  font-size: 0.72rem !important;
  letter-spacing: 1px !important;
  text-transform: uppercase !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
  color: var(--accent) !important;
  font-family: 'Orbitron', monospace !important;
  font-size: 1.6rem !important;
}

/* ── Buttons ─────────────────────────────────────────────────────────────── */
.stButton > button {
  background: linear-gradient(135deg, #00ff8822, #00aaff22) !important;
  color: var(--accent) !important;
  border: 1px solid var(--accent) !important;
  border-radius: 8px !important;
  font-family: 'Orbitron', monospace !important;
  font-size: 0.75rem !important;
  letter-spacing: 1px !important;
  padding: 0.5rem 1.4rem !important;
  transition: all 0.2s !important;
}
.stButton > button:hover {
  background: linear-gradient(135deg, #00ff8844, #00aaff44) !important;
  box-shadow: var(--glow) !important;
  transform: translateY(-1px);
}

/* ── File uploader ───────────────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
  background: var(--bg-card) !important;
  border: 2px dashed var(--border) !important;
  border-radius: 12px !important;
  padding: 1rem !important;
}

/* ── DataFrames / tables ─────────────────────────────────────────────────── */
.stDataFrame { border-radius: 10px !important; overflow: hidden; }

/* ── Progress bar ────────────────────────────────────────────────────────── */
.stProgress > div > div { background-color: var(--accent) !important; }

/* ── Tabs ────────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
  background: var(--bg-card) !important;
  border-radius: 10px !important;
  border-bottom: 1px solid var(--border) !important;
}
.stTabs [data-baseweb="tab"] {
  color: var(--text-muted) !important;
  font-family: 'Orbitron', monospace !important;
  font-size: 0.7rem !important;
  letter-spacing: 1px !important;
}
.stTabs [aria-selected="true"] {
  color: var(--accent) !important;
  border-bottom: 2px solid var(--accent) !important;
}

/* ── Info / warning / error alerts ──────────────────────────────────────── */
.stAlert { border-radius: 10px !important; border: 1px solid var(--border) !important; }

/* ── Glassmorphism card helper class ─────────────────────────────────────── */
.glass-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1.5rem;
  backdrop-filter: blur(12px);
  margin-bottom: 1rem;
}

/* ── Confidence badge ────────────────────────────────────────────────────── */
.conf-badge {
  display: inline-block;
  padding: 4px 12px;
  border-radius: 20px;
  font-size: 0.8rem;
  font-weight: 600;
  font-family: 'Orbitron', monospace;
}
.conf-high   { background:#00ff8820; color:#00ff88; border:1px solid #00ff8840; }
.conf-medium { background:#00aaff20; color:#00aaff; border:1px solid #00aaff40; }
.conf-low    { background:#ff6b6b20; color:#ff6b6b; border:1px solid #ff6b6b40; }

/* ── Divider ─────────────────────────────────────────────────────────────── */
hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }

/* ── Scrollbar ───────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-secondary); }
::-webkit-scrollbar-thumb { background: #333; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }
</style>
"""


def inject_css():
    import streamlit as st
    st.markdown(DARK_CSS, unsafe_allow_html=True)


def confidence_badge(conf: float) -> str:
    pct = conf * 100 if conf <= 1 else conf
    cls = "conf-high" if pct >= 85 else ("conf-medium" if pct >= 60 else "conf-low")
    return f'<span class="conf-badge {cls}">{pct:.1f}%</span>'
