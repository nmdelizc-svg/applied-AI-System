"""Phantom Melody v2.0 -- Streamlit retro-audio UI"""

import os
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent

# -- page config (must be the very first Streamlit call) ----------------------
st.set_page_config(
    page_title="Phantom Melody",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# Constants
# ==============================================================================

GENRE_COLORS: dict = {
    "pop":        ("#3a2a0e", "#b03a2e"),
    "rock":       ("#3a1010", "#b03a2e"),
    "lofi":       ("#1a2a28", "#4a8b7f"),
    "hip-hop":    ("#3a2a0e", "#b03a2e"),
    "jazz":       ("#1a2a28", "#4a8b7f"),
    "soul":       ("#3a1a10", "#c06030"),
    "folk":       ("#1a2a28", "#4a8b7f"),
    "electronic": ("#3a2a0e", "#b03a2e"),
    "ambient":    ("#2a2a2a", "#8a8070"),
    "indie":      ("#3a2a0e", "#b03a2e"),
    "indie pop":  ("#3a2a0e", "#b03a2e"),
    "metal":      ("#3a1010", "#b03a2e"),
    "r&b":        ("#3a1a10", "#c06030"),
    "synthwave":  ("#1a2a28", "#4a8b7f"),
    "edm":        ("#3a2a0e", "#b03a2e"),
    "latin":      ("#3a1010", "#b03a2e"),
    "country":    ("#1a2a28", "#4a8b7f"),
    "classical":  ("#2a2a2a", "#8a8070"),
}

ALL_GENRES = [
    "pop", "rock", "lofi", "hip-hop", "jazz", "soul", "folk",
    "electronic", "ambient", "indie", "indie pop", "metal", "r&b",
    "synthwave", "edm", "latin", "country", "classical",
]

ALL_MOODS = [
    "happy", "energetic", "chill", "sad", "intense", "melancholic",
    "relaxed", "focused", "euphoric", "uplifting", "moody", "aggressive",
    "romantic", "dance", "nostalgic",
]

PRESETS: dict = {
    "HIGH-ENERGY POP": {
        "favorite_genre": "pop", "favorite_mood": "energetic",
        "target_energy": 0.90, "acoustic_preference": 0.10,
    },
    "CHILL LOFI": {
        "favorite_genre": "hip-hop", "favorite_mood": "chill",
        "target_energy": 0.35, "acoustic_preference": 0.80,
    },
    "INTENSE ROCK": {
        "favorite_genre": "rock", "favorite_mood": "intense",
        "target_energy": 0.92, "acoustic_preference": 0.05,
    },
    "MOODY SOUL": {
        "favorite_genre": "r&b", "favorite_mood": "sad",
        "target_energy": 0.44, "acoustic_preference": 0.55,
    },
    "FOCUS FLOW": {
        "favorite_genre": "pop", "favorite_mood": "chill",
        "target_energy": 0.40, "acoustic_preference": 0.78,
    },
}

CSV_PATH = str(ROOT / "data" / "songs.csv")

# ==============================================================================
# Session-state initialisation
# ==============================================================================

_DEFAULTS = dict(
    pref_genre="pop",
    pref_mood="happy",
    pref_energy=0.70,
    pref_acoustic=0.30,
    results=None,
    agent_response=None,
    last_warnings=[],
    last_errors=[],
)
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


def _apply_preset(prefs: dict) -> None:
    st.session_state.pref_genre     = prefs["favorite_genre"]
    st.session_state.pref_mood      = prefs["favorite_mood"]
    st.session_state.pref_energy    = prefs["target_energy"]
    st.session_state.pref_acoustic  = prefs["acoustic_preference"]
    st.session_state.results        = None
    st.session_state.agent_response = None
    st.session_state.last_warnings  = []
    st.session_state.last_errors    = []


# ==============================================================================
# CSS injection
# ==============================================================================

def _inject_css() -> None:
    st.markdown(
        """
<style>
/* ---- design tokens ---- */
:root {
  --bg:     #1a1a1a;
  --surf:   #222222;
  --card:   #2b2b2b;
  --border: #3d3d3d;
  --txt:    #f0e8d0;
  --muted:  #8a8070;
  --amber:  #b03a2e;
  --amber2: #8a2d22;
  --teal:   #4a8b7f;
  --red:    #b03a2e;
}

/* ---- global base ---- */
html, body, [data-testid="stApp"] {
  background: var(--bg) !important;
  color: var(--txt) !important;
  font-family: 'Courier New', Courier, monospace !important;
}

#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
.block-container { padding-top: 1rem !important; max-width: 1400px !important; }

/* ---- sidebar ---- */
[data-testid="stSidebar"] {
  background: var(--surf) !important;
  border-right: 2px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--txt) !important; }
[data-testid="stSidebar"] hr { border-color: var(--border) !important; }

/* ---- retro hero block ---- */
.retro-hero {
  border: 2px solid var(--amber);
  border-left: 6px solid var(--amber);
  padding: 1.2rem 1.5rem;
  margin-bottom: 1.5rem;
  background: var(--surf);
}
.retro-title {
  font-family: 'Courier New', Courier, monospace;
  font-size: 1.8rem;
  font-weight: bold;
  color: var(--amber);
  letter-spacing: 0.18em;
  text-transform: uppercase;
  margin: 0;
  line-height: 1.2;
}
.retro-sub {
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.75rem;
  color: var(--muted);
  letter-spacing: 0.12em;
  margin-top: 0.35rem;
}

/* ---- section label ---- */
.sec-label {
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.68rem;
  font-weight: bold;
  letter-spacing: 0.22em;
  text-transform: uppercase;
  color: var(--amber);
  margin-bottom: 0.85rem;
  padding-bottom: 0.4rem;
  border-bottom: 1px solid var(--border);
}

/* ---- info panels ---- */
.info-panel {
  border: 1px solid var(--border);
  border-left: 3px solid var(--amber);
  background: var(--card);
  padding: 1rem 1.2rem;
  margin-bottom: 1rem;
}
.info-panel-header {
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.72rem;
  font-weight: bold;
  color: var(--amber);
  letter-spacing: 0.18em;
  text-transform: uppercase;
  margin-bottom: 0.4rem;
}
.info-panel-fig {
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.62rem;
  color: var(--muted);
  letter-spacing: 0.1em;
}
.info-panel-body {
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.8rem;
  color: var(--muted);
  line-height: 1.7;
}

/* ---- settings readout ---- */
.settings-readout {
  background: var(--card);
  border: 1px solid var(--border);
  border-top: 2px solid var(--amber);
  padding: 0.9rem 1.1rem;
  margin-bottom: 1rem;
}
.readout-title {
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.65rem;
  font-weight: bold;
  color: var(--amber);
  letter-spacing: 0.2em;
  text-transform: uppercase;
  margin-bottom: 0.7rem;
  padding-bottom: 0.35rem;
  border-bottom: 1px solid var(--border);
}

/* ---- status badge ---- */
.status-badge {
  border: 1px solid;
  border-left: 3px solid;
  background: var(--card);
  padding: 0.55rem 1rem;
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.72rem;
  letter-spacing: 0.08em;
}

/* ---- recommendation card ---- */
.rec-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-left: 3px solid var(--amber);
  padding: 1rem 1.2rem;
  margin-bottom: 0.75rem;
}

/* ---- rank badge ---- */
.rank-badge {
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.72rem;
  color: #1a1a1a;
  background: var(--amber);
  padding: 0.15rem 0.45rem;
  font-weight: bold;
  flex-shrink: 0;
  letter-spacing: 0.05em;
}

/* ---- song meta ---- */
.song-title {
  font-family: 'Courier New', Courier, monospace;
  font-size: 1rem;
  font-weight: bold;
  color: var(--txt);
  margin: 0;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.song-artist {
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.78rem;
  color: var(--muted);
  margin: 0;
}

/* ---- genre badge ---- */
.genre-badge {
  display: inline-block;
  padding: 0.1rem 0.5rem;
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.62rem;
  font-weight: bold;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  border: 1px solid;
}

/* ---- info chips ---- */
.chip {
  display: inline-block;
  padding: 0.1rem 0.45rem;
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.68rem;
  background: rgba(255,255,255,0.04);
  border: 1px solid var(--border);
  color: var(--muted);
  white-space: nowrap;
}

/* ---- score display ---- */
.score-num {
  font-family: 'Courier New', Courier, monospace;
  font-size: 1.3rem;
  font-weight: bold;
}
.score-denom {
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.68rem;
  color: var(--muted);
}

/* ---- score bar ---- */
.bar-track {
  background: #3a3a3a;
  height: 4px;
  overflow: hidden;
  margin: 0.45rem 0 0.55rem;
}
.bar-fill {
  height: 100%;
  background: var(--amber);
}

/* ---- reason pills ---- */
.pill {
  display: inline-block;
  padding: 0.1rem 0.45rem;
  margin: 0.1rem 0.1rem 0 0;
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.63rem;
  border: 1px solid;
  line-height: 1.5;
}
.pill-good { background: rgba(74,139,127,.1);  border-color: rgba(74,139,127,.3);  color: #4a8b7f; }
.pill-ok   { background: rgba(176,58,46,.08);  border-color: rgba(176,58,46,.25);  color: #b03a2e; }
.pill-miss { background: rgba(138,128,112,.06);border-color: rgba(138,128,112,.2); color: var(--muted); }

/* ---- alert boxes ---- */
.pm-alert {
  padding: 0.6rem 0.9rem;
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.8rem;
  margin-bottom: 0.55rem;
  border: 1px solid;
  border-left: 3px solid;
  line-height: 1.5;
}
.pm-warn { background: rgba(176,58,46,.07);  border-color: rgba(176,58,46,.3);  color: #b03a2e; }
.pm-err  { background: rgba(176,58,46,.07);  border-color: rgba(176,58,46,.3);  color: #b03a2e; }
.pm-ok   { background: rgba(74,139,127,.07); border-color: rgba(74,139,127,.3); color: #4a8b7f; }

/* ---- agent response box ---- */
.agent-box {
  background: var(--card);
  border: 1px solid var(--border);
  border-left: 3px solid var(--teal);
  padding: 1rem 1.2rem;
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.83rem;
  line-height: 1.75;
  color: var(--txt);
  white-space: pre-wrap;
  word-break: break-word;
}

/* ---- empty state ---- */
.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  height: 320px;
  gap: 0.75rem;
  opacity: 0.35;
}
.empty-text {
  font-family: 'Courier New', Courier, monospace;
  font-size: 0.85rem;
  color: var(--muted);
  letter-spacing: 0.08em;
  text-align: center;
  line-height: 1.8;
}

/* ---- buttons ---- */
.stButton > button {
  background: var(--amber) !important;
  color: #f0e8d0 !important;
  border: 1px solid var(--amber2) !important;
  border-radius: 0 !important;
  font-family: 'Courier New', Courier, monospace !important;
  font-weight: bold !important;
  letter-spacing: 0.12em !important;
  font-size: 0.82rem !important;
  padding: 0.55rem 1rem !important;
  text-transform: uppercase !important;
  width: 100% !important;
  box-shadow: none !important;
  transition: background 0.12s ease !important;
}
.stButton > button:hover {
  background: var(--amber2) !important;
  opacity: 1 !important;
  transform: none !important;
}

/* preset buttons -- outlined secondary style */
.preset-row .stButton > button {
  background: var(--card) !important;
  color: var(--muted) !important;
  border: 1px solid var(--border) !important;
  font-size: 0.66rem !important;
  padding: 0.28rem 0.5rem !important;
  width: auto !important;
  letter-spacing: 0.08em !important;
}
.preset-row .stButton > button:hover {
  border-color: var(--amber) !important;
  color: var(--amber) !important;
  background: rgba(176,58,46,.06) !important;
}

/* ---- tabs ---- */
[data-testid="stTabs"] [role="tab"] {
  color: var(--muted) !important;
  letter-spacing: 0.14em !important;
  font-size: 0.8rem !important;
  font-weight: bold !important;
  padding: 0.5rem 1.2rem !important;
  font-family: 'Courier New', Courier, monospace !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  color: var(--amber) !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
  background: var(--amber) !important;
  height: 2px !important;
}

/* ---- metrics ---- */
[data-testid="stMetric"] {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-top: 2px solid var(--amber) !important;
  border-radius: 0 !important;
  padding: 0.75rem 1rem !important;
}
[data-testid="stMetricLabel"] {
  color: var(--muted) !important;
  font-size: 0.65rem !important;
  letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
  font-family: 'Courier New', Courier, monospace !important;
}
[data-testid="stMetricValue"] {
  color: var(--txt) !important;
  font-family: 'Courier New', Courier, monospace !important;
}

/* ---- selectbox / input ---- */
[data-baseweb="select"] > div,
[data-baseweb="input"]  > div {
  background: var(--card) !important;
  border-color: var(--border) !important;
  border-radius: 0 !important;
  font-family: 'Courier New', Courier, monospace !important;
}

/* ---- expander ---- */
[data-testid="stExpander"] {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 0 !important;
}
details[data-testid="stExpander"] summary {
  font-family: 'Courier New', Courier, monospace !important;
  color: var(--muted) !important;
  font-size: 0.78rem !important;
}

/* ---- widget labels ---- */
label[data-testid="stWidgetLabel"] p {
  font-family: 'Courier New', Courier, monospace !important;
  font-size: 0.76rem !important;
  letter-spacing: 0.06em !important;
  color: var(--muted) !important;
  text-transform: uppercase !important;
}

/* ---- radio ---- */
[data-testid="stRadio"] label { color: var(--txt) !important; }

/* ---- caption ---- */
[data-testid="stCaptionContainer"] p {
  color: var(--muted) !important;
  font-size: 0.7rem !important;
  font-family: 'Courier New', Courier, monospace !important;
}

/* ---- divider ---- */
hr { border-color: var(--border) !important; }

/* ---- scrollbar ---- */
::-webkit-scrollbar             { width: 4px; height: 4px; }
::-webkit-scrollbar-track       { background: var(--surf); }
::-webkit-scrollbar-thumb       { background: var(--border); }
::-webkit-scrollbar-thumb:hover { background: var(--muted); }
</style>
""",
        unsafe_allow_html=True,
    )


# ==============================================================================
# Card renderer
# ==============================================================================

def _pill_class(reason: str) -> str:
    r = reason.lower()
    if ("match" in r or "partial" in r) and "+0.0" not in reason:
        return "pill pill-good"
    if "spot on" in r or "close" in r:
        return "pill pill-ok"
    return "pill pill-miss"


def _render_card(rank: int, song: dict, score: float, reasons: list) -> None:
    genre = song.get("genre", "").lower()
    mood  = song.get("mood",  "").lower()
    bg, fg = GENRE_COLORS.get(genre, ("#3a3a3a", "#f0e8d0"))
    pct    = (score / 7.0) * 100
    score_color = (
        "#4a8b7f" if score >= 5.6 else
        "#b03a2e" if score >= 3.9 else
        "#8a2d22"
    )

    pills_html = "".join(
        f'<span class="{_pill_class(r)}">{r}</span>' for r in reasons
    )

    energy_pct   = int(song.get("energy", 0) * 100)
    acoustic_pct = int(song.get("acousticness", 0) * 100)
    tempo        = int(song.get("tempo_bpm", 0))

    spotify_url = song.get("spotify_url", "")
    spotify_link = (
        f'<a href="{spotify_url}" target="_blank" rel="noopener noreferrer" '
        f'style="font-family:\'Courier New\',Courier,monospace;font-size:0.65rem;'
        f'color:#1DB954;text-decoration:none;border:1px solid #1DB954;'
        f'padding:0.1rem 0.4rem;white-space:nowrap;">&#9654; SPOTIFY</a>'
        if spotify_url else ""
    )

    st.markdown(
        f"""
<div class="rec-card">
  <div style="display:flex;align-items:flex-start;justify-content:space-between;margin-bottom:.6rem;">
    <div style="display:flex;align-items:center;gap:.5rem;flex:1;min-width:0;">
      <span class="rank-badge">{rank:02d}</span>
      <div style="min-width:0;">
        <p class="song-title" title="{song['title']}">{song['title']}</p>
        <p class="song-artist">{song['artist']}</p>
      </div>
    </div>
    <div style="text-align:right;flex-shrink:0;margin-left:.75rem;">
      <span class="score-num" style="color:{score_color};">{score:.2f}</span>
      <span class="score-denom">&thinsp;/&thinsp;7.0</span>
    </div>
  </div>

  <div style="display:flex;flex-wrap:wrap;gap:.3rem;align-items:center;margin-bottom:.4rem;">
    <span class="genre-badge" style="background:{bg};color:{fg};border-color:{fg};">{genre.upper()}</span>
    <span class="chip">[MOOD]&thinsp;{mood.upper()}</span>
    <span class="chip">[NRG]&thinsp;{energy_pct}%</span>
    <span class="chip">[ACU]&thinsp;{acoustic_pct}%</span>
    <span class="chip">[BPM]&thinsp;{tempo}</span>
    {spotify_link}
  </div>

  <div class="bar-track">
    <div class="bar-fill" style="width:{pct:.1f}%;"></div>
  </div>

  <div style="margin-top:.15rem;">{pills_html}</div>
</div>
""",
        unsafe_allow_html=True,
    )


# ==============================================================================
# App entry point
# ==============================================================================

_inject_css()

# -- Sidebar -------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
<div style="padding:0.8rem 0 0.5rem;">
  <div style="font-family:'Courier New',Courier,monospace;font-size:1.05rem;
              font-weight:bold;color:#b03a2e;letter-spacing:0.18em;
              text-transform:uppercase;">
    PHANTOM MELODY
  </div>
  <div style="font-family:'Courier New',Courier,monospace;color:#8a8070;
              font-size:0.65rem;margin-top:0.25rem;letter-spacing:0.12em;">
    AI MUSIC RECOMMENDER v2.0
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown(
        '<p style="font-family:\'Courier New\',Courier,monospace;font-size:0.68rem;'
        'color:#8a8070;letter-spacing:0.14em;text-transform:uppercase;'
        'margin-bottom:0.4rem;">ENGINE SELECT</p>',
        unsafe_allow_html=True,
    )
    mode = st.radio(
        "Engine",
        ["CLASSIC", "AI AGENT"],
        help=(
            "CLASSIC: instant scoring algorithm, no API key needed.\n\n"
            "AI AGENT: Claude orchestrates RAG + scoring and writes "
            "natural-language explanations."
        ),
        label_visibility="collapsed",
    )
    use_agent = mode == "AI AGENT"

    if use_agent:
        st.divider()
        st.markdown(
            '<p style="font-family:\'Courier New\',Courier,monospace;font-size:0.68rem;'
            'color:#8a8070;letter-spacing:0.14em;text-transform:uppercase;'
            'margin-bottom:0.4rem;">ANTHROPIC API KEY</p>',
            unsafe_allow_html=True,
        )
        api_key_input = st.text_input(
            "api_key",
            type="password",
            placeholder="sk-ant-...",
            label_visibility="collapsed",
        )
        env_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if api_key_input:
            os.environ["ANTHROPIC_API_KEY"] = api_key_input
            st.success("Key accepted")
        elif env_key:
            st.caption("Key loaded from environment")
        else:
            st.warning("Enter key above or set ANTHROPIC_API_KEY env var")

    st.divider()
    st.markdown(
        '<p style="font-family:\'Courier New\',Courier,monospace;font-size:0.68rem;'
        'color:#8a8070;letter-spacing:0.14em;text-transform:uppercase;'
        'margin-bottom:0.4rem;">OUTPUT QUANTITY</p>',
        unsafe_allow_html=True,
    )
    num_recs = st.slider(
        "Recommendations", min_value=1, max_value=10, value=5,
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Claude  |  ChromaDB  |  sentence-transformers")


# -- Tabs ----------------------------------------------------------------------
run_clicked = False

tab_home, tab_tuner, tab_output, tab_about = st.tabs(
    ["  HOME  ", "  TUNER  ", "  OUTPUT  ", "  ABOUT  "]
)


# ==============================================================================
# HOME tab
# ==============================================================================
with tab_home:
    st.markdown(
        """
<div class="retro-hero">
  <div class="retro-title">PHANTOM MELODY</div>
  <div class="retro-sub">// AI MUSIC RECOMMENDER v2.0 //</div>
</div>
""",
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns([1.1, 1], gap="large")

    with col_a:
        st.markdown(
            """
<div class="info-panel">
  <div style="display:flex;justify-content:space-between;align-items:baseline;">
    <div class="info-panel-header">INPUT CHAIN</div>
    <div class="info-panel-fig">FIG. A</div>
  </div>
  <div class="info-panel-body">
    The primary signal path begins in the TUNER tab.
    Set your preferred genre, mood, target energy level,
    and acoustic character. Use quick presets for
    instant configuration.
  </div>
</div>

<div class="info-panel">
  <div style="display:flex;justify-content:space-between;align-items:baseline;">
    <div class="info-panel-header">ALGORITHM CORE</div>
    <div class="info-panel-fig">FIG. B</div>
  </div>
  <div class="info-panel-body">
    Songs are scored using a weighted multi-factor
    formula across genre match, mood alignment,
    energy delta, and acousticness delta.
    Results are ranked highest to lowest.
  </div>
</div>

<div class="info-panel" style="border-left-color:#4a8b7f;">
  <div style="display:flex;justify-content:space-between;align-items:baseline;">
    <div class="info-panel-header" style="color:#4a8b7f;">OUTPUT BUS</div>
    <div class="info-panel-fig">FIG. C</div>
  </div>
  <div class="info-panel-body">
    Ranked recommendations appear in the OUTPUT tab
    after pressing RUN. In AI AGENT mode, Claude
    provides a written analysis of the selections.
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    with col_b:
        g = st.session_state.pref_genre
        m = st.session_state.pref_mood
        e = st.session_state.pref_energy
        a = st.session_state.pref_acoustic

        st.markdown(
            f"""
<div class="settings-readout">
  <div class="readout-title">CURRENT SETTINGS</div>
  <div style="font-family:'Courier New',Courier,monospace;font-size:0.8rem;
              color:#8a8070;line-height:2.0;">
    <div>GENRE &nbsp;&nbsp;&nbsp;&nbsp; <span style="color:#f0e8d0;">{g.upper()}</span></div>
    <div>MOOD &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <span style="color:#f0e8d0;">{m.upper()}</span></div>
    <div>ENERGY &nbsp;&nbsp;&nbsp; <span style="color:#b03a2e;">{int(e * 100):03d}%</span></div>
    <div>ACOUSTIC &nbsp; <span style="color:#b03a2e;">{int(a * 100):03d}%</span></div>
    <div>ENGINE &nbsp;&nbsp;&nbsp; <span style="color:#4a8b7f;">{"AI AGENT" if use_agent else "CLASSIC"}</span></div>
    <div>RESULTS &nbsp;&nbsp; <span style="color:#4a8b7f;">{num_recs} TRACKS</span></div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        has_results_home = bool(st.session_state.results)
        status_color = "#4a8b7f" if has_results_home else "#8a8070"
        status_text  = (
            "RESULTS READY  --  SEE OUTPUT TAB"
            if has_results_home else
            "NO RESULTS YET  --  GO TO TUNER"
        )
        st.markdown(
            f"""
<div class="status-badge" style="color:{status_color};border-color:{status_color};">
  STATUS: {status_text}
</div>
""",
            unsafe_allow_html=True,
        )


# ==============================================================================
# TUNER tab
# ==============================================================================
with tab_tuner:

    # -- Presets ---------------------------------------------------------------
    st.markdown('<div class="sec-label">// QUICK PRESETS //</div>', unsafe_allow_html=True)
    st.markdown('<div class="preset-row">', unsafe_allow_html=True)
    preset_cols = st.columns(len(PRESETS))
    for idx, (label, prefs) in enumerate(PRESETS.items()):
        with preset_cols[idx]:
            if st.button(label, key=f"preset_{idx}"):
                _apply_preset(prefs)
    st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    # -- Preference controls ---------------------------------------------------
    pref_left, pref_right = st.columns(2, gap="large")

    with pref_left:
        st.markdown('<div class="sec-label">// GENRE + MOOD //</div>', unsafe_allow_html=True)

        safe_genre_idx = (
            ALL_GENRES.index(st.session_state.pref_genre)
            if st.session_state.pref_genre in ALL_GENRES else 0
        )
        genre = st.selectbox(
            "Genre",
            ALL_GENRES,
            index=safe_genre_idx,
            format_func=lambda g: g.upper(),
        )

        safe_mood_idx = (
            ALL_MOODS.index(st.session_state.pref_mood)
            if st.session_state.pref_mood in ALL_MOODS else 0
        )
        mood = st.selectbox(
            "Mood",
            ALL_MOODS,
            index=safe_mood_idx,
            format_func=lambda m: m.upper(),
        )

    with pref_right:
        st.markdown('<div class="sec-label">// ENERGY + ACOUSTIC //</div>', unsafe_allow_html=True)

        energy = st.slider(
            "Target Energy  ( 0.0 = calm  |  1.0 = intense )",
            min_value=0.0, max_value=1.0,
            value=float(st.session_state.pref_energy),
            step=0.01, format="%.2f",
        )

        acoustic = st.slider(
            "Acoustic Preference  ( 0.0 = electric  |  1.0 = acoustic )",
            min_value=0.0, max_value=1.0,
            value=float(st.session_state.pref_acoustic),
            step=0.01, format="%.2f",
        )

    # Sync widgets -> session state so presets survive re-renders
    st.session_state.pref_genre    = genre
    st.session_state.pref_mood     = mood
    st.session_state.pref_energy   = energy
    st.session_state.pref_acoustic = acoustic

    st.divider()

    # -- Signal monitor + RUN button -------------------------------------------
    monitor_col, run_col = st.columns([1.6, 1], gap="large")

    with monitor_col:
        st.markdown(
            f"""
<div style="background:var(--card);border:1px solid var(--border);
            border-top:2px solid #4a8b7f;padding:0.85rem 1.1rem;">
  <div style="font-family:'Courier New',Courier,monospace;font-size:0.65rem;
              font-weight:bold;color:#4a8b7f;letter-spacing:0.2em;
              text-transform:uppercase;margin-bottom:0.6rem;
              padding-bottom:0.35rem;border-bottom:1px solid var(--border);">
    // SIGNAL MONITOR //
  </div>
  <div style="font-family:'Courier New',Courier,monospace;font-size:0.8rem;
              color:#8a8070;line-height:2.1;">
    <div>GENRE &nbsp;&nbsp;&nbsp;&nbsp; <span style="color:#f0e8d0;">{genre.upper()}</span></div>
    <div>MOOD &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <span style="color:#f0e8d0;">{mood.upper()}</span></div>
    <div>ENERGY &nbsp;&nbsp;&nbsp; <span style="color:#b03a2e;">{int(energy * 100):03d}%</span></div>
    <div>ACOUSTIC &nbsp; <span style="color:#b03a2e;">{int(acoustic * 100):03d}%</span></div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    with run_col:
        st.markdown("<br>", unsafe_allow_html=True)
        btn_label = "ASK CLAUDE" if use_agent else "[ RUN ]"
        run_clicked = st.button(btn_label, type="primary", key="run_btn")

        if run_clicked:
            st.info("Processing... Switch to the OUTPUT tab to view results.")


# ==============================================================================
# Run logic
# ==============================================================================

if run_clicked:
    user_prefs = {
        "favorite_genre":      genre,
        "favorite_mood":       mood,
        "target_energy":       energy,
        "acoustic_preference": acoustic,
    }

    try:
        from src.recommender import load_songs, recommend_songs
        songs = load_songs(CSV_PATH)
    except Exception as exc:
        st.error(f"Could not load songs: {exc}")
        st.stop()

    if not use_agent:
        with st.spinner("Scoring songs..."):
            results = recommend_songs(user_prefs, songs, k=num_recs)
        st.session_state.results        = results
        st.session_state.agent_response = None
        st.session_state.last_warnings  = []
        st.session_state.last_errors    = []

    else:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            st.session_state.last_errors   = ["No Anthropic API key found. Enter it in the sidebar."]
            st.session_state.results        = None
            st.session_state.agent_response = None
        else:
            with st.spinner("Claude is thinking..."):
                try:
                    from src.agent.orchestrator import run as run_agent
                    result = run_agent(user_prefs, songs, k=num_recs)
                except Exception as exc:
                    result = {
                        "ok": False,
                        "errors": [str(exc)],
                        "warnings": [],
                        "agent_response": None,
                    }

            st.session_state.last_errors    = result.get("errors", [])
            st.session_state.last_warnings  = result.get("warnings", [])
            st.session_state.agent_response = result.get("agent_response")

            recs = result.get("recommendations") or []
            if recs:
                st.session_state.results = [
                    (r["song"], r["score"], r["reasons"]) for r in recs
                ]


# ==============================================================================
# OUTPUT tab
# ==============================================================================
with tab_output:
    has_results = bool(st.session_state.results)
    has_agent   = bool(st.session_state.agent_response)
    has_errors  = bool(st.session_state.last_errors)
    has_warns   = bool(st.session_state.last_warnings)

    if not has_results and not has_errors and not has_agent:
        st.markdown(
            """
<div class="empty-state">
  <div class="empty-text">
    [ NO SIGNAL ]<br><br>
    Set your preferences in the TUNER tab<br>
    and press RUN to generate recommendations.
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        for err in st.session_state.last_errors:
            st.markdown(
                f'<div class="pm-alert pm-err">[ERR] {err}</div>',
                unsafe_allow_html=True,
            )

        for w in st.session_state.last_warnings:
            st.markdown(
                f'<div class="pm-alert pm-warn">[WARN] {w}</div>',
                unsafe_allow_html=True,
            )

        if has_agent:
            st.markdown('<div class="sec-label">// CLAUDE\'S ANALYSIS //</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="agent-box">{st.session_state.agent_response}</div>',
                unsafe_allow_html=True,
            )
            st.divider()

        if has_results:
            results = st.session_state.results
            top_score = results[0][1]
            avg_score = sum(r[1] for r in results) / len(results)
            genre_hit = any(
                "genre match" in r.lower() and "+0.0" not in r
                for r in results[0][2]
            )
            mood_hit = any(
                ("mood match" in r.lower() or "mood partial" in r.lower())
                and "+0.0" not in r
                for r in results[0][2]
            )

            st.markdown('<div class="sec-label">// READOUT //</div>', unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Top Score",   f"{top_score:.2f} / 7")
            with m2:
                st.metric("Avg Score",   f"{avg_score:.2f} / 7")
            with m3:
                st.metric("Genre Match", "YES" if genre_hit else "NO")
            with m4:
                st.metric("Mood Match",  "YES" if mood_hit  else "NO")

            st.divider()

            st.markdown('<div class="sec-label">// RECOMMENDATIONS //</div>', unsafe_allow_html=True)
            for rank, (song, score, reasons) in enumerate(results, start=1):
                _render_card(rank, song, score, reasons)


# ==============================================================================
# ABOUT tab
# ==============================================================================
with tab_about:
    about_left, about_right = st.columns([1.2, 1], gap="large")

    with about_left:
        st.markdown(
            """
<div class="retro-hero" style="margin-bottom:1.5rem;">
  <div class="retro-title" style="font-size:1.3rem;">ABOUT THIS UNIT</div>
  <div class="retro-sub">PHANTOM MELODY v2.0</div>
</div>

<div class="info-panel">
  <div class="info-panel-header">DESCRIPTION</div>
  <div class="info-panel-body">
    Phantom Melody is an AI-powered music recommendation
    system. It analyzes your taste profile -- genre
    preference, mood, energy level, and acoustic character
    -- and returns a ranked list of matching tracks.
  </div>
</div>

<div class="info-panel">
  <div class="info-panel-header">TWO OPERATING MODES</div>
  <div class="info-panel-body">
    CLASSIC MODE: Direct scoring algorithm.
    Fast, deterministic, no API key required.

    AI AGENT MODE: Sends your preferences to Claude,
    which orchestrates RAG retrieval and scoring,
    then writes a natural-language explanation.
    Requires an Anthropic API key.
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    with about_right:
        st.markdown(
            """
<div class="info-panel" style="border-left-color:#b03a2e;">
  <div class="info-panel-header">SCORING FORMULA</div>
  <div class="info-panel-body">
    genre_match    0.0 - 2.0 pts
    mood_match     0.0 - 1.0 pts
    energy_sim     0.0 - 1.0 pts
    acoustic_sim   0.0 - 1.0 pts
    valence_sim    0.0 - 1.0 pts
    dance_sim      0.0 - 1.0 pts
    --------------------------------
    max score      7.0 pts
  </div>
</div>

<div class="info-panel" style="border-left-color:#4a8b7f;">
  <div class="info-panel-header" style="color:#4a8b7f;">TECHNOLOGY STACK</div>
  <div class="info-panel-body">
    Claude (Anthropic)
    ChromaDB (vector store)
    sentence-transformers (embeddings)
    Streamlit (UI framework)
    Python 3.10+
  </div>
</div>

<div class="info-panel" style="border-left-color:#8a8070;">
  <div class="info-panel-header" style="color:#8a8070;">DATA</div>
  <div class="info-panel-body">
    Catalog: data/songs.csv
    Fields: title, artist, genre, mood,
            energy, tempo_bpm, valence,
            danceability, acousticness
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
