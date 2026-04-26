"""
Tool functions registered with the Claude agent.
Each function is the actual Python implementation;
TOOL_SCHEMAS contains the Anthropic API-format schema dicts.
"""
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from recommender import score_song, recommend_songs
from guardrails.output_validator import enforce_artist_diversity, check_score_floor

logger = logging.getLogger(__name__)

_songs_cache: list = []


def set_songs(songs: list) -> None:
    """Inject the loaded song catalog before running the agent."""
    global _songs_cache
    _songs_cache = songs


# ---------------------------------------------------------------------------
# Tool 1 — retrieve_songs
# ---------------------------------------------------------------------------

def retrieve_songs(query: str, k: int = 20) -> list:
    """Retrieve candidate songs from the vector store using semantic similarity."""
    try:
        from rag.retriever import retrieve
        results = retrieve(query, k=k)
        logger.debug("tool:retrieve_songs returned %d songs for query %r", len(results), query[:60])
        return results
    except Exception as exc:
        logger.warning("RAG retrieval failed (%s), falling back to full catalog", exc)
        return _songs_cache


# ---------------------------------------------------------------------------
# Tool 2 — score_songs
# ---------------------------------------------------------------------------

def score_songs(candidates: list, user_prefs: dict) -> list:
    """Score candidate songs against user preferences and return ranked results."""
    scored = [(song, *score_song(song, user_prefs)) for song in candidates]
    scored.sort(key=lambda x: x[1], reverse=True)
    result = [{"song": s, "score": round(sc, 3), "reasons": r} for s, sc, r in scored]
    logger.debug("tool:score_songs scored %d songs; top score %.2f", len(result), result[0]["score"] if result else 0)
    return result


# ---------------------------------------------------------------------------
# Tool 3 — apply_guardrails
# ---------------------------------------------------------------------------

def apply_guardrails(scored_songs: list, max_per_artist: int = 2, k: int = 5) -> dict:
    """Apply artist diversity and score floor checks; return final top-k + warnings."""
    ranked = [(entry["song"], entry["score"], entry["reasons"]) for entry in scored_songs]
    top_k_raw = ranked[:k]
    diverse = enforce_artist_diversity(top_k_raw, ranked, max_per_artist=max_per_artist)
    warnings = check_score_floor(diverse)
    output = {
        "recommendations": [
            {"song": s, "score": sc, "reasons": r} for s, sc, r in diverse
        ],
        "warnings": warnings,
    }
    logger.debug("tool:apply_guardrails produced %d recommendations", len(output["recommendations"]))
    return output


# ---------------------------------------------------------------------------
# Tool 4 — explain_recommendations (NLG — delegated back to Claude in agent loop)
# ---------------------------------------------------------------------------

def explain_recommendations(recommendations: list, user_prefs: dict) -> list:
    """
    Build structured explanation prompts for each recommendation.
    The agent will use these to generate natural language explanations.
    Returns a list of dicts with song metadata and score reasons pre-formatted.
    """
    explanations = []
    for entry in recommendations:
        song = entry["song"]
        score = entry["score"]
        reasons = entry["reasons"]
        explanations.append({
            "title": song["title"],
            "artist": song["artist"],
            "score": score,
            "genre": song["genre"],
            "mood": song["mood"],
            "reasons_summary": " | ".join(reasons),
            "user_genre": user_prefs.get("favorite_genre"),
            "user_mood": user_prefs.get("favorite_mood"),
            "user_energy": user_prefs.get("target_energy"),
            "user_acoustic": user_prefs.get("acoustic_preference"),
        })
    return explanations


# ---------------------------------------------------------------------------
# Anthropic tool schema definitions
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "name": "retrieve_songs",
        "description": (
            "Search the music catalog using semantic similarity. "
            "Call this first with a query string derived from the user's preferences. "
            "Returns a list of candidate song dicts."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language description of the desired music, e.g. 'chill lofi high acousticness'",
                },
                "k": {
                    "type": "integer",
                    "description": "Number of candidates to retrieve (default 20)",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "score_songs",
        "description": (
            "Score a list of candidate song dicts against the user's numeric preferences "
            "and return them ranked by score descending (max score 5.0)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "candidates": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of song dicts as returned by retrieve_songs",
                },
                "user_prefs": {
                    "type": "object",
                    "description": "Dict with favorite_genre, favorite_mood, target_energy, acoustic_preference",
                },
            },
            "required": ["candidates", "user_prefs"],
        },
    },
    {
        "name": "apply_guardrails",
        "description": (
            "Apply artist diversity enforcement and score-floor checks to the ranked list. "
            "Returns final top-k recommendations plus any warnings."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "scored_songs": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Ranked list as returned by score_songs",
                },
                "k": {
                    "type": "integer",
                    "description": "Number of final results to return (default 5)",
                },
                "max_per_artist": {
                    "type": "integer",
                    "description": "Max times any single artist may appear in results (default 2)",
                },
            },
            "required": ["scored_songs"],
        },
    },
    {
        "name": "explain_recommendations",
        "description": (
            "Prepare structured explanation data for each recommendation. "
            "Call this last to produce the per-song data needed for natural language summaries."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "recommendations": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List from apply_guardrails['recommendations']",
                },
                "user_prefs": {
                    "type": "object",
                    "description": "Original user preference dict",
                },
            },
            "required": ["recommendations", "user_prefs"],
        },
    },
    {
        "name": "format_for_ui",
        "description": (
            "Transform recommendation data into UI-ready display format. "
            "Maps each song's genre to a color palette, mood to an emoji icon, "
            "and computes a score bar width percentage. Call this before generate_component."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "recommendations": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of recommendation dicts (each with 'song', 'score', 'reasons' keys)",
                },
                "theme": {
                    "type": "string",
                    "enum": ["light", "dark"],
                    "description": "UI color theme (default: light)",
                },
            },
            "required": ["recommendations"],
        },
    },
    {
        "name": "generate_component",
        "description": (
            "Scaffold UI component code for displaying Phantom Melody results. "
            "Supports card/grid layouts and a search/preferences form, "
            "in plain HTML+CSS or React (JSX). "
            "Pass the output of format_for_ui as the 'data' argument."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "component_type": {
                    "type": "string",
                    "enum": ["card", "grid", "search_bar"],
                    "description": "card/grid — recommendation display; search_bar — preferences input form",
                },
                "data": {
                    "type": "object",
                    "description": "UI-ready data dict as returned by format_for_ui (pass {} for search_bar)",
                },
                "framework": {
                    "type": "string",
                    "enum": ["html", "react"],
                    "description": "Output framework (default: html)",
                },
            },
            "required": ["component_type", "data"],
        },
    },
]

# ---------------------------------------------------------------------------
# Tool 5 — format_for_ui
# ---------------------------------------------------------------------------

_GENRE_COLORS: dict = {
    "pop":        {"bg": "#FF6B9D", "text": "#FFFFFF"},
    "rock":       {"bg": "#E74C3C", "text": "#FFFFFF"},
    "lofi":       {"bg": "#9B59B6", "text": "#FFFFFF"},
    "hip-hop":    {"bg": "#F39C12", "text": "#FFFFFF"},
    "jazz":       {"bg": "#1ABC9C", "text": "#FFFFFF"},
    "soul":       {"bg": "#E67E22", "text": "#FFFFFF"},
    "folk":       {"bg": "#27AE60", "text": "#FFFFFF"},
    "electronic": {"bg": "#3498DB", "text": "#FFFFFF"},
    "ambient":    {"bg": "#7F8C8D", "text": "#FFFFFF"},
    "indie":      {"bg": "#8E44AD", "text": "#FFFFFF"},
    "metal":      {"bg": "#2C3E50", "text": "#FFFFFF"},
    "r&b":        {"bg": "#D35400", "text": "#FFFFFF"},
}

_MOOD_ICONS: dict = {
    "happy":      "☀️",
    "energetic":  "⚡",
    "chill":      "🌊",
    "sad":        "🌧️",
    "intense":    "🔥",
    "melancholic":"🌙",
    "relaxed":    "🍃",
    "focused":    "🎯",
    "euphoric":   "✨",
    "uplifting":  "🚀",
    "moody":      "🌫️",
    "aggressive": "💥",
}


def format_for_ui(recommendations: list, theme: str = "light") -> dict:
    """
    Transform recommendation dicts into UI-ready display data.
    Adds genre color palette, mood icon, score bar width, and theme-aware card background.
    """
    card_bg = "#1E1E2E" if theme == "dark" else "#FFFFFF"
    cards = []
    for entry in recommendations:
        song = entry["song"]
        genre = song.get("genre", "")
        mood = song.get("mood", "")
        score = entry.get("score", 0.0)
        colors = dict(_GENRE_COLORS.get(genre, {"bg": "#667eea", "text": "#FFFFFF"}))
        colors["card_bg"] = card_bg
        cards.append({
            "title": song["title"],
            "artist": song["artist"],
            "genre": genre,
            "mood": mood,
            "mood_icon": _MOOD_ICONS.get(mood, "🎵"),
            "score": score,
            "score_bar_width": f"{int(score / 5.0 * 100)}%",
            "display_energy": f"{int(song.get('energy', 0) * 100)}%",
            "display_acoustic": f"{int(song.get('acousticness', 0) * 100)}%",
            "colors": colors,
            "reasons": entry.get("reasons", []),
        })
    logger.debug("tool:format_for_ui produced %d cards (theme=%s)", len(cards), theme)
    return {"cards": cards, "theme": theme, "count": len(cards)}


# ---------------------------------------------------------------------------
# Tool 6 — generate_component
# ---------------------------------------------------------------------------

def generate_component(component_type: str, data: dict, framework: str = "html") -> str:
    """
    Scaffold UI component code for displaying Phantom Melody results.

    component_type: "card" | "grid" | "search_bar"
    framework:      "html" | "react"
    data:           dict as returned by format_for_ui (for card/grid), or {} (for search_bar)
    """
    if component_type in ("card", "grid") and framework == "html":
        cards_html = ""
        for card in data.get("cards", []):
            reasons_html = "".join(
                f'<li>{r}</li>' for r in card.get("reasons", [])[:2]
            )
            cards_html += (
                f'\n  <div class="pm-card" style="border-top:4px solid {card["colors"]["bg"]};'
                f'background:{card["colors"]["card_bg"]};">'
                f'\n    <span class="pm-badge" style="background:{card["colors"]["bg"]};color:{card["colors"]["text"]};">{card["genre"]}</span>'
                f'\n    <h3 class="pm-title">{card["title"]}</h3>'
                f'\n    <p class="pm-artist">by {card["artist"]}</p>'
                f'\n    <p class="pm-mood">{card["mood_icon"]} {card["mood"]}</p>'
                f'\n    <div class="pm-bar-track"><div class="pm-bar" style="width:{card["score_bar_width"]};background:{card["colors"]["bg"]};"></div></div>'
                f'\n    <span class="pm-score">{card["score"]:.2f} / 5.0</span>'
                f'\n    <ul class="pm-reasons">{reasons_html}</ul>'
                f'\n  </div>'
            )
        return f"""<!-- Phantom Melody Recommendation Grid — HTML/CSS -->
<style>
.pm-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:1.5rem;padding:2rem;font-family:system-ui,sans-serif;}}
.pm-card{{border-radius:12px;padding:1.5rem;box-shadow:0 4px 16px rgba(0,0,0,.1);}}
.pm-badge{{display:inline-block;padding:.2rem .8rem;border-radius:999px;font-size:.75rem;font-weight:700;text-transform:uppercase;margin-bottom:.75rem;}}
.pm-title{{margin:0 0 .25rem;font-size:1.1rem;font-weight:700;}}
.pm-artist{{margin:0 0 .5rem;color:#888;font-size:.9rem;}}
.pm-mood{{margin:0 0 .75rem;font-size:.85rem;}}
.pm-bar-track{{background:#eee;border-radius:999px;height:6px;margin-bottom:.25rem;}}
.pm-bar{{height:6px;border-radius:999px;transition:width .4s ease;}}
.pm-score{{font-size:.8rem;color:#666;}}
.pm-reasons{{margin:.75rem 0 0;padding-left:1.2rem;font-size:.78rem;color:#555;}}
</style>
<div class="pm-grid">{cards_html}
</div>"""

    if component_type in ("card", "grid") and framework == "react":
        return """// Phantom Melody — RecommendationGrid.jsx
import React from 'react';

function RecommendationCard({ title, artist, genre, mood, moodIcon, score, scoreBarWidth, colors, reasons }) {
  return (
    <div style={{ borderTop: `4px solid ${colors.bg}`, background: colors.card_bg,
                  borderRadius: 12, padding: '1.5rem', boxShadow: '0 4px 16px rgba(0,0,0,.1)' }}>
      <span style={{ background: colors.bg, color: colors.text, padding: '.2rem .8rem',
                     borderRadius: 999, fontSize: '.75rem', fontWeight: 700, textTransform: 'uppercase' }}>
        {genre}
      </span>
      <h3 style={{ margin: '.75rem 0 .25rem', fontSize: '1.1rem', fontWeight: 700 }}>{title}</h3>
      <p style={{ color: '#888', fontSize: '.9rem', margin: 0 }}>by {artist}</p>
      <p style={{ fontSize: '.85rem', margin: '.5rem 0' }}>{moodIcon} {mood}</p>
      <div style={{ background: '#eee', borderRadius: 999, height: 6, margin: '.5rem 0' }}>
        <div style={{ width: scoreBarWidth, height: 6, background: colors.bg, borderRadius: 999 }} />
      </div>
      <span style={{ fontSize: '.8rem', color: '#666' }}>{score.toFixed(2)} / 5.0</span>
      <ul style={{ marginTop: '.75rem', paddingLeft: '1.2rem', fontSize: '.78rem', color: '#555' }}>
        {reasons.slice(0, 2).map((r, i) => <li key={i}>{r}</li>)}
      </ul>
    </div>
  );
}

export default function RecommendationGrid({ cards }) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill,minmax(260px,1fr))',
                  gap: '1.5rem', padding: '2rem', fontFamily: 'system-ui,sans-serif' }}>
      {cards.map((card, i) => <RecommendationCard key={i} {...card} />)}
    </div>
  );
}"""

    if component_type == "search_bar" and framework == "html":
        return """<!-- Phantom Melody — Search / Preferences Form -->
<style>
.pm-form-wrap{max-width:640px;margin:2rem auto;font-family:system-ui,sans-serif;}
.pm-form-wrap h1{font-size:1.8rem;font-weight:800;margin-bottom:.25rem;}
.pm-form-wrap p{color:#666;margin-bottom:1.5rem;}
.pm-form{display:grid;grid-template-columns:1fr 1fr;gap:1rem;}
.pm-field{display:flex;flex-direction:column;gap:.3rem;}
.pm-field label{font-size:.8rem;font-weight:600;text-transform:uppercase;color:#888;}
.pm-field select,.pm-field input[type=range]{padding:.5rem .8rem;border:1px solid #ddd;border-radius:8px;font-size:.95rem;}
.pm-submit{grid-column:1/-1;padding:.75rem;background:#667eea;color:#fff;border:none;border-radius:8px;font-size:1rem;font-weight:700;cursor:pointer;}
.pm-submit:hover{background:#5a6fd6;}
@media(max-width:500px){.pm-form{grid-template-columns:1fr;}}
</style>
<div class="pm-form-wrap">
  <h1>🎵 Phantom Melody</h1>
  <p>Tell us what you're in the mood for.</p>
  <form class="pm-form" id="pmPrefForm">
    <div class="pm-field">
      <label for="genre">Genre</label>
      <select id="genre" name="favorite_genre">
        <option value="pop">Pop</option><option value="rock">Rock</option>
        <option value="lofi">Lofi</option><option value="hip-hop">Hip-Hop</option>
        <option value="jazz">Jazz</option><option value="folk">Folk</option>
        <option value="electronic">Electronic</option><option value="ambient">Ambient</option>
        <option value="indie">Indie</option><option value="soul">Soul</option>
      </select>
    </div>
    <div class="pm-field">
      <label for="mood">Mood</label>
      <select id="mood" name="favorite_mood">
        <option value="happy">Happy</option><option value="chill">Chill</option>
        <option value="energetic">Energetic</option><option value="sad">Sad</option>
        <option value="intense">Intense</option><option value="relaxed">Relaxed</option>
        <option value="focused">Focused</option><option value="melancholic">Melancholic</option>
      </select>
    </div>
    <div class="pm-field">
      <label for="energy">Energy (calm → intense)</label>
      <input type="range" id="energy" name="target_energy" min="0" max="1" step="0.05" value="0.5" />
    </div>
    <div class="pm-field">
      <label for="acoustic">Acoustic preference</label>
      <input type="range" id="acoustic" name="acoustic_preference" min="0" max="1" step="0.05" value="0.5" />
    </div>
    <button class="pm-submit" type="submit">Find My Music</button>
  </form>
</div>"""

    if component_type == "search_bar" and framework == "react":
        return """// Phantom Melody — PreferencesForm.jsx
import React, { useState } from 'react';

const GENRES = ['pop','rock','lofi','hip-hop','jazz','folk','electronic','ambient','indie','soul'];
const MOODS  = ['happy','chill','energetic','sad','intense','relaxed','focused','melancholic'];

export default function PreferencesForm({ onSubmit }) {
  const [prefs, setPrefs] = useState({
    favorite_genre: 'pop', favorite_mood: 'chill',
    target_energy: 0.5, acoustic_preference: 0.5,
  });

  const set = (key, val) => setPrefs(p => ({ ...p, [key]: val }));

  const fieldStyle = { display: 'flex', flexDirection: 'column', gap: '.3rem' };
  const labelStyle = { fontSize: '.8rem', fontWeight: 700, textTransform: 'uppercase', color: '#888' };
  const inputStyle = { padding: '.5rem .8rem', border: '1px solid #ddd', borderRadius: 8, fontSize: '.95rem' };

  return (
    <div style={{ maxWidth: 640, margin: '2rem auto', fontFamily: 'system-ui,sans-serif' }}>
      <h1 style={{ fontSize: '1.8rem', fontWeight: 800, margin: 0 }}>🎵 Phantom Melody</h1>
      <p style={{ color: '#666', marginBottom: '1.5rem' }}>Tell us what you&apos;re in the mood for.</p>
      <form onSubmit={e => { e.preventDefault(); onSubmit(prefs); }}
            style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
        <div style={fieldStyle}>
          <label style={labelStyle}>Genre</label>
          <select style={inputStyle} value={prefs.favorite_genre}
                  onChange={e => set('favorite_genre', e.target.value)}>
            {GENRES.map(g => <option key={g} value={g}>{g}</option>)}
          </select>
        </div>
        <div style={fieldStyle}>
          <label style={labelStyle}>Mood</label>
          <select style={inputStyle} value={prefs.favorite_mood}
                  onChange={e => set('favorite_mood', e.target.value)}>
            {MOODS.map(m => <option key={m} value={m}>{m}</option>)}
          </select>
        </div>
        <div style={fieldStyle}>
          <label style={labelStyle}>Energy ({prefs.target_energy.toFixed(2)})</label>
          <input type="range" min="0" max="1" step="0.05" value={prefs.target_energy}
                 onChange={e => set('target_energy', parseFloat(e.target.value))} />
        </div>
        <div style={fieldStyle}>
          <label style={labelStyle}>Acoustic ({prefs.acoustic_preference.toFixed(2)})</label>
          <input type="range" min="0" max="1" step="0.05" value={prefs.acoustic_preference}
                 onChange={e => set('acoustic_preference', parseFloat(e.target.value))} />
        </div>
        <button type="submit"
                style={{ gridColumn: '1/-1', padding: '.75rem', background: '#667eea', color: '#fff',
                         border: 'none', borderRadius: 8, fontSize: '1rem', fontWeight: 700, cursor: 'pointer' }}>
          Find My Music
        </button>
      </form>
    </div>
  );
}"""

    return f"<!-- component_type='{component_type}' framework='{framework}' not yet implemented -->"


TOOL_DISPATCH = {
    "retrieve_songs": retrieve_songs,
    "score_songs": score_songs,
    "apply_guardrails": apply_guardrails,
    "explain_recommendations": explain_recommendations,
    "format_for_ui": format_for_ui,
    "generate_component": generate_component,
}
