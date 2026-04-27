"""
Tool functions registered with the Claude agent.
Each function is the actual Python implementation;
TOOL_SCHEMAS contains the Anthropic API-format schema dicts.
"""
import logging

from src.recommender import score_song, recommend_songs
from src.guardrails.output_validator import enforce_artist_diversity, check_score_floor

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
        from src.rag.retriever import retrieve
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
            "and return them ranked by score descending (max score 7.0)."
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
]

TOOL_DISPATCH = {
    "retrieve_songs": retrieve_songs,
    "score_songs": score_songs,
    "apply_guardrails": apply_guardrails,
    "explain_recommendations": explain_recommendations,
}
