"""
Single-turn entry point: validates input, runs the agent, returns structured output.
"""
import json
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from guardrails.input_validator import validate_user_prefs
from agent.tools import TOOL_SCHEMAS, TOOL_DISPATCH, set_songs
from agent.agent import run_agent_turn

logger = logging.getLogger(__name__)


def _prefs_to_query(prefs: dict) -> str:
    """Build a natural language query string from structured user preferences."""
    parts = []
    if prefs.get("favorite_genre"):
        parts.append(prefs["favorite_genre"])
    if prefs.get("favorite_mood"):
        parts.append(prefs["favorite_mood"])
    energy = prefs.get("target_energy", 0.5)
    if energy >= 0.75:
        parts.append("high energy")
    elif energy <= 0.35:
        parts.append("low energy calm")
    else:
        parts.append("moderate energy")
    acoustic = prefs.get("acoustic_preference", 0.5)
    if acoustic >= 0.7:
        parts.append("acoustic")
    elif acoustic <= 0.2:
        parts.append("electric non-acoustic")
    return " ".join(parts)


def run(user_prefs: dict, songs: list, k: int = 5) -> dict:
    """
    Full pipeline for one recommendation turn.

    Args:
        user_prefs: Dict with favorite_genre, favorite_mood, target_energy, acoustic_preference.
        songs:      Full list of song dicts (loaded from CSV).
        k:          Number of recommendations to return.

    Returns:
        {
            "ok": bool,
            "errors": list[str],
            "warnings": list[str],
            "agent_response": str,
            "recommendations": list | None,
        }
    """
    logger.info(
        "Orchestrator: running for genre=%s mood=%s energy=%.2f acoustic=%.2f",
        user_prefs.get("favorite_genre"), user_prefs.get("favorite_mood"),
        user_prefs.get("target_energy", 0), user_prefs.get("acoustic_preference", 0),
    )

    validation = validate_user_prefs(user_prefs)
    if not validation.ok:
        logger.error("Input validation failed: %s", validation.errors)
        return {
            "ok": False,
            "errors": validation.errors,
            "warnings": validation.warnings,
            "agent_response": None,
            "recommendations": None,
        }

    # Make songs available to the tool functions
    set_songs(songs)

    query = _prefs_to_query(user_prefs)
    user_message = (
        f"Please recommend {k} songs for a user with these preferences: "
        f"{json.dumps(user_prefs, indent=2)}\n\n"
        f"Semantic query for retrieval: \"{query}\"\n\n"
        f"Use the tools in order: retrieve_songs → score_songs → apply_guardrails → explain_recommendations. "
        f"Pass k={k} to apply_guardrails. "
        f"After getting the explanation data, write a short friendly paragraph for each song."
    )

    try:
        agent_response = run_agent_turn(
            user_message=user_message,
            tool_schemas=TOOL_SCHEMAS,
            tool_dispatch=TOOL_DISPATCH,
        )
    except EnvironmentError as exc:
        logger.error("Agent environment error: %s", exc)
        return {
            "ok": False,
            "errors": [str(exc)],
            "warnings": validation.warnings,
            "agent_response": None,
            "recommendations": None,
        }
    except Exception as exc:
        logger.error("Agent raised unexpected error: %s", exc, exc_info=True)
        return {
            "ok": False,
            "errors": [f"Agent error: {exc}"],
            "warnings": validation.warnings,
            "agent_response": None,
            "recommendations": None,
        }

    return {
        "ok": True,
        "errors": [],
        "warnings": validation.warnings,
        "agent_response": agent_response,
        "recommendations": None,
    }
