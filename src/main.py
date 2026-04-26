"""
Command line runner for Phantom Melody v2.0.

Modes:
  python -m src.main           — run all profiles through the full agent pipeline
  python -m src.main --classic — use the original scoring-only path (no LLM)
"""
import argparse
import os
import sys

# Bootstrap logging before any other import
sys.path.insert(0, os.path.dirname(__file__))
from logging_config import setup_logging
setup_logging()

from tabulate import tabulate
from recommender import load_songs, recommend_songs


# ---------------------------------------------------------------------------
# User preference profiles
#
# Each dict contains:
#   favorite_genre      — preferred genre (string match against song CSV)
#   favorite_mood       — preferred emotional mood (string match)
#   target_energy       — ideal energy 0.0–1.0  (0 = very calm, 1 = very intense)
#   acoustic_preference — ideal acousticness 0.0–1.0
#
# Scoring reminder (see recommender.py):
#   genre match   +2.0  |  mood match +1.0
#   energy sim    +1.0  |  acoustic sim +1.0   → max 5.0
# ---------------------------------------------------------------------------

HIGH_ENERGY_POP = {
    "name": "High-Energy Pop",
    "favorite_genre": "pop",
    "favorite_mood": "energetic",
    "target_energy": 0.90,
    "acoustic_preference": 0.10,
}

CHILL_LOFI = {
    "name": "Chill Lofi",
    "favorite_genre": "lofi",
    "favorite_mood": "chill",
    "target_energy": 0.35,
    "acoustic_preference": 0.80,
}

DEEP_INTENSE_ROCK = {
    "name": "Deep Intense Rock",
    "favorite_genre": "rock",
    "favorite_mood": "intense",
    "target_energy": 0.92,
    "acoustic_preference": 0.05,
}

CONFLICTING_ENERGY_MOOD = {
    "name": "Adversarial: High Energy + Sad Mood",
    "favorite_genre": "pop",
    "favorite_mood": "sad",
    "target_energy": 0.90,
    "acoustic_preference": 0.15,
}

GENRE_DESERT = {
    "name": "Adversarial: Unknown Genre",
    "favorite_genre": "classical",
    "favorite_mood": "relaxed",
    "target_energy": 0.40,
    "acoustic_preference": 0.85,
}

PERFECTLY_NEUTRAL = {
    "name": "Adversarial: Perfectly Neutral",
    "favorite_genre": "ambient",
    "favorite_mood": "chill",
    "target_energy": 0.50,
    "acoustic_preference": 0.50,
}

EXTREME_ACOUSTIC_SEEKER = {
    "name": "Adversarial: Max Acoustic + Max Energy",
    "favorite_genre": "folk",
    "favorite_mood": "intense",
    "target_energy": 1.00,
    "acoustic_preference": 1.00,
}

ALL_PROFILES = [
    HIGH_ENERGY_POP,
    CHILL_LOFI,
    DEEP_INTENSE_ROCK,
    CONFLICTING_ENERGY_MOOD,
    GENRE_DESERT,
    PERFECTLY_NEUTRAL,
    EXTREME_ACOUSTIC_SEEKER,
]


# ---------------------------------------------------------------------------
# Classic (scoring-only) path — no LLM, no API key required
# ---------------------------------------------------------------------------

def run_profile(user_prefs: dict, songs: list, k: int = 5) -> None:
    name = user_prefs.get("name", "Unnamed Profile")
    prefs = {key: v for key, v in user_prefs.items() if key != "name"}

    print("\n" + "=" * 72)
    print(f"  Profile : {name}")
    print(f"  Genre   : {prefs['favorite_genre']}    Mood: {prefs['favorite_mood']}")
    print(f"  Energy  : {prefs['target_energy']}       Acoustic: {prefs['acoustic_preference']}")
    print("=" * 72)

    recommendations = recommend_songs(prefs, songs, k=k)

    rows = []
    for rank, (song, score, reasons) in enumerate(recommendations, start=1):
        title_artist = f"{song['title']}\n  by {song['artist']}"
        score_str = f"{score:.2f} / 5.0"
        reasons_str = "\n".join(f"* {r}" for r in reasons)
        rows.append([rank, title_artist, score_str, reasons_str])

    headers = ["#", "Song / Artist", "Score", "Reasons"]
    print(tabulate(rows, headers=headers, tablefmt="grid"))
    print()


# ---------------------------------------------------------------------------
# Agent path — RAG + Claude agentic loop + NLG explanations
# ---------------------------------------------------------------------------

def run_profile_agent(user_prefs: dict, songs: list, k: int = 5) -> None:
    from agent.orchestrator import run

    name = user_prefs.get("name", "Unnamed Profile")
    prefs = {key: v for key, v in user_prefs.items() if key != "name"}

    print("\n" + "=" * 72)
    print(f"  Profile : {name}  [agent mode]")
    print(f"  Genre   : {prefs['favorite_genre']}    Mood: {prefs['favorite_mood']}")
    print(f"  Energy  : {prefs['target_energy']}       Acoustic: {prefs['acoustic_preference']}")
    print("=" * 72)

    result = run(prefs, songs, k=k)

    if not result["ok"]:
        print("  [ERROR] Input validation failed:")
        for err in result["errors"]:
            print(f"    - {err}")
        print()
        return

    if result["warnings"]:
        print("  [WARNINGS]")
        for w in result["warnings"]:
            print(f"    ! {w}")
        print()

    print(result["agent_response"])
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Phantom Melody v2.0 music recommender")
    parser.add_argument(
        "--classic",
        action="store_true",
        help="Use the original scoring-only path (no LLM, no API key required)",
    )
    args = parser.parse_args()

    songs = load_songs("data/songs.csv")

    if args.classic:
        for profile in ALL_PROFILES:
            run_profile(profile, songs, k=5)
    else:
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        for profile in ALL_PROFILES:
            run_profile_agent(profile, songs, k=5)


if __name__ == "__main__":
    main()
