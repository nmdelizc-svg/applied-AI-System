"""
Command line runner for the Music Recommender Simulation.

This file helps you quickly run and test your recommender.

You will implement the functions in recommender.py:
- load_songs
- score_song
- recommend_songs
"""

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

# --- Distinct "normal" profiles -------------------------------------------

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
    # High energy (0.9) but sad mood.  The +2 genre bonus and +1 energy
    # similarity can easily bury the mood signal, surfacing upbeat songs
    # instead of genuinely sad ones.
    "name": "Adversarial: High Energy + Sad Mood",
    "favorite_genre": "pop",
    "favorite_mood": "sad",
    "target_energy": 0.90,
    "acoustic_preference": 0.15,
}

GENRE_DESERT = {
    # Genre ("classical") does not exist in the CSV.  The system should
    # still return k songs ranked by the continuous dimensions alone
    # (energy + acousticness), never scoring more than 3.0 / 5.0.
    "name": "Adversarial: Unknown Genre",
    "favorite_genre": "classical",
    "favorite_mood": "relaxed",
    "target_energy": 0.40,
    "acoustic_preference": 0.85,
}

PERFECTLY_NEUTRAL = {
    # Every preference sits at the midpoint (0.5).  Energy and acousticness
    # similarities compress to a narrow band, so genre/mood become the only
    # real tiebreakers.  Also tests that no division-by-zero or NaN occurs.
    "name": "Adversarial: Perfectly Neutral",
    "favorite_genre": "ambient",
    "favorite_mood": "chill",
    "target_energy": 0.50,
    "acoustic_preference": 0.50,
}

EXTREME_ACOUSTIC_SEEKER = {
    # Wants maximum acousticness (1.0) AND maximum energy (1.0) — physically
    # contradictory in practice (fully acoustic songs are rarely high-energy).
    # Tests whether the scoring formula rewards impossible ideals gracefully.
    "name": "Adversarial: Max Acoustic + Max Energy",
    "favorite_genre": "folk",
    "favorite_mood": "intense",
    "target_energy": 1.00,
    "acoustic_preference": 1.00,
}

# ---------------------------------------------------------------------------
# Run all profiles
# ---------------------------------------------------------------------------

ALL_PROFILES = [
    HIGH_ENERGY_POP,
    CHILL_LOFI,
    DEEP_INTENSE_ROCK,
    CONFLICTING_ENERGY_MOOD,
    GENRE_DESERT,
    PERFECTLY_NEUTRAL,
    EXTREME_ACOUSTIC_SEEKER,
]


def run_profile(user_prefs: dict, songs: list, k: int = 5) -> None:
    name = user_prefs.get("name", "Unnamed Profile")
    # Build a clean prefs dict without the display-only "name" key
    prefs = {k: v for k, v in user_prefs.items() if k != "name"}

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


def main() -> None:
    songs = load_songs("data/songs.csv")
    for profile in ALL_PROFILES:
        run_profile(profile, songs, k=5)


if __name__ == "__main__":
    main()
