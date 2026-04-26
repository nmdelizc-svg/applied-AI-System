from typing import List, Dict, Tuple
from dataclasses import dataclass
import csv
import logging

logger = logging.getLogger(__name__)


@dataclass
class Song:
    """
    Represents a song and its attributes.
    Required by tests/test_recommender.py
    """
    id: int
    title: str
    artist: str
    genre: str
    mood: str
    energy: float
    tempo_bpm: float
    valence: float
    danceability: float
    acousticness: float


@dataclass
class UserProfile:
    """
    Represents a user's taste preferences.
    Required by tests/test_recommender.py
    """
    favorite_genre: str
    favorite_mood: str
    target_energy: float
    acoustic_preference: float  # 0.0 = hates acoustic, 1.0 = loves acoustic


class Recommender:
    """
    OOP implementation of the recommendation logic.
    Required by tests/test_recommender.py
    """
    def __init__(self, songs: List[Song]):
        self.songs = songs

    def recommend(self, user: UserProfile, k: int = 5) -> List[Song]:
        prefs = {
            "favorite_genre": user.favorite_genre,
            "favorite_mood": user.favorite_mood,
            "target_energy": user.target_energy,
            "acoustic_preference": user.acoustic_preference,
        }
        song_dicts = [s.__dict__ for s in self.songs]
        results = recommend_songs(prefs, song_dicts, k=k)
        scored_ids = {r[0]["id"]: r[1] for r in results}
        ranked = sorted(
            [s for s in self.songs if s.id in scored_ids],
            key=lambda s: scored_ids[s.id],
            reverse=True,
        )
        return ranked

    def explain_recommendation(self, user: UserProfile, song: Song) -> str:
        prefs = {
            "favorite_genre": user.favorite_genre,
            "favorite_mood": user.favorite_mood,
            "target_energy": user.target_energy,
            "acoustic_preference": user.acoustic_preference,
        }
        _, reasons = score_song(song.__dict__, prefs)
        return "\n".join(f"* {r}" for r in reasons)


# ---------------------------------------------------------------------------
# Mood similarity table — partial credit for related moods.
# Exact match → +1.0 (handled separately in score_song).
# Closely related (e.g. sad/melancholic) → +0.5.
# Loosely related (e.g. chill/focused) → +0.3.
# No entry → +0.0.
# ---------------------------------------------------------------------------
MOOD_SIMILARITY: Dict[Tuple[str, str], float] = {
    ("sad",        "melancholic"): 0.5,  ("melancholic", "sad"):        0.5,
    ("intense",    "aggressive"):  0.5,  ("aggressive",  "intense"):    0.5,
    ("intense",    "energetic"):   0.5,  ("energetic",   "intense"):    0.5,
    ("energetic",  "aggressive"):  0.3,  ("aggressive",  "energetic"):  0.3,
    ("happy",      "euphoric"):    0.5,  ("euphoric",    "happy"):      0.5,
    ("happy",      "uplifting"):   0.5,  ("uplifting",   "happy"):      0.5,
    ("euphoric",   "uplifting"):   0.5,  ("uplifting",   "euphoric"):   0.5,
    ("chill",      "relaxed"):     0.5,  ("relaxed",     "chill"):      0.5,
    ("chill",      "focused"):     0.3,  ("focused",     "chill"):      0.3,
    ("relaxed",    "focused"):     0.3,  ("focused",     "relaxed"):    0.3,
    ("moody",      "melancholic"): 0.4,  ("melancholic", "moody"):      0.4,
    ("moody",      "sad"):         0.3,  ("sad",         "moody"):      0.3,
}

# ---------------------------------------------------------------------------
# Scoring weights
# Genre match      : 0.0–2.0, scaled by continuous fit:
#                    genre_bonus = 2.0 * (energy_sim + acoustic_sim) / 2
#                    Full +2.0 only when both continuous sims are perfect (1.0).
#                    Prevents genre alone from rescuing a poorly-fitting song.
# Mood match       : 0.0–1.0 — exact match +1.0; partial via MOOD_SIMILARITY table
# Energy sim       : 0.0–1.0 — 1.0 - abs(song_energy - target_energy)
# Acousticness sim : 0.0–1.0 — 1.0 - abs(song_acousticness - acoustic_preference)
# Max score        :  5.0
# ---------------------------------------------------------------------------

def load_songs(csv_path: str) -> List[Dict]:
    """Parse a CSV file of songs and return a list of dicts with typed numeric fields."""
    logger.info("Loading songs from %s", csv_path)
    songs = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            songs.append({
                "id":           int(row["id"]),
                "title":        row["title"],
                "artist":       row["artist"],
                "genre":        row["genre"],
                "mood":         row["mood"],
                "energy":       float(row["energy"]),
                "tempo_bpm":    float(row["tempo_bpm"]),
                "valence":      float(row["valence"]),
                "danceability": float(row["danceability"]),
                "acousticness": float(row["acousticness"]),
            })
    return songs


def score_song(song: Dict, user_prefs: Dict) -> Tuple[float, List[str]]:
    """Score one song against user preferences (max 5.0) and return (score, per-dimension reasons)."""
    score = 0.0
    reasons = []

    # Compute continuous similarities first — required for the scaled genre bonus.
    energy_sim = round(1.0 - abs(song["energy"] - user_prefs["target_energy"]), 2)
    acoustic_sim = round(1.0 - abs(song["acousticness"] - user_prefs["acoustic_preference"]), 2)

    # Genre match — bonus scales with continuous fit so a genre hit can't rescue
    # a song that's far off on energy and acousticness.
    # genre_bonus = 2.0 * average(energy_sim, acoustic_sim)  →  range [0.0, 2.0]
    continuous_avg = (energy_sim + acoustic_sim) / 2.0
    if song["genre"] == user_prefs["favorite_genre"]:
        genre_bonus = round(2.0 * continuous_avg, 2)
        score += genre_bonus
        reasons.append(
            f"genre match: {song['genre']} (+{genre_bonus:.2f}"
            f", scaled from max 2.0 by continuous avg {continuous_avg:.2f})"
        )
    else:
        reasons.append(f"genre: {song['genre']} != {user_prefs['favorite_genre']} (+0.0)")

    # Mood match — exact +1.0; partial credit for related moods via MOOD_SIMILARITY
    if song["mood"] == user_prefs["favorite_mood"]:
        mood_score = 1.0
        reasons.append(f"mood match: {song['mood']} (+1.0)")
    else:
        mood_score = MOOD_SIMILARITY.get((user_prefs["favorite_mood"], song["mood"]), 0.0)
        if mood_score > 0:
            reasons.append(
                f"mood partial: {song['mood']} ~ {user_prefs['favorite_mood']}"
                f" (+{mood_score:.1f})"
            )
        else:
            reasons.append(f"mood: {song['mood']} != {user_prefs['favorite_mood']} (+0.0)")
    score += mood_score

    # Energy similarity
    score += energy_sim
    energy_label = "spot on" if energy_sim >= 0.9 else "close" if energy_sim >= 0.7 else "fair" if energy_sim >= 0.5 else "far off"
    reasons.append(
        f"energy similarity: +{energy_sim:.2f}"
        f"  [song {song['energy']} | target {user_prefs['target_energy']}]  -- {energy_label}"
    )

    # Acousticness similarity
    score += acoustic_sim
    acoustic_label = "spot on" if acoustic_sim >= 0.85 else "close" if acoustic_sim >= 0.65 else "fair" if acoustic_sim >= 0.5 else "far off"
    reasons.append(
        f"acousticness similarity: +{acoustic_sim:.2f}"
        f"  [song {song['acousticness']} | target {user_prefs['acoustic_preference']}]  -- {acoustic_label}"
    )

    return round(score, 3), reasons


def recommend_songs(user_prefs: Dict, songs: List[Dict], k: int = 5) -> List[Tuple[Dict, float, List[str]]]:
    """Score all songs, sort by score descending, and return the top k as (song, score, reasons) tuples."""
    scored = [
        (song, *score_song(song, user_prefs))
        for song in songs
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]
