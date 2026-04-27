from typing import List, Dict, Tuple
from dataclasses import dataclass, field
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
    spotify_url: str = ""
    preview_url: str = ""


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
    target_valence: float = 0.5
    target_danceability: float = 0.5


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
            "target_valence": user.target_valence,
            "target_danceability": user.target_danceability,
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
# ---------------------------------------------------------------------------
# Mood → audio feature hints.  Used as fallback targets when user_prefs
# does not carry explicit target_valence / target_danceability values.
# ---------------------------------------------------------------------------
MOOD_AUDIO_HINTS: Dict[str, Tuple[float, float]] = {
    # mood          (target_valence, target_danceability)
    "happy":        (0.85, 0.65),
    "dance":        (0.70, 0.90),
    "euphoric":     (0.90, 0.75),
    "uplifting":    (0.80, 0.60),
    "energetic":    (0.70, 0.75),
    "chill":        (0.55, 0.45),
    "relaxed":      (0.60, 0.40),
    "focused":      (0.50, 0.35),
    "sad":          (0.20, 0.30),
    "melancholic":  (0.25, 0.30),
    "moody":        (0.30, 0.35),
    "intense":      (0.50, 0.60),
    "aggressive":   (0.40, 0.55),
    "romantic":     (0.65, 0.50),
    "nostalgic":    (0.45, 0.40),
}


def _mood_audio_hints(mood: str) -> Tuple[float, float]:
    """Return (target_valence, target_danceability) inferred from mood name."""
    return MOOD_AUDIO_HINTS.get(mood.lower(), (0.5, 0.5))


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
                "spotify_url":  row.get("spotify_url", ""),
                "preview_url":  row.get("preview_url", ""),
            })
    return songs


def score_song(song: Dict, user_prefs: Dict) -> Tuple[float, List[str]]:
    """Score one song against user preferences (max 7.0) and return (score, per-dimension reasons)."""
    reasons = []

    energy_sim = round(1.0 - abs(song["energy"] - user_prefs["target_energy"]), 2)
    acoustic_sim = round(1.0 - abs(song["acousticness"] - user_prefs["acoustic_preference"]), 2)

    # valence and danceability: fall back to mood-derived hints when not explicit
    _tv_hint, _td_hint = _mood_audio_hints(user_prefs.get("favorite_mood", ""))
    target_valence = user_prefs.get("target_valence", _tv_hint)
    target_danceability = user_prefs.get("target_danceability", _td_hint)
    valence_sim = round(1.0 - abs(song["valence"] - target_valence), 2)
    dance_sim = round(1.0 - abs(song["danceability"] - target_danceability), 2)

    genre_match = song["genre"] == user_prefs["favorite_genre"]
    if genre_match:
        reasons.append(f"genre match: {song['genre']} (+2.0)")
    else:
        reasons.append(f"genre: {song['genre']} != {user_prefs['favorite_genre']} (+0.0)")

    if song["mood"] == user_prefs["favorite_mood"]:
        mood_sim = 1.0
        reasons.append(f"mood match: {song['mood']} (+1.0)")
    else:
        mood_sim = MOOD_SIMILARITY.get((user_prefs["favorite_mood"], song["mood"]), 0.0)
        if mood_sim > 0:
            reasons.append(
                f"mood partial: {song['mood']} ~ {user_prefs['favorite_mood']}"
                f" (+{mood_sim:.1f})"
            )
        else:
            reasons.append(f"mood: {song['mood']} != {user_prefs['favorite_mood']} (+0.0)")

    energy_label = "spot on" if energy_sim >= 0.9 else "close" if energy_sim >= 0.7 else "fair" if energy_sim >= 0.5 else "far off"
    reasons.append(
        f"energy similarity: +{energy_sim:.2f}"
        f"  [song {song['energy']} | target {user_prefs['target_energy']}]  -- {energy_label}"
    )

    acoustic_label = "spot on" if acoustic_sim >= 0.85 else "close" if acoustic_sim >= 0.65 else "fair" if acoustic_sim >= 0.5 else "far off"
    reasons.append(
        f"acousticness similarity: +{acoustic_sim:.2f}"
        f"  [song {song['acousticness']} | target {user_prefs['acoustic_preference']}]  -- {acoustic_label}"
    )

    valence_label = "spot on" if valence_sim >= 0.9 else "close" if valence_sim >= 0.7 else "fair" if valence_sim >= 0.5 else "far off"
    reasons.append(
        f"valence similarity: +{valence_sim:.2f}"
        f"  [song {song['valence']} | target {target_valence:.2f}]  -- {valence_label}"
    )

    dance_label = "spot on" if dance_sim >= 0.9 else "close" if dance_sim >= 0.7 else "fair" if dance_sim >= 0.5 else "far off"
    reasons.append(
        f"danceability similarity: +{dance_sim:.2f}"
        f"  [song {song['danceability']} | target {target_danceability:.2f}]  -- {dance_label}"
    )

    # Weights: genre=2.0 (2x), mood/energy/acoustic/valence/dance=1.0 each. Max score=7.0.
    score = (2.0 if genre_match else 0.0) + mood_sim + energy_sim + acoustic_sim + valence_sim + dance_sim

    return round(score, 3), reasons


def recommend_songs(user_prefs: Dict, songs: List[Dict], k: int = 5) -> List[Tuple[Dict, float, List[str]]]:
    """Score all songs, sort by score descending, and return the top k as (song, score, reasons) tuples."""
    scored = [
        (song, *score_song(song, user_prefs))
        for song in songs
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]
