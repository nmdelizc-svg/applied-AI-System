"""
Regression tests for the scoring engine against all 7 user profiles.
These tests are fully offline — no API key required.
"""
import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from recommender import score_song, recommend_songs, load_songs, Recommender, Song, UserProfile

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "songs.csv")


@pytest.fixture(scope="module")
def songs():
    return load_songs(CSV_PATH)


# ---------------------------------------------------------------------------
# score_song unit tests
# ---------------------------------------------------------------------------

def _pop_song():
    return {"id": 1, "title": "Sunrise City", "artist": "Neon Echo", "genre": "pop",
            "mood": "happy", "energy": 0.82, "tempo_bpm": 118, "valence": 0.84,
            "danceability": 0.79, "acousticness": 0.18}

def _pop_prefs():
    return {"favorite_genre": "pop", "favorite_mood": "happy",
            "target_energy": 0.82, "acoustic_preference": 0.18}


def test_score_perfect_match_near_max(songs):
    score, reasons = score_song(_pop_song(), _pop_prefs())
    assert score > 4.5, f"Perfect match should score near 5.0, got {score}"


def test_score_returns_reasons_list():
    score, reasons = score_song(_pop_song(), _pop_prefs())
    assert isinstance(reasons, list)
    assert len(reasons) == 4


def test_score_max_is_five():
    score, _ = score_song(_pop_song(), _pop_prefs())
    assert score <= 5.0


def test_score_genre_mismatch_reduces_score():
    prefs = _pop_prefs()
    song = _pop_song()
    song["genre"] = "metal"
    score_match, _ = score_song(_pop_song(), prefs)
    score_miss, _ = score_song(song, prefs)
    assert score_match > score_miss


def test_score_mood_partial_credit():
    # sad / melancholic should give partial credit
    prefs = {"favorite_genre": "folk", "favorite_mood": "sad",
             "target_energy": 0.35, "acoustic_preference": 0.85}
    song = {"id": 19, "title": "Waves of Regret", "artist": "Ember Shore", "genre": "soul",
            "mood": "melancholic", "energy": 0.44, "tempo_bpm": 76, "valence": 0.38,
            "danceability": 0.52, "acousticness": 0.55}
    score, reasons = score_song(song, prefs)
    mood_reason = next((r for r in reasons if "partial" in r), None)
    assert mood_reason is not None, "Expected partial mood credit for sad/melancholic"


# ---------------------------------------------------------------------------
# recommend_songs — all 7 profiles
# ---------------------------------------------------------------------------

def _run(prefs, songs, k=5):
    results = recommend_songs(prefs, songs, k=k)
    assert len(results) == k, f"Expected {k} results, got {len(results)}"
    scores = [r[1] for r in results]
    assert scores == sorted(scores, reverse=True), "Results not sorted by score"
    for _, score, reasons in results:
        assert 0.0 <= score <= 5.0
        assert isinstance(reasons, list)
    return results


def test_high_energy_pop(songs):
    prefs = {"favorite_genre": "pop", "favorite_mood": "energetic",
             "target_energy": 0.90, "acoustic_preference": 0.10}
    results = _run(prefs, songs)
    # Top song should be a pop song (Gym Hero or Sunrise City)
    top_song = results[0][0]
    assert top_song["genre"] == "pop"


def test_chill_lofi(songs):
    prefs = {"favorite_genre": "lofi", "favorite_mood": "chill",
             "target_energy": 0.35, "acoustic_preference": 0.80}
    results = _run(prefs, songs)
    top_song = results[0][0]
    assert top_song["genre"] == "lofi"


def test_deep_intense_rock(songs):
    prefs = {"favorite_genre": "rock", "favorite_mood": "intense",
             "target_energy": 0.92, "acoustic_preference": 0.05}
    results = _run(prefs, songs)
    top_song = results[0][0]
    assert top_song["genre"] == "rock"


def test_conflicting_energy_mood(songs):
    prefs = {"favorite_genre": "pop", "favorite_mood": "sad",
             "target_energy": 0.90, "acoustic_preference": 0.15}
    results = _run(prefs, songs)
    # Score gap between rank 1 and 2 should be < 1.5 (no single factor dominating)
    gap = results[0][1] - results[1][1]
    assert gap < 1.5, f"Score gap {gap:.2f} too large — likely genre dominating"


def test_genre_desert_max_score(songs):
    prefs = {"favorite_genre": "classical", "favorite_mood": "relaxed",
             "target_energy": 0.40, "acoustic_preference": 0.85}
    results = _run(prefs, songs)
    best_score = results[0][1]
    assert best_score <= 3.0, f"Genre desert score {best_score:.2f} should be ≤ 3.0"


def test_perfectly_neutral_returns_k(songs):
    prefs = {"favorite_genre": "ambient", "favorite_mood": "chill",
             "target_energy": 0.50, "acoustic_preference": 0.50}
    results = _run(prefs, songs)
    assert len(results) == 5


def test_extreme_acoustic_seeker(songs):
    prefs = {"favorite_genre": "folk", "favorite_mood": "intense",
             "target_energy": 1.00, "acoustic_preference": 1.00}
    results = _run(prefs, songs)
    # Should return 5 results even with contradictory preferences
    assert len(results) == 5


# ---------------------------------------------------------------------------
# Recommender OOP class
# ---------------------------------------------------------------------------

def test_recommender_class_returns_song_objects(songs):
    song_objs = [
        Song(id=s["id"], title=s["title"], artist=s["artist"], genre=s["genre"],
             mood=s["mood"], energy=s["energy"], tempo_bpm=s["tempo_bpm"],
             valence=s["valence"], danceability=s["danceability"],
             acousticness=s["acousticness"])
        for s in songs
    ]
    user = UserProfile(favorite_genre="pop", favorite_mood="happy",
                       target_energy=0.80, acoustic_preference=0.20)
    rec = Recommender(song_objs)
    results = rec.recommend(user, k=3)
    assert len(results) == 3
    assert all(isinstance(r, Song) for r in results)


def test_recommender_explain_returns_string(songs):
    song_obj = Song(id=1, title="Sunrise City", artist="Neon Echo", genre="pop",
                    mood="happy", energy=0.82, tempo_bpm=118, valence=0.84,
                    danceability=0.79, acousticness=0.18)
    user = UserProfile(favorite_genre="pop", favorite_mood="happy",
                       target_energy=0.80, acoustic_preference=0.20)
    rec = Recommender([song_obj])
    explanation = rec.explain_recommendation(user, song_obj)
    assert isinstance(explanation, str)
    assert len(explanation) > 0
