import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from guardrails.input_validator import validate_user_prefs, KNOWN_MOODS, KNOWN_GENRES
from guardrails.output_validator import enforce_artist_diversity, check_score_floor


# ---------------------------------------------------------------------------
# Input validator tests
# ---------------------------------------------------------------------------

def _valid_prefs(**overrides):
    base = {
        "favorite_genre": "pop",
        "favorite_mood": "happy",
        "target_energy": 0.8,
        "acoustic_preference": 0.2,
    }
    base.update(overrides)
    return base


def test_valid_prefs_passes():
    result = validate_user_prefs(_valid_prefs())
    assert result.ok
    assert result.errors == []


def test_energy_above_one_fails():
    result = validate_user_prefs(_valid_prefs(target_energy=1.5))
    assert not result.ok
    assert any("target_energy" in e for e in result.errors)


def test_energy_below_zero_fails():
    result = validate_user_prefs(_valid_prefs(target_energy=-0.1))
    assert not result.ok
    assert any("target_energy" in e for e in result.errors)


def test_acousticness_out_of_range_fails():
    result = validate_user_prefs(_valid_prefs(acoustic_preference=1.2))
    assert not result.ok
    assert any("acoustic_preference" in e for e in result.errors)


def test_both_out_of_range_produces_two_errors():
    result = validate_user_prefs(_valid_prefs(target_energy=2.0, acoustic_preference=-0.5))
    assert not result.ok
    assert len(result.errors) == 2


def test_unknown_mood_produces_warning_not_error():
    result = validate_user_prefs(_valid_prefs(favorite_mood="dreamy"))
    assert result.ok
    assert len(result.errors) == 0
    assert any("dreamy" in w for w in result.warnings)


def test_genre_desert_produces_warning_not_error():
    result = validate_user_prefs(_valid_prefs(favorite_genre="classical"))
    assert result.ok
    assert any("classical" in w for w in result.warnings)


def test_missing_energy_is_error():
    prefs = _valid_prefs()
    del prefs["target_energy"]
    result = validate_user_prefs(prefs)
    assert not result.ok
    assert any("target_energy" in e for e in result.errors)


def test_known_moods_not_empty():
    assert len(KNOWN_MOODS) >= 10


def test_known_genres_not_empty():
    assert len(KNOWN_GENRES) >= 10


# ---------------------------------------------------------------------------
# Output validator tests
# ---------------------------------------------------------------------------

def _make_song(song_id, title, artist, score=3.0):
    song = {"id": song_id, "title": title, "artist": artist, "genre": "pop",
            "mood": "happy", "energy": 0.8, "tempo_bpm": 120, "valence": 0.7,
            "danceability": 0.7, "acousticness": 0.1}
    return (song, score, [])


def test_diversity_removes_third_entry_from_same_artist():
    recs = [
        _make_song(1, "Song A", "Neon Echo", 4.5),
        _make_song(2, "Song B", "Neon Echo", 4.0),
        _make_song(3, "Song C", "Neon Echo", 3.5),
        _make_song(4, "Song D", "Other Artist", 3.0),
        _make_song(5, "Song E", "Another", 2.5),
    ]
    full_ranked = recs + [_make_song(6, "Song F", "Fresh Artist", 2.0)]
    enforced = enforce_artist_diversity(recs[:3], full_ranked, max_per_artist=2)
    artists = [e[0]["artist"] for e in enforced]
    assert artists.count("Neon Echo") <= 2


def test_diversity_preserves_order_when_no_violation():
    recs = [
        _make_song(1, "Song A", "Artist 1", 4.5),
        _make_song(2, "Song B", "Artist 2", 4.0),
        _make_song(3, "Song C", "Artist 3", 3.5),
    ]
    enforced = enforce_artist_diversity(recs, recs, max_per_artist=2)
    assert [e[0]["id"] for e in enforced] == [1, 2, 3]


def test_score_floor_warns_when_below_threshold():
    recs = [_make_song(1, "Song A", "Artist X", 1.2)]
    warnings = check_score_floor(recs, min_score=1.5)
    assert len(warnings) == 1
    assert "1.20" in warnings[0]


def test_score_floor_no_warning_above_threshold():
    recs = [_make_song(1, "Song A", "Artist X", 3.0)]
    warnings = check_score_floor(recs, min_score=1.5)
    assert warnings == []


def test_score_floor_empty_list():
    warnings = check_score_floor([])
    assert warnings == []
