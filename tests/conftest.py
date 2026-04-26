import os
import sys
import pytest

# Make src/ importable without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


@pytest.fixture
def sample_songs():
    from recommender import load_songs
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "songs.csv")
    return load_songs(csv_path)


@pytest.fixture
def high_energy_pop_prefs():
    return {"favorite_genre": "pop", "favorite_mood": "energetic",
            "target_energy": 0.90, "acoustic_preference": 0.10}


@pytest.fixture
def chill_lofi_prefs():
    return {"favorite_genre": "lofi", "favorite_mood": "chill",
            "target_energy": 0.35, "acoustic_preference": 0.80}


@pytest.fixture
def genre_desert_prefs():
    return {"favorite_genre": "classical", "favorite_mood": "relaxed",
            "target_energy": 0.40, "acoustic_preference": 0.85}


@pytest.fixture
def neutral_prefs():
    return {"favorite_genre": "ambient", "favorite_mood": "chill",
            "target_energy": 0.50, "acoustic_preference": 0.50}
