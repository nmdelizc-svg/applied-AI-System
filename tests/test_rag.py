"""
RAG embed + retrieve smoke tests.
Requires: pip install chromadb sentence-transformers
Skipped automatically if those packages are not installed.
"""
import os
import sys
import tempfile
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

chromadb = pytest.importorskip("chromadb", reason="chromadb not installed")
pytest.importorskip("sentence_transformers", reason="sentence-transformers not installed")

from rag.embedder import song_to_text, build_index, COLLECTION_NAME
from rag.retriever import retrieve


SAMPLE_SONGS = [
    {"id": 1, "title": "Sunrise City", "artist": "Neon Echo", "genre": "pop",
     "mood": "happy", "energy": 0.82, "tempo_bpm": 118, "valence": 0.84,
     "danceability": 0.79, "acousticness": 0.18},
    {"id": 17, "title": "Soft Ruins", "artist": "Maeve Hollow", "genre": "folk",
     "mood": "sad", "energy": 0.30, "tempo_bpm": 68, "valence": 0.28,
     "danceability": 0.42, "acousticness": 0.91},
    {"id": 7, "title": "Coffee Shop Stories", "artist": "Slow Stereo", "genre": "jazz",
     "mood": "relaxed", "energy": 0.37, "tempo_bpm": 90, "valence": 0.71,
     "danceability": 0.54, "acousticness": 0.89},
    {"id": 14, "title": "Iron Bloom", "artist": "Shatter Kings", "genre": "metal",
     "mood": "aggressive", "energy": 0.97, "tempo_bpm": 168, "valence": 0.30,
     "danceability": 0.55, "acousticness": 0.03},
    {"id": 16, "title": "Elevation Drop", "artist": "Skyfield", "genre": "edm",
     "mood": "euphoric", "energy": 0.96, "tempo_bpm": 140, "valence": 0.85,
     "danceability": 0.92, "acousticness": 0.04},
]


@pytest.fixture(scope="module")
def temp_db(tmp_path_factory):
    db_path = str(tmp_path_factory.mktemp("chroma"))
    build_index(SAMPLE_SONGS, db_path=db_path, collection_name="test_songs")
    return db_path


def test_song_to_text_contains_title():
    text = song_to_text(SAMPLE_SONGS[0])
    assert "Sunrise City" in text
    assert "Neon Echo" in text
    assert "pop" in text


def test_song_to_text_contains_numeric_fields():
    text = song_to_text(SAMPLE_SONGS[1])
    assert "0.91" in text  # acousticness
    assert "68" in text    # tempo


def test_build_index_creates_collection(temp_db):
    import chromadb as _chromadb
    client = _chromadb.PersistentClient(path=temp_db)
    collection = client.get_collection("test_songs")
    assert collection.count() == len(SAMPLE_SONGS)


def test_retrieve_returns_correct_count(temp_db, monkeypatch):
    import rag.retriever as ret_module
    monkeypatch.setattr(ret_module, "_DB_PATH", temp_db)
    monkeypatch.setattr(ret_module, "COLLECTION_NAME", "test_songs")
    monkeypatch.setattr(ret_module, "_collection", None)
    monkeypatch.setattr(ret_module, "_client", None)

    results = ret_module.retrieve("acoustic folk sad music", k=3)
    assert len(results) == 3


def test_retrieve_acoustic_folk_returns_soft_ruins(temp_db, monkeypatch):
    import rag.retriever as ret_module
    monkeypatch.setattr(ret_module, "_DB_PATH", temp_db)
    monkeypatch.setattr(ret_module, "COLLECTION_NAME", "test_songs")
    monkeypatch.setattr(ret_module, "_collection", None)
    monkeypatch.setattr(ret_module, "_client", None)

    results = ret_module.retrieve("acoustic folk music for a quiet evening", k=3)
    titles = [r["title"] for r in results]
    assert "Soft Ruins" in titles


def test_retrieve_song_dicts_have_correct_types(temp_db, monkeypatch):
    import rag.retriever as ret_module
    monkeypatch.setattr(ret_module, "_DB_PATH", temp_db)
    monkeypatch.setattr(ret_module, "COLLECTION_NAME", "test_songs")
    monkeypatch.setattr(ret_module, "_collection", None)
    monkeypatch.setattr(ret_module, "_client", None)

    results = ret_module.retrieve("upbeat dance", k=2)
    for song in results:
        assert isinstance(song["id"], int)
        assert isinstance(song["energy"], float)
        assert isinstance(song["acousticness"], float)
        assert isinstance(song["title"], str)
