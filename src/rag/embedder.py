"""
Build-time RAG index: converts each song to a text description,
embeds it using sentence-transformers, and stores it in ChromaDB.

Run once (idempotent):
    python -m src.rag.embedder
"""

import logging
import os
import sys

logger = logging.getLogger(__name__)

# Default ChromaDB persistence path (next to the project root)
_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "chroma_db")
COLLECTION_NAME = "songs"


def song_to_text(song: dict) -> str:
    """Convert a song dict into a descriptive sentence for embedding."""
    return (
        f"'{song['title']}' by {song['artist']} — "
        f"{song['genre']} genre, {song['mood']} mood, "
        f"energy {song['energy']:.2f}, acousticness {song['acousticness']:.2f}, "
        f"tempo {int(song['tempo_bpm'])} BPM, valence {song['valence']:.2f}, "
        f"danceability {song['danceability']:.2f}"
    )


def build_index(songs: list, db_path: str = _DB_PATH, collection_name: str = COLLECTION_NAME) -> None:
    """
    Embed all songs and upsert into ChromaDB. Safe to call multiple times
    (ChromaDB upsert is idempotent on document ID).
    """
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        logger.error("RAG dependencies missing. Run: pip install chromadb sentence-transformers")
        raise exc

    logger.info("Building RAG index at %s …", db_path)
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = [song_to_text(s) for s in songs]
    ids = [str(s["id"]) for s in songs]
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    metadatas = [
        {k: str(v) for k, v in s.items()}
        for s in songs
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )
    logger.info("RAG index built: %d songs embedded.", len(songs))


if __name__ == "__main__":
    # Allow running as: python -m src.rag.embedder
    project_root = os.path.join(os.path.dirname(__file__), "..", "..")
    sys.path.insert(0, os.path.join(project_root, "src"))

    from logging_config import setup_logging
    setup_logging()

    from recommender import load_songs
    csv_path = os.path.join(project_root, "data", "songs.csv")
    songs = load_songs(csv_path)
    build_index(songs)
