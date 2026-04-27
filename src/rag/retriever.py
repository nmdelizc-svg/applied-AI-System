import logging
import os
from typing import List, Dict

logger = logging.getLogger(__name__)

_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "chroma_db")
COLLECTION_NAME = "songs"

_client = None
_collection = None
_model = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        import chromadb
        _client = chromadb.PersistentClient(path=_DB_PATH)
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def retrieve(query: str, k: int = 20) -> List[Dict]:
    """
    Embed query and return up to k song dicts ranked by cosine similarity.
    Metadata values are stored as strings in ChromaDB — numeric fields are cast back.
    """
    model = _get_model()
    collection = _get_collection()

    query_embedding = model.encode([query], show_progress_bar=False).tolist()
    n_results = min(k, collection.count())
    if n_results == 0:
        logger.warning("ChromaDB collection is empty. Run: python -m src.rag.embedder")
        return []

    results = collection.query(query_embeddings=query_embedding, n_results=n_results)

    songs = []
    for meta in results["metadatas"][0]:
        songs.append({
            "id":           int(meta["id"]),
            "title":        meta["title"],
            "artist":       meta["artist"],
            "genre":        meta["genre"],
            "mood":         meta["mood"],
            "energy":       float(meta["energy"]),
            "tempo_bpm":    float(meta["tempo_bpm"]),
            "valence":      float(meta["valence"]),
            "danceability": float(meta["danceability"]),
            "acousticness": float(meta["acousticness"]),
            "spotify_url":  meta.get("spotify_url", ""),
            "preview_url":  meta.get("preview_url", ""),
        })

    logger.debug("RAG retrieved %d songs for query: %r", len(songs), query[:80])
    return songs
