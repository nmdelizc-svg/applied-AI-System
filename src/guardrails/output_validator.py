import logging
from typing import List, Tuple, Dict

logger = logging.getLogger(__name__)


def enforce_artist_diversity(
    recommendations: List[Tuple[Dict, float, List[str]]],
    full_ranked: List[Tuple[Dict, float, List[str]]],
    max_per_artist: int = 2,
) -> List[Tuple[Dict, float, List[str]]]:
    """
    Ensure no artist appears more than max_per_artist times in the top-k list.
    Substitutes over-limit entries with the next best unique-artist song from full_ranked.
    """
    k = len(recommendations)
    artist_count: Dict[str, int] = {}
    result = []
    used_ids = set()

    for entry in recommendations:
        song = entry[0]
        artist = song["artist"]
        if artist_count.get(artist, 0) < max_per_artist:
            artist_count[artist] = artist_count.get(artist, 0) + 1
            result.append(entry)
            used_ids.add(song["id"])

    if len(result) < k:
        for entry in full_ranked:
            if len(result) >= k:
                break
            song = entry[0]
            if song["id"] in used_ids:
                continue
            artist = song["artist"]
            if artist_count.get(artist, 0) < max_per_artist:
                artist_count[artist] = artist_count.get(artist, 0) + 1
                result.append(entry)
                used_ids.add(song["id"])
                logger.debug(
                    "Diversity swap: added '%s' by %s to replace over-limit artist",
                    song["title"], artist,
                )

    return result


def check_score_floor(
    recommendations: List[Tuple[Dict, float, List[str]]],
    min_score: float = 1.5,
) -> List[str]:
    """Return warning strings if scores are suspiciously low (genre desert situation)."""
    warnings = []
    if not recommendations:
        return warnings
    best_score = recommendations[0][1]
    if best_score < min_score:
        warnings.append(
            f"Best match score is only {best_score:.2f} / 5.0. "
            f"The requested genre or mood may not be well-represented in the catalog."
        )
        logger.warning(
            "Score floor warning: best score %.2f is below threshold %.2f",
            best_score, min_score,
        )
    return warnings
