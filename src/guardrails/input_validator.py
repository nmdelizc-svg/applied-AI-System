import logging
from dataclasses import dataclass, field
from typing import List

logger = logging.getLogger(__name__)

KNOWN_MOODS = {
    "happy", "chill", "intense", "focused", "moody", "energetic",
    "romantic", "dance", "aggressive", "nostalgic", "euphoric",
    "sad", "melancholic", "uplifting", "relaxed",
}

KNOWN_GENRES = {
    "pop", "lofi", "rock", "ambient", "jazz", "synthwave", "indie pop",
    "hip-hop", "r&b", "latin", "metal", "country", "edm", "folk",
    "soul", "electronic", "indie", "classical",
}


@dataclass
class ValidationResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _nearest_mood(mood: str) -> str:
    """Return the known mood with the most shared characters (simple fallback)."""
    mood_lower = mood.lower()
    best, best_score = "", 0
    for known in KNOWN_MOODS:
        shared = sum(c in known for c in mood_lower)
        if shared > best_score:
            best, best_score = known, shared
    return best


def validate_user_prefs(prefs: dict) -> ValidationResult:
    errors: List[str] = []
    warnings: List[str] = []

    energy = prefs.get("target_energy")
    if energy is None:
        errors.append("target_energy is required")
    elif not (0.0 <= energy <= 1.0):
        errors.append(f"target_energy must be in [0.0, 1.0], got {energy}")

    acousticness = prefs.get("acoustic_preference")
    if acousticness is None:
        errors.append("acoustic_preference is required")
    elif not (0.0 <= acousticness <= 1.0):
        errors.append(f"acoustic_preference must be in [0.0, 1.0], got {acousticness}")

    mood = prefs.get("favorite_mood", "")
    if not mood:
        errors.append("favorite_mood is required")
    elif mood.lower() not in KNOWN_MOODS:
        suggestion = _nearest_mood(mood)
        warnings.append(
            f"Mood '{mood}' is not in the known vocabulary. "
            f"Nearest known mood: '{suggestion}'. Recommendations may be limited."
        )

    genre = prefs.get("favorite_genre", "")
    if not genre:
        errors.append("favorite_genre is required")
    elif genre.lower() not in KNOWN_GENRES:
        warnings.append(
            f"Genre '{genre}' has no songs in the catalog. "
            f"Showing best matches by sound profile only (max score ~5.0 / 7.0)."
        )

    result = ValidationResult(ok=len(errors) == 0, errors=errors, warnings=warnings)

    for err in errors:
        logger.error("Input validation error: %s", err)
    for warn in warnings:
        logger.warning("Input validation warning: %s", warn)

    return result
