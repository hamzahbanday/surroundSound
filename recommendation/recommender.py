import math
from bisect import bisect_right
from functools import lru_cache
from itertools import product

from ui_helpers import load_tracks

WEIGHTS = {
    "tempo_norm": 0.4,
    "rms_energy_norm": 0.4,
    "spectral_centroid_norm": 0.2,
}

# 0 = original behaviour, 1 = fully hub-corrected
HUB_CORRECTION = 0.8


def _distance(track, target):
    return math.sqrt(sum(
        w * (float(track[f]) - target[f]) ** 2 for f, w in WEIGHTS.items()
    ))


@lru_cache(maxsize=1)
def _reference_targets():
    """Targets produced by a grid of possible photo profiles."""
    keys = ("brightness", "warmth", "valence", "arousal")
    levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    return [visual_to_audio(dict(zip(keys, combo)))
            for combo in product(levels, repeat=4)]


def recommend_songs(visual_profile, n=5):
    target = visual_to_audio(visual_profile)
    references = _reference_targets()

    tracks = load_tracks()
    results = []

    for track_id, track in tracks.items():
        try:
            distance = _distance(track, target)
            ref_distances = sorted(_distance(track, r) for r in references)
        except (TypeError, ValueError, KeyError):
            continue

        if not math.isfinite(distance):
            continue

        raw_similarity = 1 / (1 + distance)

        # Fraction of reference targets farther from this track than the
        # current target is. Central "hub" tracks are close to everything,
        # so being close to this target earns them no extra credit.
        closeness = 1 - bisect_right(ref_distances, distance) / len(ref_distances)

        score = HUB_CORRECTION * closeness + (1 - HUB_CORRECTION) * raw_similarity

        results.append({
            "track_id": int(track_id),
            "title": track["title"],
            "artist": track["artist"],
            "similarity_score": score,
        })

    results.sort(key=lambda song: song["similarity_score"], reverse=True)

    top_songs = results[:n]
    for song in top_songs:
        song["similarity_score"] = round(song["similarity_score"], 3)

    return top_songs


def visual_to_audio(visual_profile):
    brightness = visual_profile["brightness"]
    warmth = visual_profile["warmth"]
    valence = visual_profile["valence"]
    arousal = visual_profile["arousal"]

    tempo_norm = 0.75 * arousal + 0.25 * valence
    rms_energy_norm = 0.70 * arousal + 0.30 * brightness

    spectral_centroid_norm = (
        0.50 * brightness
        + 0.30 * (1 - warmth)
        + 0.20 * arousal
    )

    return {
        "tempo_norm": tempo_norm,
        "rms_energy_norm": rms_energy_norm,
        "spectral_centroid_norm": spectral_centroid_norm,
    }