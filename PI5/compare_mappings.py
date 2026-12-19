"""SurroundSound — Objective 2, PI5: compare alternative mapping rules.

Uses the same 45-song feature database and the same weighted-distance ranking.
Only the image-to-audio mapping is changed. This measures changes in the
rankings, not which mapping people prefer.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, so project imports work from this subfolder
import math

from ui_helpers import load_tracks
from recommendation.recommender import recommend_songs, visual_to_audio

WEIGHTS = {
    "tempo_norm": 0.4,
    "rms_energy_norm": 0.4,
    "spectral_centroid_norm": 0.2,
}


def alternative_mapping(profile):
    """Give brightness and valence somewhat more influence than the original."""
    b = profile["brightness"]
    w = profile["warmth"]
    v = profile["valence"]
    a = profile["arousal"]

    return {
        "tempo_norm": 0.55 * a + 0.45 * v,
        "rms_energy_norm": 0.50 * a + 0.50 * b,
        "spectral_centroid_norm": 0.70 * b + 0.20 * (1 - w) + 0.10 * a,
    }


def rank_with_target(tracks, target):
    results = []
    for track_id, track in tracks.items():
        try:
            distance = math.sqrt(sum(
                weight * (float(track[feature]) - target[feature]) ** 2
                for feature, weight in WEIGHTS.items()
            ))
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(distance):
            results.append({
                "track_id": track_id,
                "title": track["title"],
                "similarity_score": 1 / (1 + distance),
            })
    return sorted(results, key=lambda row: row["similarity_score"], reverse=True)


def compare_one(name, profile, tracks):
    original = recommend_songs(profile, n=len(tracks))
    alternate = rank_with_target(tracks, alternative_mapping(profile))

    original_ids = [song["track_id"] for song in original]
    alternate_ids = [song["track_id"] for song in alternate]
    assert len(original_ids) == len(alternate_ids) == len(tracks), (
        "Missing feature values; check your metadata and SQLite database"
    )
    assert set(original_ids) == set(alternate_ids)

    top5_overlap = len(set(original_ids[:5]) & set(alternate_ids[:5]))
    new_positions = {track_id: pos for pos, track_id in enumerate(alternate_ids)}
    mean_shift = sum(
        abs(old_pos - new_positions[track_id])
        for old_pos, track_id in enumerate(original_ids)
    ) / len(original_ids)

    print(f"\n{name}")
    print("  Original target:", {k: round(v, 3) for k, v in visual_to_audio(profile).items()})
    print("  Alternative target:", {k: round(v, 3) for k, v in alternative_mapping(profile).items()})
    print("  Original top 5:", ", ".join(s["title"] for s in original[:5]))
    print("  Alternative top 5:", ", ".join(s["title"] for s in alternate[:5]))
    print(f"  Top-5 overlap: {top5_overlap}/5; mean rank shift: {mean_shift:.2f}")
    return top5_overlap, mean_shift


def main():
    tracks = load_tracks()
    print("Tracks in dataset:", len(tracks))
    profiles = {
        "Bright, energetic": {"brightness": 0.9, "warmth": 0.8, "valence": 0.9, "arousal": 0.9},
        "Dark, calm": {"brightness": 0.1, "warmth": 0.2, "valence": 0.2, "arousal": 0.1},
        "Bright, calm": {"brightness": 0.9, "warmth": 0.7, "valence": 0.7, "arousal": 0.2},
        "Dark, energetic": {"brightness": 0.2, "warmth": 0.2, "valence": 0.4, "arousal": 0.9},
    }
    results = [compare_one(name, p, tracks) for name, p in profiles.items()]
    print("\n=== ALTERNATIVE MAPPING COMPARISON ===")
    print("Profiles tested:", len(results))
    print("Average top-5 overlap:", round(sum(x[0] for x in results) / len(results), 2), "/ 5")
    print("Average rank shift:", round(sum(x[1] for x in results) / len(results), 2))
    print("PASS: Mapping alternatives compared")
    print("Note: Ranking changes alone do not demonstrate better user relevance.")


if __name__ == "__main__":
    main()
