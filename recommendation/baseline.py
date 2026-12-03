import math
from ui_helpers import load_tracks


def baseline_recommend(visual_profile, n=5):
    target_tempo = visual_profile["arousal"]

    tracks = load_tracks()
    results = []

    for track_id, track in tracks.items():
        tempo = track.get("tempo_norm")

        if tempo is None or not math.isfinite(float(tempo)):
            continue

        distance = abs(float(tempo) - target_tempo)
        similarity = 1 / (1 + distance)

        results.append({
            "track_id": int(track_id),
            "title": track["title"],
            "artist": track["artist"],
            "similarity_score": round(similarity, 3)
        })

    results.sort(
        key=lambda song: song["similarity_score"],
        reverse=True
    )

    return results[:n]


def random_recommend(n=5, seed=42):
    import random

    tracks = load_tracks()

    results = [
        {
            "track_id": int(track_id),
            "title": track["title"],
            "artist": track["artist"]
        }
        for track_id, track in tracks.items()
    ]

    random.Random(seed).shuffle(results)
    return results[:n]