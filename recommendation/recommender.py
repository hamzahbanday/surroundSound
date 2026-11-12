import math
from ui_helpers import load_tracks

def recommend_songs(visual_profile, n=5):
    target = visual_to_audio(visual_profile)

    weights = {
        "tempo_norm": 0.4,
        "rms_energy_norm": 0.4,
        "spectral_centroid_norm": 0.2
    }

    tracks = load_tracks()
    results = []

    for track_id, track in tracks.items():
        try:
            distance = 0

            for feature, weight in weights.items():
                difference = float(track[feature]) - target[feature]
                distance += weight * (difference ** 2)

            distance = math.sqrt(distance)

        except (TypeError, ValueError, KeyError):
            continue

        if not math.isfinite(distance):
            continue

        similarity = 1 / (1 + distance)

        results.append({
            "track_id": int(track_id),
            "title": track["title"],
            "artist": track["artist"],
            "similarity_score": similarity
        })

    results.sort(
        key=lambda song: song["similarity_score"],
        reverse=True
    )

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
        "spectral_centroid_norm": spectral_centroid_norm
    }
