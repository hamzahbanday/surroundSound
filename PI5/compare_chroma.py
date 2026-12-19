"""SurroundSound advanced PI5: exploratory chroma-assisted playlist ranking.

The original visual-to-audio recommender picks the first song. We then add
chroma similarity to that song as an optional ranking factor. This tests
playlist tonal similarity; it does not establish better image-music relevance.
Run from the project root: python compare_chroma.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, so project imports work from this subfolder
import json
import math
import sqlite3
from io import BytesIO
from pathlib import Path

from PIL import Image

from image_analysis.analyzer import analyze_image
from recommendation.recommender import recommend_songs
from ui_helpers import load_tracks

ROOT = Path(__file__).resolve().parent.parent
CHROMA_WEIGHT = 0.25  # exploratory weight, not learned or user-validated


def get_chroma_by_id(tracks):
    with sqlite3.connect(ROOT / "surroundsound.db") as db:
        rows = db.execute("SELECT filename, chroma FROM tracks").fetchall()

    by_filename = {filename: json.loads(chroma) for filename, chroma in rows}
    result = {}
    for track_id, track in tracks.items():
        name = Path(track["file_path"]).name
        values = by_filename.get(name)
        if (
            not isinstance(values, list)
            or len(values) != 12
            or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in values)
        ):
            raise ValueError(f"Missing or invalid chroma data for {name}")
        result[track_id] = values
    return result


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def compare_for_image(color, tracks, chroma_by_id):
    image = Image.new("RGB", (224, 224), color)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    profile = analyze_image(buffer)

    original = recommend_songs(profile, n=len(tracks))
    assert len(original) == len(tracks), "Some tracks have no usable features"

    seed_id = original[0]["track_id"]
    seed = chroma_by_id[seed_id]
    updated = []
    for song in original:
        chroma_sim = cosine_similarity(chroma_by_id[song["track_id"]], seed)
        score = (1 - CHROMA_WEIGHT) * song["similarity_score"] + CHROMA_WEIGHT * chroma_sim
        updated.append((song["track_id"], song["title"], score))
    updated.sort(key=lambda item: item[2], reverse=True)

    original_ids = [song["track_id"] for song in original]
    chroma_ids = [item[0] for item in updated]
    original_pos = {track_id: i for i, track_id in enumerate(original_ids)}
    chroma_pos = {track_id: i for i, track_id in enumerate(chroma_ids)}
    overlap = len(set(original_ids[:5]) & set(chroma_ids[:5]))
    average_shift = sum(abs(original_pos[i] - chroma_pos[i]) for i in original_ids) / len(original_ids)

    print("  Original top 5:", ", ".join(song["title"] for song in original[:5]))
    print("  Chroma-assisted top 5:", ", ".join(item[1] for item in updated[:5]))
    print(f"  Top-5 overlap: {overlap}/5; mean rank shift: {average_shift:.2f}")
    return overlap, average_shift


def main():
    tracks = load_tracks()
    chroma_by_id = get_chroma_by_id(tracks)
    print(f"Chroma vectors available: {len(chroma_by_id)}/{len(tracks)}")
    comparisons = {
        "Warm image": (255, 200, 100),
        "Cool image": (20, 30, 80),
        "Neutral image": (140, 140, 140),
    }
    metrics = []
    for name, color in comparisons.items():
        print("\n" + name)
        metrics.append(compare_for_image(color, tracks, chroma_by_id))

    print("\n=== CHROMA COMPARISON ===")
    print("Images tested:", len(metrics))
    print("Average top-5 overlap:", round(sum(x[0] for x in metrics) / len(metrics), 2))
    print("Average rank shift:", round(sum(x[1] for x in metrics) / len(metrics), 2))
    print("PASS: Alternative acoustic representation compared")
    print("Note: Changed rankings do not prove better recommendation quality.")


if __name__ == "__main__":
    main()
