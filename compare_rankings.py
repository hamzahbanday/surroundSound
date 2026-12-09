from io import BytesIO
from PIL import Image

from image_analysis.analyzer import analyze_image
from recommendation.baseline import baseline_recommend, random_recommend
from recommendation.recommender import recommend_songs
from ui_helpers import load_tracks

N = len(load_tracks())


def make_image(color):
    image = Image.new("RGB", (224, 224), color)

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return buffer


def compare_methods(profile, name):
    baseline = baseline_recommend(profile, n=N)
    combined = recommend_songs(profile, n=N)
    random_results = random_recommend(n=N)

    assert len(baseline) == len(combined) == len(random_results) == N

    baseline_ids = [song["track_id"] for song in baseline]
    combined_ids = [song["track_id"] for song in combined]
    random_ids = [song["track_id"] for song in random_results]

    assert set(baseline_ids) == set(combined_ids) == set(random_ids)

    print("\nImage:", name)
    print("-" * 55)

    print("Tempo-only baseline ranking:")
    for i, song in enumerate(baseline, 1):
        print(f"{i}. {song['title']}")

    print("\nCombined-feature ranking:")
    for i, song in enumerate(combined, 1):
        print(f"{i}. {song['title']}")

    print("\nRandom baseline ranking:")
    for i, song in enumerate(random_results, 1):
        print(f"{i}. {song['title']}")

    baseline_top3 = set(baseline_ids[:3])
    combined_top3 = set(combined_ids[:3])
    random_top3 = set(random_ids[:3])

    overlap = len(baseline_top3 & combined_top3)
    random_overlap = len(random_top3 & combined_top3)

    print("\nTempo-only top-3 overlap:", overlap, "/ 3")
    print("Random top-3 overlap:", random_overlap, "/ 3")

    print("Tempo-only same top song:", baseline_ids[0] == combined_ids[0])
    print("Random same top song:", random_ids[0] == combined_ids[0])

    # Compare tempo-only and combined rankings
    rank_changes = []

    for track_id in baseline_ids:
        old_rank = baseline_ids.index(track_id) + 1
        new_rank = combined_ids.index(track_id) + 1

        rank_changes.append(abs(old_rank - new_rank))

    avg_change = sum(rank_changes) / len(rank_changes)

    # Compare random and combined rankings
    random_rank_changes = []

    for track_id in random_ids:
        old_rank = random_ids.index(track_id) + 1
        new_rank = combined_ids.index(track_id) + 1

        random_rank_changes.append(abs(old_rank - new_rank))

    random_avg_change = sum(random_rank_changes) / len(random_rank_changes)

    print("\nTempo-only average rank change:", round(avg_change, 2))
    print("Random average rank change:", round(random_avg_change, 2))

    return overlap, avg_change, random_overlap, random_avg_change


test_images = {
    "Warm image": (255, 200, 100),
    "Cool image": (20, 30, 80),
    "Neutral image": (140, 140, 140)
}

overlaps = []
changes = []

random_overlaps = []
random_changes = []

for name, color in test_images.items():
    image = make_image(color)
    profile = analyze_image(image)

    overlap, change, random_overlap, random_change = compare_methods(
        profile, name
    )

    overlaps.append(overlap)
    changes.append(change)

    random_overlaps.append(random_overlap)
    random_changes.append(random_change)


print("\n=== FINAL COMPARISON ===")

print("Images tested:", len(test_images))

print("\nTempo-only baseline vs combined:")
print("Average top-3 overlap:", round(sum(overlaps) / len(overlaps), 2))
print("Average rank change:", round(sum(changes) / len(changes), 2))

print("\nRandom baseline vs combined:")
print("Average top-3 overlap:", round(sum(random_overlaps) / len(random_overlaps), 2))
print("Average rank change:", round(sum(random_changes) / len(random_changes), 2))

print("\nPASS: Baseline comparison completed")