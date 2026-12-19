# diagnose_hubs.py
#this was created to determine which song(s) dominate and overpower the rest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, so project imports work from this subfolder
from collections import Counter
from itertools import product
from recommendation.recommender import recommend_songs

levels = [0.1, 0.3, 0.5, 0.7, 0.9]
keys = ("brightness", "warmth", "valence", "arousal")
counts = Counter()
for combo in product(levels, repeat=4):
    profile = dict(zip(keys, combo))
    counts[recommend_songs(profile, n=1)[0]["title"]] += 1

print(f"total={sum(counts.values())}  distinct winners={len(counts)}")
for title, c in counts.most_common():
    print(f"{c:4d} / 625  {title}")
print("Jahzzar-like titles:", {t: c for t, c in counts.items() if "jahzzar" in t.lower()})
