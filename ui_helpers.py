"""Helpers for the Streamlit UI (Noor's Objective 1).

- load_tracks(): joins track_metadata.csv with the features in surroundsound.db
- enrich(): adds metadata + acoustic features to a recommender result
- explain(): plain-English reason a track was recommended
- demo_recommend(): TEMPORARY stand-in until the real ranking is implemented
"""
import html
import math
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
METADATA_CSV = ROOT / "data" / "metadata" / "track_metadata.csv"
DB_PATH = ROOT / "surroundsound.db"

FEATURE_KEYS = [
    "tempo", "rms_energy", "spectral_centroid",
    "tempo_norm", "rms_energy_norm", "spectral_centroid_norm",
]
PROFILE_KEYS = ["brightness", "warmth", "valence", "arousal"]


def _ok(value):
    """True if value is a usable number."""
    return isinstance(value, (int, float)) and math.isfinite(value)


def _level(value):
    return "low" if value < 0.34 else "moderate" if value < 0.67 else "high"


def load_tracks():
    """Return {track_id: dict} combining CSV metadata and DB acoustic features."""
    meta = pd.read_csv(METADATA_CSV)

    features = {}
    if DB_PATH.exists():
        conn = sqlite3.connect(DB_PATH)
        try:
            for row in pd.read_sql("SELECT * FROM tracks", conn).to_dict("records"):
                # DB filenames can contain HTML-escaped characters (e.g. &amp;)
                features[html.unescape(row["filename"])] = row
        finally:
            conn.close()

    tracks = {}
    for row in meta.to_dict("records"):
        feats = features.get(Path(row["file_path"]).name, {})
        track = dict(row)
        for key in FEATURE_KEYS:
            track[key] = feats.get(key)
        tracks[int(row["track_id"])] = track
    return tracks


def enrich(recommendation, tracks):
    """Merge a recommender result with full metadata/features (result wins)."""
    base = tracks.get(recommendation.get("track_id"), {})
    return {**base, **{k: v for k, v in recommendation.items() if v is not None}}


def explain(profile, track):
    """Plain-English explanation of why a track suits the photo."""
    if track.get("explanation"):  # use the recommender's own explanation if given
        return track["explanation"]

    arousal = profile.get("arousal")
    brightness = profile.get("brightness")
    tempo_n = track.get("tempo_norm")
    rms_n = track.get("rms_energy_norm")
    cent_n = track.get("spectral_centroid_norm")

    parts = []
    if _ok(arousal) and _ok(tempo_n) and _ok(rms_n):
        energy_n = (tempo_n + rms_n) / 2
        parts.append(
            f"Your photo feels {_level(arousal)}-energy (arousal {arousal:.2f}); "
            f"this track has {_level(tempo_n)} tempo ({track['tempo']:.0f} BPM) and "
            f"{_level(rms_n)} loudness compared with the rest of the collection."
        )
        parts.append(
            "That's a close energy match." if abs(arousal - energy_n) < 0.25
            else "The energy is only a partial match."
        )
    if _ok(brightness) and _ok(cent_n):
        parts.append(
            f"The photo is {_level(brightness)} in brightness, and the track has a "
            f"{_level(cent_n)} brightness of sound (spectral centroid)."
        )
    return " ".join(parts) or "No acoustic features are available for this track yet."


def demo_recommend(profile, tracks, limit=5):
    """TEMPORARY: rank tracks by closeness of (arousal, brightness) to
    (tempo/loudness, spectral centroid). Replace with the real recommender."""
    scored = []
    for t in tracks.values():
        vals = [t.get("tempo_norm"), t.get("rms_energy_norm"), t.get("spectral_centroid_norm")]
        if not all(_ok(v) for v in vals):
            continue
        d_energy = profile["arousal"] - (vals[0] + vals[1]) / 2
        d_bright = profile["brightness"] - vals[2]
        score = 1 - math.sqrt((d_energy**2 + d_bright**2) / 2)
        scored.append({"track_id": t["track_id"], "title": t["title"],
                       "artist": t["artist"], "similarity_score": round(score, 3)})
    scored.sort(key=lambda r: r["similarity_score"], reverse=True)
    return scored[:limit]
