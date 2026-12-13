"""Helpers for the Streamlit UI (Noor's Objective 1)."""
"""This file joins the CSV metadata to the SQLite audio features, and turns numbers into plain English"""
import html
import math
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
METADATA_CSV = ROOT / "data" / "metadata" / "track_metadata.csv"
DB_PATH = ROOT / "surroundsound.db"

#six acoustic columns pulled from the DB
FEATURE_KEYS = [
    "tempo", "rms_energy", "spectral_centroid",
    "tempo_norm", "rms_energy_norm", "spectral_centroid_norm",
]

def _ok(value):
    """True if value is a usable number."""
    return isinstance(value, (int, float)) and math.isfinite(value)


def _level(value):
    return "low" if value < 0.34 else "moderate" if value < 0.67 else "high"

#load_tracks(): joins track_metadata.csv with the features in surroundsound.db
def load_tracks():
    # Read human-readable metadata (one row per track) from the CSV.
    meta = pd.read_csv(METADATA_CSV)

    features = {}
    if DB_PATH.exists():
        conn = sqlite3.connect(DB_PATH)
        try:
            for row in pd.read_sql("SELECT * FROM tracks", conn).to_dict("records"):
                # Read the audio features from SQLite into a dict keyed by FILENAME.
                features[html.unescape(row["filename"])] = row
        finally:
            conn.close()

    tracks = {}
    for row in meta.to_dict("records"):
        #For each CSV row, look up its features using the audio filename as the JOIN KEY.
        feats = features.get(Path(row["file_path"]).name, {})
        track = dict(row)
        for key in FEATURE_KEYS:
            track[key] = feats.get(key)
        tracks[int(row["track_id"])] = track
    return tracks

#enrich(): adds metadata + acoustic features to a recommender result
# looks up the full record by track_id and merges them so the UI has genre, file_path, licence, tempo, etc.
def enrich(recommendation, tracks):
    base = tracks.get(recommendation.get("track_id"), {})
    return {**base, **{k: v for k, v in recommendation.items() if v is not None}}

#explain(): plain-English reason a track was recommended
def explain(profile, track):
    if track.get("explanation"):  # use the recommender's own explanation if given
        return track["explanation"]

    arousal = profile.get("arousal")
    brightness = profile.get("brightness")
    tempo_n = track.get("tempo_norm")
    rms_n = track.get("rms_energy_norm")
    cent_n = track.get("spectral_centroid_norm")

    parts = []
    if _ok(arousal) and _ok(tempo_n) and _ok(rms_n):
        #Compares the photo's arousal to the track's energy (average of tempo_norm and rms_energy_norm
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
