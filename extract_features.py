import os
import librosa
import numpy as np
import sqlite3
import json
from pathlib import Path
import math

BASE_DIR = Path(__file__).parent
AUDIO_DIR = BASE_DIR / "data" / "audio"
DB_PATH = BASE_DIR / "surroundsound.db"


def load_audio(file_path):
    try:
        y, sr = librosa.load(
            file_path,
            sr=22050,
            duration=30
        )

        if len(y) == 0:
            raise ValueError("Audio file is empty")

        return y, sr

    except Exception as e:
        print(f"Could not load {file_path}: {e}")
        return None, None
    
    
def extract_tempo(y, sr):
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    return float(np.atleast_1d(tempo)[0])


def extract_rms(y):
    rms = librosa.feature.rms(y=y)
    avg_rms = np.mean(rms)
    return float(avg_rms)
    
    
def extract_spectral_centroid(y, sr):
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    avg_centroid = np.mean(centroid)
    return float(avg_centroid)


def save_features_to_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tracks (
            filename TEXT PRIMARY KEY,
            tempo REAL,
            rms_energy REAL,
            spectral_centroid REAL,
            chroma TEXT
        )
    """)

    # Add chroma column if the database already exists
    cursor.execute("PRAGMA table_info(tracks)")
    columns = [row[1] for row in cursor.fetchall()]

    if "chroma" not in columns:
        cursor.execute("ALTER TABLE tracks ADD COLUMN chroma TEXT")

    audio_files = list(Path(AUDIO_DIR).glob("*.mp3"))

    for file in audio_files:
        y, sr = load_audio(str(file))

        if y is None:
            continue

        tempo = extract_tempo(y, sr)
        rms = extract_rms(y)
        centroid = extract_spectral_centroid(y, sr)
        chroma = extract_chroma(y, sr)

        cursor.execute("""
            INSERT OR REPLACE INTO tracks
            (filename, tempo, rms_energy, spectral_centroid, chroma)
            VALUES (?, ?, ?, ?, ?)
        """, (file.name, tempo, rms, centroid, json.dumps(chroma)))

        print("Saved:", file.name)

    conn.commit()
    conn.close() 
    
    
def extract_chroma(y, sr):
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    avg_chroma = np.mean(chroma, axis=1)
    return avg_chroma.tolist()


def normalize_features():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    features = ["tempo", "rms_energy", "spectral_centroid"]

    cursor.execute("PRAGMA table_info(tracks)")
    columns = [row[1] for row in cursor.fetchall()]

    for feature in features:
        new_column = feature + "_norm"

        if new_column not in columns:
            cursor.execute(f"ALTER TABLE tracks ADD COLUMN {new_column} REAL")

    for feature in features:
        cursor.execute(f"SELECT {feature} FROM tracks")
        values = [
            row[0] for row in cursor.fetchall()
            if row[0] is not None and math.isfinite(row[0])
        ]

        if not values:
            minimum = maximum = 0
        else:
            minimum = min(values)
            maximum = max(values)

        cursor.execute(f"SELECT filename, {feature} FROM tracks")
        rows = cursor.fetchall()

        for filename, value in rows:
            if value is None or not math.isfinite(value):
                normalized = 0.5
            elif maximum == minimum:
                normalized = 0.5
            else:
                normalized = (value - minimum) / (maximum - minimum)

            cursor.execute(
                f"UPDATE tracks SET {feature}_norm = ? WHERE filename = ?",
                (normalized, filename)
            )

    conn.commit()
    conn.close()
    print("Feature normalization complete")

    if __name__ == "__main__":
        save_features_to_db()
        normalize_features()