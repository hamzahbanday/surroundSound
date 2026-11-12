import io
import os
import sys
import sqlite3
import tempfile
from pathlib import Path
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import extract_features
import ui_helpers as ui
from image_analysis.analyzer import analyze_image
from recommendation.recommender import visual_to_audio, recommend_songs


def _img_to_bytes(img: Image.Image) -> io.BytesIO:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_hamzah_obj1_audio_and_db():
    # PI1: valid and invalid audio handling
    sample = "data/audio/Kevin MacLeod - Dirt Rhodes.mp3"
    y, sr = extract_features.load_audio(sample)
    assert y is not None and len(y) > 0, "Failed to load valid MP3"

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp.write(b"NOT_REAL_MP3_BYTES")
        bad_path = tmp.name
    try:
        y_bad, sr_bad = extract_features.load_audio(bad_path)
        assert y_bad is None and sr_bad is None, "Invalid audio should return (None, None)"
    finally:
        os.remove(bad_path)

    # PI2 & PI3: acoustic feature extraction
    tempo = extract_features.extract_tempo(y, sr)
    rms = extract_features.extract_rms(y)
    cent = extract_features.extract_spectral_centroid(y, sr)
    assert 30 <= tempo <= 260, f"Unexpected tempo: {tempo}"
    assert rms > 0, f"Unexpected RMS: {rms}"
    assert cent > 0, f"Unexpected spectral centroid: {cent}"

    # PI3 & PI4: SQLite storage, standardization, no nulls
    conn = sqlite3.connect("surroundsound.db")
    df = pd.read_sql_query("SELECT * FROM tracks", conn)
    conn.close()
    assert len(df) >= 7, f"Expected >=7 rows in DB, got {len(df)}"
    assert df.isnull().sum().sum() == 0, f"Null values in DB:\n{df.isnull().sum()}"
    for col in ["tempo_norm", "rms_energy_norm", "spectral_centroid_norm"]:
        assert col in df.columns, f"Missing normalized column {col}"
        assert df[col].between(0.0, 1.0).all(), f"{col} out of [0, 1] range"
    print("[PASS] Hamzah Obj 1 (PI1-PI4): Audio loading, feature extraction, DB & normalization")


def test_hamzah_obj2_clip_mapping_and_ranking():
    # PI1: CLIP scoring differentiates contrasting images (via file-like stream)
    bright_buf = _img_to_bytes(Image.new("RGB", (224, 224), color=(255, 225, 120)))
    dark_buf = _img_to_bytes(Image.new("RGB", (224, 224), color=(15, 20, 55)))

    vis_bright = analyze_image(bright_buf)
    vis_dark = analyze_image(dark_buf)
    for k in ["brightness", "warmth", "valence", "arousal"]:
        assert k in vis_bright and 0.0 <= vis_bright[k] <= 1.0
    assert vis_bright != vis_dark, "CLIP returned identical scores for bright vs dark images"

    # PI2: Rule-based visual-to-acoustic mapping
    target_bright = visual_to_audio(vis_bright)
    target_dark = visual_to_audio(vis_dark)
    assert target_bright != target_dark, "visual_to_audio returned identical targets"

    # PI3: Weighted Euclidean top-N ranking
    recs = recommend_songs(vis_bright, n=5)
    assert len(recs) == 5, f"Expected 5 recs, got {len(recs)}"
    scores = [r["similarity_score"] for r in recs]
    assert scores == sorted(scores, reverse=True), f"Recs not sorted descending: {scores}"
    print(f"[PASS] Hamzah Obj 2 (PI1-PI3): CLIP -> Mapping -> Top-5 Ranking (top='{recs[0]['title']}', score={recs[0]['similarity_score']})")


def test_noor_obj1_and_obj2_integration():
    tracks = ui.load_tracks()
    assert len(tracks) >= 7, "Failed to load tracks from CSV + DB"

    missing_audio = []
    for tid, t in tracks.items():
        for feat in ["tempo", "rms_energy", "spectral_centroid", "tempo_norm"]:
            assert ui._ok(t.get(feat)), f"Track {tid} ({t.get('title')}) missing feature {feat}"
        p = Path(t["file_path"])
        if not p.is_file():
            missing_audio.append((tid, t["file_path"]))

    # Enrich + Explain (Obj 1 PI3-PI4 & Obj 2 PI3)
    vis = {"brightness": 0.8, "warmth": 0.7, "valence": 0.75, "arousal": 0.85}
    recs = recommend_songs(vis, n=3)
    for r in recs:
        enriched = ui.enrich(r, tracks)
        exp = ui.explain(vis, enriched)
        assert isinstance(exp, str) and len(exp) > 15, "Explanation missing or too short"

    print("[PASS] Noor Obj 1 (PI1-PI4) & Obj 2 (PI1-PI3): Join, enrichment & explanations")
    if missing_audio:
        print(f"[WARN] Audio file path mismatch on disk: {missing_audio}")


if __name__ == "__main__":
    test_hamzah_obj1_audio_and_db()
    test_hamzah_obj2_clip_mapping_and_ranking()
    test_noor_obj1_and_obj2_integration()
    print("\nALL AUTOMATED PI1-PI3 CHECKS PASSED!")
