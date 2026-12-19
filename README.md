# SurroundSound

## Overview

SurroundSound recommends music based on the visual characteristics of a user's surroundings.

Users upload a photograph. The system scores it with CLIP (brightness, warmth, valence, arousal), maps those scores to a target acoustic profile (tempo, RMS energy, spectral centroid), and ranks a collection of 45 Creative Commons tracks by weighted Euclidean distance to that target, with a rank-based hub correction.

## Technology Stack

- Python 3.10+
- CLIP (ViT-B/32 via Hugging Face `transformers`) and PyTorch
- librosa, NumPy, pandas
- Streamlit
- SQLite
- pytest

## Project Structure

- `app.py` — Streamlit interface
- `ui_helpers.py` — joins track metadata with audio features, builds explanations
- `extract_features.py` — audio feature extraction (tempo, RMS, spectral centroid, chroma) and normalization into `surroundsound.db`
- `image_analysis/analyzer.py` — CLIP image analysis (`analyze_image`)
- `recommendation/recommender.py` — visual-to-audio mapping, distance ranking and hub correction (`recommend_songs`)
- `recommendation/baseline.py` — tempo-only and random baselines
- `compare_rankings.py` — compares the main ranking with the baselines
- `PI5/compare_mappings.py` — alternative visual-to-audio mapping comparison
- `PI5/compare_chroma.py` — chroma-assisted ranking comparison
- `user_study/` — user study data (`ratings.csv`, `scenes.csv`) and the hub diagnostic (`diagnose_hubs.py`, `hubs.txt`)
- `tests/test_pipeline.py` — automated tests
- `data/audio/` — the 45 audio tracks; `data/metadata/track_metadata.csv` — track metadata
- `ATTRIBUTION.md` — licences and sources for every track

## Setup

Create a Python 3.10+ environment and install dependencies:

```bash
pip install -r requirements.txt
```

Run the application from the project root:

```bash
streamlit run app.py
```

Re-extract audio features (optional; `surroundsound.db` is included):

```bash
python extract_features.py
```

Run the tests and comparison scripts from the project root:

```bash
pytest tests/test_pipeline.py
python compare_rankings.py
python PI5/compare_mappings.py
python PI5/compare_chroma.py
python user_study/diagnose_hubs.py
```

## Evaluation

- Automated tests: `tests/test_pipeline.py`.
- Ranking comparisons: `compare_rankings.py` (tempo-only and random baselines), `PI5/compare_mappings.py` (alternative mapping), `PI5/compare_chroma.py` (chroma-assisted ranking). These measure how rankings change, not user relevance.
- Hub diagnostic: `user_study/diagnose_hubs.py` counts the top-ranked track over a grid of 625 visual profiles (output in `user_study/hubs.txt`).
- Informal user study: five participants rated the top three songs for each of 15 photographs on a 1–5 scale (225 ratings, in `user_study/ratings.csv`; scene descriptions in `user_study/scenes.csv`).

## Project Status

Completed as a university prototype for academic demonstration and non-commercial research. Music is used under Creative Commons licences; see `ATTRIBUTION.md`.
