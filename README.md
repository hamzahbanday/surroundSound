# SurroundSound

## Overview

SurroundSound recommends music based on the visual characteristics of a user's surroundings.

Users upload a photograph. The system analyzes its visual characteristics, maps them to an acoustic profile, and ranks music tracks according to their similarity to that profile.

## Objectives

- Analyze images using CLIP-based similarity scores.
- Extract acoustic features using librosa.
- Map visual characteristics to acoustic features.
- Rank tracks using weighted Euclidean distance.
- Evaluate recommendation relevance and compare against baselines.

## Technology Stack

- Python 3.10+
- CLIP / OpenCLIP and PyTorch
- librosa, NumPy, pandas, scikit-learn
- Streamlit
- SQLite
- pytest

## Project Structure

- `app.py` — Streamlit interface
- `src/audio_features.py` — Audio feature extraction
- `src/image_analysis.py` — Image analysis
- `src/recommender.py` — Music recommendation
- `tests/` — Automated tests
- `docs/` — Documentation
- `data/` — Dataset metadata and processed features

## Setup

Create a Python 3.10+ environment and install dependencies:

```bash
pip install -r requirements.txt
```

Run the application after cloning the repository:

```bash
streamlit run app.py
```

## Evaluation

We plan to evaluate tempo estimation error, recommendation relevance, ranking quality, and end-to-end system latency.

## Project Status

In development.
