import os
import librosa
import numpy as np

AUDIO_DIR = os.path.join("data", "audio")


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