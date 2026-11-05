import os
import librosa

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
    