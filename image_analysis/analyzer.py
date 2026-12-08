import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from functools import lru_cache

# 1.0 = standard CLIP scoring. Raise it (e.g. 2-4) to soften scores
# that jump to nearly 0 or 1, so more photos land in the middle.
SOFTNESS = 1.0

PROMPTS = {
    "brightness": (
        ["a bright, sunny, well-lit photograph", "a photo full of daylight"],
        ["a dark, dimly lit photograph", "a photo taken at night"],
    ),
    "warmth": (
        ["a photo with warm orange, red and golden tones", "a sunset glow"],
        ["a photo with cool blue and grey tones", "an icy, cold scene"],
    ),
    "valence": (
        ["a happy, cheerful, joyful scene", "a pleasant, uplifting atmosphere"],
        ["a sad, gloomy, melancholy scene", "a lonely, sombre atmosphere"],
    ),
    "arousal": (
        ["an energetic, busy, exciting scene", "a lively crowded place"],
        ["a calm, quiet, peaceful scene", "a still, serene landscape"],
    ),
}


@lru_cache(maxsize=1)
def load_model():
    model_name = "openai/clip-vit-base-patch32"

    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)

    model.eval()

    return model, processor


def analyze_image(image_file):
    image = Image.open(image_file).convert("RGB")
    model, processor = load_model()

    # Flatten every prompt into one list of strings, remembering where each
    # feature's positive and negative prompts sit in that list.
    texts = []
    slices = {}
    for feature, (positive, negative) in PROMPTS.items():
        start = len(texts)
        texts.extend(positive)
        texts.extend(negative)
        slices[feature] = (start, len(positive), len(negative))

    with torch.no_grad():
        inputs = processor(
            text=texts,
            images=image,
            return_tensors="pt",
            padding=True,
        )
        logits = model(**inputs).logits_per_image[0]  # one score per prompt

    visual_profile = {}
    for feature, (start, n_pos, n_neg) in slices.items():
        pos = logits[start : start + n_pos].mean()
        neg = logits[start + n_pos : start + n_pos + n_neg].mean()
        # Softmax between the two sides = sigmoid of their difference
        visual_profile[feature] = float(torch.sigmoid((pos - neg) / SOFTNESS))

    return visual_profile