import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from functools import lru_cache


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

    prompts = {
        "brightness": [
            "a bright, well-lit photograph",
            "a dark, dimly lit photograph"
        ],
        "warmth": [
            "a photograph with warm orange and yellow colors",
            "a photograph with cool blue colors"
        ],
        "valence": [
            "a happy and cheerful atmosphere",
            "a sad and gloomy atmosphere"
        ],
        "arousal": [
            "an energetic and exciting scene",
            "a calm and peaceful scene"
        ]
    }

    visual_profile = {}

    with torch.no_grad():
        for feature, descriptions in prompts.items():
            inputs = processor(
                text=descriptions,
                images=image,
                return_tensors="pt",
                padding=True
            )

            outputs = model(**inputs)
            scores = outputs.logits_per_image.softmax(dim=1)

            visual_profile[feature] = float(scores[0][0])

    return visual_profile