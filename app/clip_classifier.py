"""Name the dish in a photo with CLIP zero-shot classification."""
from functools import lru_cache

from config import CLIP_MODEL  # import config before torch, see config.py

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from retrieval.embedder import pick_device

DISH_LABELS = [
    "dal makhani", "butter chicken", "biryani", "paneer tikka", "chole bhature",
    "aloo gobi", "rajma", "palak paneer", "samosa", "dosa",
    "idli", "upma", "poha", "paratha", "roti",
    "fried rice", "noodles", "pasta", "pizza", "burger",
    "soup", "salad", "sandwich", "omelette", "pancakes",
    "grilled chicken", "fish curry", "prawn masala", "mutton curry", "vegetable stew",
]
# CLIP always picks something, so give it a way to say "this is not a dish".
_NOT_FOOD = [
    "a photo of a person", "a photo of an animal", "a photo of a building",
    "a photo of a landscape", "a screenshot of text", "random noise", "a blank image",
    "a photo of an object that is not food",
]
MIN_CONFIDENCE = 0.35


@lru_cache(maxsize=1)
def _load_clip():
    """Loaded on the first photo, so the app starts faster without it."""
    device = pick_device()
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()
    return model, CLIPProcessor.from_pretrained(CLIP_MODEL), device


def classify_dish(image: Image.Image) -> tuple[str | None, float]:
    """Return (dish name, confidence). The name is None if it does not look like food."""
    model, processor, device = _load_clip()
    prompts = [f"a photo of {label}, a food dish" for label in DISH_LABELS] + _NOT_FOOD
    inputs = processor(
        text=prompts, images=image.convert("RGB"), return_tensors="pt", padding=True
    ).to(device)
    with torch.no_grad():
        probabilities = model(**inputs).logits_per_image.softmax(dim=1)[0]
    best = int(probabilities.argmax())
    confidence = float(probabilities[best])
    return (DISH_LABELS[best] if best < len(DISH_LABELS) else None), confidence
