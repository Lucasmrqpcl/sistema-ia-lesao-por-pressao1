"""Avalia o modelo em imagens reais do dataset, com amostra equilibrada."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "modelo_lesao_lpp.h5"
DATASET = ROOT / "dataset"
CLASSES = ["estagio1", "estagio2", "estagio3", "estagio4"]
IMAGE_SIZE = (224, 224)
THRESHOLD = 0.70
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def image_paths(split: str, class_name: str) -> list[Path]:
    folder = DATASET / split / class_name
    return sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def load_batch(paths: list[Path]) -> np.ndarray:
    images = []
    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGB").resize(IMAGE_SIZE)
            images.append(np.asarray(image, dtype=np.float32) / 255.0)
    return np.asarray(images, dtype=np.float32)


def predict(model, records: list[dict]) -> None:
    for start in range(0, len(records), 32):
        batch = records[start : start + 32]
        probabilities = model.predict(load_batch([item["path"] for item in batch]), verbose=0)
        for item, values in zip(batch, probabilities):
            predicted_index = int(np.argmax(values))
            item["predicted"] = CLASSES[predicted_index]
            item["confidence"] = round(float(np.max(values)) * 100, 2)
            item["accepted"] = float(np.max(values)) >= THRESHOLD


def summarize(records: list[dict]) -> dict:
    total = len(records)
    correct = sum(item["actual"] == item["predicted"] for item in records)
    accepted = [item for item in records if item["accepted"]]
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total * 100, 2) if total else 0,
        "accepted_at_70_percent": len(accepted),
        "coverage_at_70_percent": round(len(accepted) / total * 100, 2) if total else 0,
        "accepted_correct": sum(item["actual"] == item["predicted"] for item in accepted),
        "accepted_accuracy": round(
            sum(item["actual"] == item["predicted"] for item in accepted) / len(accepted) * 100,
            2,
        ) if accepted else 0,
        "rejected_as_inconclusive": total - len(accepted),
        "mean_confidence": round(float(np.mean([item["confidence"] for item in records])), 2) if records else 0,
    }


def build_records(include_training: bool, per_class: int | None = None) -> list[dict]:
    records = []
    rng = random.Random(42)
    for class_name in CLASSES:
        validation = image_paths("validacao", class_name)
        training = image_paths("Treino", class_name)
        if per_class is None:
            selected = [(path, "validacao") for path in validation]
        else:
            # Keep every validation image, then add a deterministic sample from training.
            pool = training[:]
            rng.shuffle(pool)
            selected = [(path, "validacao") for path in validation]
            if include_training:
                selected += [(path, "Treino") for path in pool[: max(0, per_class - len(selected))]]
            selected = selected[:per_class]
        for path, source in selected:
            records.append({"path": path, "actual": class_name, "source": source})
    return records


def report_for(records: list[dict], model) -> dict:
    predict(model, records)
    per_class = {}
    for class_name in CLASSES:
        per_class[class_name] = summarize([item for item in records if item["actual"] == class_name])
    confusion = {actual: Counter(item["predicted"] for item in records if item["actual"] == actual) for actual in CLASSES}
    return {
        "summary": summarize(records),
        "per_class": per_class,
        "confusion_matrix": {actual: dict(counts) for actual, counts in confusion.items()},
        "source_counts": dict(Counter(item["source"] for item in records)),
    }


def main() -> None:
    model = load_model(MODEL_PATH)
    independent = build_records(include_training=False)
    balanced = build_records(include_training=True, per_class=100)
    result = {
        "model": MODEL_PATH.name,
        "classes": CLASSES,
        "image_size": list(IMAGE_SIZE),
        "confidence_threshold": THRESHOLD,
        "independent_validation": report_for(independent, model),
        "balanced_100_per_class": report_for(balanced, model),
        "warning": "A balanced 100-per-class sample includes training images to reach 100. Its accuracy is not an independent clinical validation.",
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
