"""Treina um candidato com PIID local + imagens externas do Figshare.

O holdout externo nunca participa do ajuste de pesos ou do limiar. O script
salva um modelo candidato e um relatório comparável ao modelo atual; não
substitui automaticamente o modelo em produção.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
EXTERNAL = DATASET / "externo_figshare"
OUTPUT = ROOT / "modelo_lesao_lpp_externo.keras"
REPORT = ROOT / "relatorio_retreino_externo.json"
CLASSES = ["estagio1", "estagio2", "estagio3", "estagio4"]
CLASS_INDEX = {name: index for index, name in enumerate(CLASSES)}
IMAGE_SIZE = (224, 224)
SEED = 42


def image_records(folder: Path, split: str) -> list[dict]:
    records = []
    for class_name in CLASSES:
        class_dir = folder / class_name
        if not class_dir.exists():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                records.append({
                    "path": path,
                    "class": class_name,
                    "label": CLASS_INDEX[class_name],
                    "split": split,
                    "hash": hashlib.sha256(path.read_bytes()).hexdigest(),
                })
    return records


def clean_original_splits() -> tuple[list[dict], list[dict], dict]:
    train = image_records(DATASET / "Treino", "original_treino")
    validation = image_records(DATASET / "validacao", "original_validacao")
    all_records = train + validation
    by_hash = defaultdict(set)
    for item in all_records:
        by_hash[item["hash"]].add(item["class"])
    conflicts = {digest for digest, labels in by_hash.items() if len(labels) > 1}
    train_hashes = {item["hash"] for item in train}
    cross_split = {
        item["hash"] for item in validation
        if item["hash"] in train_hashes and item["hash"] not in conflicts
    }
    clean_train = [item for item in train if item["hash"] not in conflicts]
    clean_validation = [
        item for item in validation
        if item["hash"] not in conflicts and item["hash"] not in cross_split
    ]
    audit = {
        "original_treino": len(clean_train),
        "original_validacao_limpa": len(clean_validation),
        "conflitos_excluidos": len(conflicts),
        "duplicatas_cross_split_excluidas": len(cross_split),
    }
    return clean_train, clean_validation, audit


def split_external() -> tuple[list[dict], list[dict], dict]:
    rng = random.Random(SEED)
    train, holdout = [], []
    counts = {}
    for class_name in CLASSES:
        records = image_records(EXTERNAL, "externo")
        records = [item for item in records if item["class"] == class_name]
        rng.shuffle(records)
        cutoff = max(1, int(len(records) * 0.80))
        train.extend(records[:cutoff])
        holdout.extend(records[cutoff:])
        counts[class_name] = {"treino_externo": cutoff, "teste_externo": len(records) - cutoff}
    return train, holdout, counts


def dataset_from(records: list[dict], training: bool) -> tf.data.Dataset:
    paths = tf.constant([str(item["path"]) for item in records])
    labels = tf.constant([item["label"] for item in records], dtype=tf.int32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load(path, label):
        data = tf.io.read_file(path)
        image = tf.io.decode_image(data, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        image = tf.cast(image, tf.float32) / 255.0
        return image, tf.one_hot(label, depth=len(CLASSES))

    dataset = dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        dataset = dataset.shuffle(len(records), seed=SEED, reshuffle_each_iteration=True)
    return dataset.batch(16).prefetch(tf.data.AUTOTUNE)


def build_model() -> keras.Model:
    base = keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3),
    )
    base.trainable = False
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    augmented = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.12),
        layers.RandomContrast(0.12),
    ], name="augmentation")(inputs)
    features = base(augmented, training=False)
    features = layers.GlobalAveragePooling2D()(features)
    features = layers.Dense(256, activation="relu")(features)
    features = layers.Dropout(0.45)(features)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(features)
    return keras.Model(inputs, outputs, name="lesao_lpp_externo")


def predict_records(model: keras.Model, records: list[dict]) -> dict:
    x = []
    y = []
    for item in records:
        with Image.open(item["path"]) as source:
            x.append(np.asarray(source.convert("RGB").resize(IMAGE_SIZE), dtype=np.float32) / 255.0)
            y.append(item["label"])
    probabilities = model.predict(np.asarray(x), verbose=0)
    predicted = np.argmax(probabilities, axis=1)
    actual = np.asarray(y)
    confusion = {
        class_name: {
            predicted_name: int(np.sum((actual == actual_index) & (predicted == predicted_index)))
            for predicted_index, predicted_name in enumerate(CLASSES)
            if int(np.sum((actual == actual_index) & (predicted == predicted_index)))
        }
        for actual_index, class_name in enumerate(CLASSES)
    }
    confidences = np.max(probabilities, axis=1)
    return {
        "total": len(actual),
        "correct": int(np.sum(actual == predicted)),
        "accuracy": round(float(np.mean(actual == predicted)) * 100, 2) if len(actual) else 0,
        "mean_confidence": round(float(np.mean(confidences)) * 100, 2) if len(actual) else 0,
        "accepted_at_70_percent": int(np.sum(confidences >= 0.70)),
        "coverage_at_70_percent": round(float(np.mean(confidences >= 0.70)) * 100, 2) if len(actual) else 0,
        "accepted_accuracy": round(float(np.mean(actual[confidences >= 0.70] == predicted[confidences >= 0.70])) * 100, 2) if np.any(confidences >= 0.70) else 0,
        "confusion_matrix": confusion,
    }


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    original_train, original_validation, audit = clean_original_splits()
    external_train, external_holdout, external_counts = split_external()
    train_records = original_train + external_train
    train_counts = Counter(item["label"] for item in train_records)
    total = float(len(train_records))
    class_weight = {index: total / (len(CLASSES) * count) for index, count in train_counts.items()}
    print(f"Treino total: {len(train_records)}; validação original limpa: {len(original_validation)}; teste externo: {len(external_holdout)}")
    print(f"Pesos de classe: {class_weight}")

    model = build_model()
    train_ds = dataset_from(train_records, training=True)
    validation_ds = dataset_from(original_validation, training=False)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
    ]
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=validation_ds, epochs=12, class_weight=class_weight, callbacks=callbacks, verbose=2)

    base = next(layer for layer in model.layers if layer.name.startswith("mobilenetv2"))
    base.trainable = True
    for layer in base.layers[:-25]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=validation_ds, epochs=8, class_weight=class_weight, callbacks=callbacks, verbose=2)
    model.save(OUTPUT)

    result = {
        "model": OUTPUT.name,
        "dataset_original": audit,
        "dataset_externo": external_counts,
        "avaliacao_original_limpa": predict_records(model, original_validation),
        "teste_externo_intacto": predict_records(model, external_holdout),
        "observacao": "O modelo candidato não substitui automaticamente o modelo atual; compare os resultados antes de ativá-lo.",
    }
    REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
