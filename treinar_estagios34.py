"""Treina um classificador auxiliar para diferenciar os Estágios 3 e 4.

O script exclui hashes duplicados com rótulos conflitantes antes do treino.
Ele preserva o modelo principal e grava um novo modelo separado.
"""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "modelo_lesao_lpp.h5"
OUTPUT_PATH = ROOT / "modelo_estagios34.keras"
IMAGE_SIZE = (224, 224)
CLASSES = {"estagio3": 0, "estagio4": 1}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def records_for(split: str) -> list[dict]:
    records = []
    for class_name, label in CLASSES.items():
        folder = ROOT / "dataset" / split / class_name
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                records.append({"path": path, "class": class_name, "label": label, "hash": sha256(path.read_bytes()).hexdigest()})
    return records


def remove_conflicting_hashes(records: list[dict]) -> tuple[list[dict], set[str]]:
    by_hash = defaultdict(set)
    for item in records:
        by_hash[item["hash"]].add(item["class"])
    conflicts = {digest for digest, labels in by_hash.items() if len(labels) > 1}
    return [item for item in records if item["hash"] not in conflicts], conflicts


def sanitize_splits(train: list[dict], validation: list[dict]) -> tuple[list[dict], list[dict], set[str], set[str]]:
    """Remove conflitos e qualquer imagem repetida entre treino e validação.

    Sem ID de paciente, um hash exato é a única garantia objetiva disponível
    para impedir vazamento entre os conjuntos. Conflitos de rótulo são
    excluídos dos dois lados; duplicatas do mesmo rótulo ficam apenas no treino.
    """
    all_records = train + validation
    by_hash = defaultdict(set)
    for item in all_records:
        by_hash[item["hash"]].add(item["class"])
    conflicting = {digest for digest, labels in by_hash.items() if len(labels) > 1}
    train_hashes = {item["hash"] for item in train}
    cross_split = {
        item["hash"] for item in validation
        if item["hash"] in train_hashes and item["hash"] not in conflicting
    }
    clean_train = [item for item in train if item["hash"] not in conflicting]
    clean_validation = [
        item for item in validation
        if item["hash"] not in conflicting and item["hash"] not in cross_split
    ]
    return clean_train, clean_validation, conflicting, cross_split


def load_images(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for item in records:
        with Image.open(item["path"]) as source:
            x.append(np.asarray(source.convert("RGB").resize(IMAGE_SIZE), dtype=np.float32) / 255.0)
            y.append(item["label"])
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)


def main() -> None:
    train, validation, conflicts, cross_split = sanitize_splits(
        records_for("Treino"), records_for("validacao")
    )
    if not train or not validation:
        raise RuntimeError("Dataset insuficiente para treinar o classificador 3/4.")

    x_train, y_train = load_images(train)
    x_validation, y_validation = load_images(validation)
    print(f"Treino limpo: {len(y_train)} imagens; validação limpa: {len(y_validation)} imagens")
    print(f"Hashes com rótulo conflitante removidos: {len(conflicts)}")
    print(f"Duplicatas treino/validação removidas da validação: {len(cross_split)}")

    original = keras.models.load_model(MODEL_PATH)
    base = original.layers[0]
    base.trainable = False
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    augmented = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.12),
        layers.RandomContrast(0.12),
    ], name="augment")(inputs)
    features = base(augmented, training=False)
    features = layers.GlobalAveragePooling2D()(features)
    features = layers.Dense(128, activation="relu")(features)
    features = layers.Dropout(0.45)(features)
    outputs = layers.Dense(1, activation="sigmoid")(features)
    model = keras.Model(inputs, outputs, name="estagios34")

    counts = np.bincount(y_train.astype(int), minlength=2)
    total = float(counts.sum())
    class_weight = {index: total / (2.0 * count) for index, count in enumerate(counts) if count}
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
    ]
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, validation_data=(x_validation, y_validation), epochs=10, batch_size=16, class_weight=class_weight, callbacks=callbacks, verbose=2)

    # Fine-tuning leve: mantém BatchNorm congelada para reduzir overfitting no dataset pequeno.
    base.trainable = True
    for layer in base.layers[:-25]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5), loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, validation_data=(x_validation, y_validation), epochs=6, batch_size=16, class_weight=class_weight, callbacks=callbacks, verbose=2)
    model.save(OUTPUT_PATH)

    probabilities = model.predict(x_validation, verbose=0).reshape(-1)
    predictions = (probabilities >= 0.5).astype(int)
    accuracy = float(np.mean(predictions == y_validation))
    print(f"Validação final Estágios 3/4: {accuracy * 100:.2f}% ({int(np.sum(predictions == y_validation))}/{len(y_validation)})")
    print(f"Modelo salvo em: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
