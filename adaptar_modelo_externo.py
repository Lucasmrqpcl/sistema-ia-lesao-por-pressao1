"""Adapta o modelo atual com dados externos sem descartá-lo.

É uma segunda tentativa conservadora: parte de `modelo_lesao_lpp.h5`, usa baixa
taxa de aprendizado e mantém o holdout externo separado.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from treinar_modelo_externo import (
    CLASSES,
    OUTPUT,
    SEED,
    clean_original_splits,
    dataset_from,
    predict_records,
    split_external,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_ADAPTADO = ROOT / "modelo_lesao_lpp_adaptado.keras"
REPORT = ROOT / "relatorio_adaptacao_externa.json"


def dataset_com_augmentacao(records: list[dict]) -> tf.data.Dataset:
    dataset = dataset_from(records, training=False)
    augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.06),
        layers.RandomZoom(0.08),
        layers.RandomContrast(0.08),
    ])

    def augment(images, labels):
        return augmentation(images, training=True), labels

    return dataset.map(augment, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    original_train, original_validation, audit = clean_original_splits()
    external_train, external_holdout, external_counts = split_external()
    train_records = original_train + external_train
    train_counts = Counter(item["label"] for item in train_records)
    total = float(len(train_records))
    class_weight = {index: total / (len(CLASSES) * count) for index, count in train_counts.items()}
    print(f"Adaptação: {len(train_records)} treino; {len(original_validation)} validação; {len(external_holdout)} teste externo")

    model = keras.models.load_model(ROOT / "modelo_lesao_lpp.h5")
    base = model.layers[0]
    base.trainable = False
    train_ds = dataset_com_augmentacao(train_records)
    validation_ds = dataset_from(original_validation, training=False)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=1, min_lr=1e-7),
    ]
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=2e-5), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=validation_ds, epochs=6, class_weight=class_weight, callbacks=callbacks, verbose=2)

    base.trainable = True
    for layer in base.layers[:-25]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=2e-6), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=validation_ds, epochs=4, class_weight=class_weight, callbacks=callbacks, verbose=2)
    model.save(OUTPUT_ADAPTADO)

    result = {
        "model": OUTPUT_ADAPTADO.name,
        "dataset_original": audit,
        "dataset_externo": external_counts,
        "avaliacao_original_limpa": predict_records(model, original_validation),
        "teste_externo_intacto": predict_records(model, external_holdout),
        "observacao": "Modelo adaptado salvo separadamente; ativação no app depende da comparação com o modelo atual.",
    }
    REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
