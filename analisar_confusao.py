"""Lista imagens de validação confundidas entre os Estágios 3 e 4."""

from pathlib import Path

from avaliar_modelo import CLASSES, MODEL_PATH, build_records, predict
from tensorflow.keras.models import load_model


def main() -> None:
    model = load_model(MODEL_PATH)
    records = [item for item in build_records(include_training=False) if item["actual"] in {"estagio3", "estagio4"}]
    predict(model, records)
    for actual, predicted in (("estagio3", "estagio4"), ("estagio4", "estagio3")):
        print(f"\n{actual} -> {predicted}")
        errors = [item for item in records if item["actual"] == actual and item["predicted"] == predicted]
        for item in sorted(errors, key=lambda value: value["confidence"], reverse=True):
            print(f"{item['confidence']:6.2f}%  {Path(item['path']).as_posix()}")


if __name__ == "__main__":
    main()
