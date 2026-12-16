"""Verifica separação por paciente a partir de um manifesto explícito.

O dataset atual não possui IDs de paciente. Nesse caso o script falha de forma
segura, em vez de afirmar que a validação é independente.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "dataset" / "manifesto_pacientes.csv"
REQUIRED = {"arquivo", "paciente_id_anonimizado", "split"}
VALID_SPLITS = {"treino", "validacao", "teste"}


def main() -> int:
    if not MANIFEST.exists():
        print(f"NÃO VALIDADO: manifesto ausente em {MANIFEST}")
        print("Crie-o seguindo dataset/ROTULAGEM_NOVAS_CLASSES.md antes de declarar split por paciente.")
        return 2

    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not REQUIRED.issubset(rows[0]):
        print(f"ERRO: o manifesto precisa das colunas {sorted(REQUIRED)}")
        return 2

    patients = defaultdict(set)
    missing = []
    invalid = []
    for row in rows:
        filename = row["arquivo"].strip()
        patient = row["paciente_id_anonimizado"].strip()
        split = row["split"].strip().lower()
        if not patient or split not in VALID_SPLITS:
            invalid.append(row)
            continue
        patients[patient].add(split)
        if not (ROOT / "dataset" / filename).exists():
            missing.append(filename)

    leaked = {patient: sorted(splits) for patient, splits in patients.items() if len(splits) > 1}
    print(f"Linhas do manifesto: {len(rows)}")
    print(f"Pacientes: {len(patients)}")
    print(f"Arquivos ausentes: {len(missing)}")
    print(f"Pacientes em mais de um split: {len(leaked)}")
    if invalid or missing or leaked:
        return 1
    print("OK: nenhum paciente aparece em mais de um split.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
