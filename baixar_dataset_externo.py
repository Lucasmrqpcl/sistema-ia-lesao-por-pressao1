"""Baixa o conjunto público de fotos de pressão do Figshare.

Fonte: Alizadeh et al., Pressure Injury Photograph Dataset, Figshare DOI
10.6084/m9.figshare.31389832. O artigo informa licença CC BY 4.0 e 267
imagens anonimizadas em quatro estágios. O conjunto é mantido separado do
dataset original para permitir teste externo honesto.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "dataset" / "externo_figshare"
API_URL = "https://api.figshare.com/v2/articles/31389832"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(urllib.request.urlopen(API_URL, timeout=60).read().decode("utf-8"))
    files = metadata.get("files", [])
    if not files:
        raise RuntimeError("A API do Figshare não retornou arquivos.")

    baixados = 0
    for arquivo in files:
        nome = str(arquivo.get("name", ""))
        match = re.match(r"Stage([1-4])[_-]", nome, re.IGNORECASE)
        if not match or Path(nome).suffix.lower() not in EXTENSIONS:
            continue
        classe = f"estagio{match.group(1)}"
        destino = OUTPUT / classe / nome
        destino.parent.mkdir(parents=True, exist_ok=True)
        tamanho_esperado = int(arquivo.get("size", 0) or 0)
        if destino.exists() and (not tamanho_esperado or destino.stat().st_size == tamanho_esperado):
            continue
        urllib.request.urlretrieve(arquivo["download_url"], destino)
        baixados += 1

    registro = {
        "fonte": "Pressure Injury Photograph Dataset",
        "figshare_doi": "10.6084/m9.figshare.31389832",
        "artigo": "https://f1000research.com/articles/15-1883/v1",
        "licenca_declarada": "CC BY 4.0",
        "api": API_URL,
        "arquivos_api": len(files),
        "arquivos_baixados_nesta_execucao": baixados,
    }
    (OUTPUT / "fonte_figshare.json").write_text(json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(registro, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
