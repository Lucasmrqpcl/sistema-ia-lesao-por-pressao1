"""Localização experimental da região de interesse usando Grad-CAM.

O projeto ainda não possui máscaras clínicas para treinar um segmentador. Esta
rotina não afirma que encontrou os limites anatômicos da lesão; ela apenas
destaca a região que mais contribuiu para a previsão do classificador atual.
"""

from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw


IMAGE_SIZE = (224, 224)
MIN_ROI_AREA = 0.25
MIN_ROI_SIDE = 0.45


def _data_uri(imagem: Image.Image, max_side: int = 900) -> str:
    """Converte uma imagem para uma data URI pequena o bastante para a UI."""
    imagem = imagem.convert("RGB")
    maior_lado = max(imagem.size)
    if maior_lado > max_side:
        escala = max_side / maior_lado
        tamanho = (max(1, int(imagem.width * escala)), max(1, int(imagem.height * escala)))
        imagem = imagem.resize(tamanho, Image.Resampling.LANCZOS)
    buffer = BytesIO()
    imagem.save(buffer, format="JPEG", quality=86, optimize=True)
    codificado = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{codificado}"


def _gradcam(modelo, entrada: np.ndarray, indice: int | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Calcula um mapa Grad-CAM para o bloco convolucional do MobileNetV2."""
    base = modelo.layers[0]
    with tf.GradientTape() as tape:
        # O arquivo H5 é um Sequential que contém um Functional aninhado.
        # Reconstruir a passagem camada a camada evita depender de
        # ``modelo.output``, que permanece indefinido em algumas versões do
        # Keras 3 mesmo depois de ``predict``.
        convolucao = base(entrada, training=False)
        previsoes = convolucao
        for camada in modelo.layers[1:]:
            previsoes = camada(previsoes, training=False)
        indice_calculado = int(tf.argmax(previsoes[0])) if indice is None else indice
        alvo = previsoes[:, indice_calculado]
    gradientes = tape.gradient(alvo, convolucao)
    if gradientes is None:
        raise RuntimeError("Não foi possível calcular o mapa de atenção.")
    pesos = tf.reduce_mean(gradientes, axis=(1, 2))
    mapa = tf.reduce_sum(convolucao * pesos[:, tf.newaxis, tf.newaxis, :], axis=-1)
    mapa = tf.nn.relu(mapa)[0].numpy()
    maior = float(np.max(mapa))
    if maior <= 1e-8:
        raise RuntimeError("O mapa de atenção ficou sem sinal útil.")
    return mapa / maior, previsoes[0].numpy(), indice_calculado


def localizar_lesao(modelo, imagem: Image.Image) -> dict:
    """Retorna recorte, mapa e caixa da região mais relevante para a IA."""
    original = imagem.convert("RGB")
    largura, altura = original.size
    preparada = original.resize(IMAGE_SIZE)
    entrada = np.asarray(preparada, dtype=np.float32)[None, ...] / 255.0

    mapa, previsoes, indice = _gradcam(modelo, entrada)

    # O mapa convolucional tem 7x7 células. Selecionamos a vizinhança da
    # ativação máxima, em vez de todas as células aquecidas, pois a rede pode
    # espalhar uma ativação fraca pelo fundo inteiro.
    # Uma faixa mais baixa captura a extensão da ferida, não apenas o ponto
    # com maior ativação. A caixa ainda é limitada pela componente conectada.
    limiar = max(0.55, float(np.max(mapa)) * 0.60)
    mascara = mapa >= limiar
    max_y, max_x = np.unravel_index(int(np.argmax(mapa)), mapa.shape)
    componente = np.zeros_like(mascara, dtype=bool)
    fila = [(int(max_y), int(max_x))]
    while fila:
        y_atual, x_atual = fila.pop()
        if not (0 <= y_atual < mapa.shape[0] and 0 <= x_atual < mapa.shape[1]):
            continue
        if componente[y_atual, x_atual] or not mascara[y_atual, x_atual]:
            continue
        componente[y_atual, x_atual] = True
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    fila.append((y_atual + dy, x_atual + dx))

    # Uma ativação isolada ainda precisa de contexto. Nesse caso, usamos uma
    # janela 3x3 ao redor do máximo, mas marcamos a localização como incerta.
    mascara = componente
    confianca_mascara = int(np.sum(mascara)) >= 2
    if not confianca_mascara:
        mascara = np.zeros_like(mapa, dtype=bool)
        mascara[max(0, max_y - 1):min(mapa.shape[0], max_y + 2), max(0, max_x - 1):min(mapa.shape[1], max_x + 2)] = True
    ys, xs = np.where(mascara)

    # Margem inicial para não cortar a borda da ferida, convertida para a
    # resolução original da captura.
    x0 = int(xs.min() / mapa.shape[1] * largura)
    x1 = int((xs.max() + 1) / mapa.shape[1] * largura)
    y0 = int(ys.min() / mapa.shape[0] * altura)
    y1 = int((ys.max() + 1) / mapa.shape[0] * altura)
    margem_x = max(12, int((x1 - x0) * 0.30))
    margem_y = max(12, int((y1 - y0) * 0.30))
    x0 = max(0, x0 - margem_x)
    y0 = max(0, y0 - margem_y)
    x1 = min(largura, x1 + margem_x)
    y1 = min(altura, y1 + margem_y)

    # Grad-CAM é uma grade muito baixa (7x7), portanto uma caixa pequena não
    # representa a borda completa da ferida. Expandimos ao redor do centro
    # para garantir contexto suficiente e evitar o recorte de um único ponto.
    centro_x = (x0 + x1) / 2.0
    centro_y = (y0 + y1) / 2.0
    caixa_largura = max(x1 - x0, int(largura * MIN_ROI_SIDE))
    caixa_altura = max(y1 - y0, int(altura * MIN_ROI_SIDE))
    area_atual = (caixa_largura * caixa_altura) / max(1, largura * altura)
    if area_atual < MIN_ROI_AREA:
        fator = float(np.sqrt(MIN_ROI_AREA / max(area_atual, 1e-8)))
        caixa_largura = int(caixa_largura * fator)
        caixa_altura = int(caixa_altura * fator)
    caixa_largura = min(largura, caixa_largura)
    caixa_altura = min(altura, caixa_altura)
    x0 = max(0, int(centro_x - caixa_largura / 2))
    y0 = max(0, int(centro_y - caixa_altura / 2))
    x1 = min(largura, x0 + caixa_largura)
    y1 = min(altura, y0 + caixa_altura)
    # Reposiciona a caixa quando ela encosta na borda da imagem.
    x0 = max(0, x1 - caixa_largura)
    y0 = max(0, y1 - caixa_altura)

    # Caixas quase vazias ou que cobrem a captura inteira são sinalizadas para
    # revisão: Grad-CAM é atenção do modelo, não segmentação anatômica.
    area_relativa = ((x1 - x0) * (y1 - y0)) / max(1, largura * altura)
    confianca_localizacao = float(np.mean(mapa[mascara])) if np.any(mascara) else 0.0
    confianca_localizacao = max(0.0, min(1.0, confianca_localizacao))
    adequada = (area_relativa + 0.01) >= MIN_ROI_AREA and area_relativa <= 0.92 and confianca_mascara and len(xs) >= 2

    recorte = original.crop((x0, y0, x1, y1))

    # Visualização auditável: mapa de atenção aproximado e caixa sobre a foto.
    mapa_img = Image.fromarray(np.uint8(np.clip(mapa, 0, 1) * 255), mode="L")
    mapa_img = mapa_img.resize(original.size, Image.Resampling.BILINEAR)
    mapa_rgb = Image.new("RGB", original.size, (255, 30, 30))
    sobreposicao = Image.blend(original, mapa_rgb, 0.28)
    sobreposicao = Image.composite(sobreposicao, original, mapa_img.point(lambda valor: int(valor * 0.65)))
    desenho = ImageDraw.Draw(sobreposicao)
    desenho.rectangle((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)), outline=(34, 197, 94), width=max(3, largura // 180))

    observacao = (
        "Localização experimental por Grad-CAM; confirme visualmente os limites da lesão."
        if adequada
        else "A IA não encontrou uma região estável; não use este recorte como segmentação."
    )
    return {
        "disponivel": True,
        "adequada": adequada,
        "metodo": "Grad-CAM do classificador atual",
        "classe_referenciada": indice,
        "_previsoes": [float(valor) for valor in previsoes],
        "confianca_localizacao": round(confianca_localizacao * 100, 1),
        "area_relativa": round(area_relativa * 100, 1),
        "caixa": {"x": x0, "y": y0, "largura": x1 - x0, "altura": y1 - y0},
        "imagem_recorte": _data_uri(recorte),
        "imagem_mapa": _data_uri(sobreposicao),
        "observacao": observacao,
    }
