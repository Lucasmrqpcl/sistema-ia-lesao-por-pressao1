"""Combina escores de imagens. Não usa a resposta da triagem como rótulo."""
from pathlib import Path
import numpy as np

def combinar(mobile,small,tela=False,base=None):
    if tela:
        return .25*mobile+.75*small,False
    if base is not None and np.argmax(mobile)==np.argmax(small)==np.argmax(base):
        return (mobile+small+base)/3,True
    return (mobile+small)/2,False

def carregar_verificador():
    from extrair_base import carregar,entrada,extrair
    from treinar_fusao import predicao
    with np.load(Path(__file__).with_name('ridge_base.npz'),allow_pickle=False) as arq:
        parametros=dict(arq)
    sessao=carregar()
    def consultar(imagem):
        return predicao(parametros,extrair(sessao,[entrada(imagem)]))[0]
    return consultar
