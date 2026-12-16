"""Baixa a versão auditada da base de Sinem Gokoz (Kaggle)."""
import hashlib
from pathlib import Path
import requests
path = Path(__file__).resolve().parent / 'kaggle_lpp.zip'
expected = '81a022c596f2a0f2c53a84236b30468adc4846c6b0fd425b45a0fd612878705d'
if not path.exists():
    url = 'https://www.kaggle.com/api/v1/datasets/download/sinemgokoz/pressure-ulcers-stages'
    with requests.get(url, stream=True, timeout=90) as r:
        r.raise_for_status()
        tmp=path.with_suffix('.part')
        with tmp.open('wb') as f:
            for chunk in r.iter_content(262144):
                f.write(chunk)
        if hashlib.file_digest(tmp.open('rb'),'sha256').hexdigest()!=expected:
            raise ValueError('Versão diferente. Revise os rótulos e as exclusões antes de prosseguir.')
        tmp.rename(path)
with path.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
        raise ValueError('Arquivo diferente da versão auditada.')
print('Arquivo verificado.')
