"""Robustez a recapturas, com pares original e simulado sempre no mesmo grupo."""
from treinar_dino import descritor, kernel, prever
from extrair_dino import session,extrair,entrada
import numpy as np,csv,random,hashlib
from PIL import Image,ImageOps,ImageEnhance,ImageFilter
from pathlib import Path
def simular(im,seed):
    r=random.Random(seed)
    im=im.convert("RGB").resize((300,240))
    im=ImageEnhance.Color(im).enhance(r.uniform(1.05,1.6))
    im=ImageEnhance.Brightness(im).enhance(r.uniform(.89,1.22))
    im=im.filter(ImageFilter.GaussianBlur(r.uniform(.65,1.9)))
    borda=ImageOps.expand(im,(r.randrange(0,25),r.randrange(4,22),r.randrange(0,20),r.randrange(2,18)),fill=(28,26,30))
    return borda.rotate(r.uniform(-8,8),resample=Image.Resampling.BICUBIC,expand=True,fillcolor=(198,202,205))
def main():
    s=session()
    rows=list(csv.DictReader(open('manifesto_lpp.csv')))
    d=np.load('features_lpp.npz')
    assert all(r['grupo']==g and int(r['rotulo_0_a_3'])==y for r,g,y in zip(rows,d['g'],d['y'],strict=True))
    chunks=[]
    for i in range(0,len(rows),8):
        b=[]
        for j,r in enumerate(rows[i:i+8]):
            with Image.open(r['arquivo']) as im:
                b.append(entrada(simular(ImageOps.exif_transpose(im),i+j+817)))
        chunks.append(extrair(s,b))
        if i%240==0:print(i)
    raw=np.concatenate(chunks)
    np.save('tela_features.npy',raw)
    orig=np.load('dino_features.npy')
    train=np.isin(d['g'],['treino','novo_treino','fig_treino'])
    assert train.sum()==1174 and not train[:318].any()
    x=descritor(np.vstack((orig[train],raw[train])))
    y=np.tile(d['y'][train],2)
    params=dict(ref=x,gamma=3.,scale=5.5,reg=.5)
    params['coef']=np.linalg.solve(kernel(x,x,3.)+.5*np.eye(len(x)),np.eye(4)[y])
    np.savez('classificador_tela.npz',**params)
    print('treino OK')
if __name__=='__main__':main()
