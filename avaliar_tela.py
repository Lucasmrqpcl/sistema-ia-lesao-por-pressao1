from treinar_dino import prever
import numpy as np,json
from pathlib import Path
d=np.load('features_lpp.npz')
y=d['y'][:318]
m=np.load('mobilenet_tela.npz')
res={}
def resumo(z):
    b=z.argmax(1)
    ok=b==y
    acc=z.max(1)>=.70
    return dict(acertos=int(ok.sum()),aceitas=int(acc.sum()),erros_aceitos=int((acc&~ok).sum()),
        por_estagio=[int((ok&(y==i)).sum()) for i in range(4)],
        acertos_aceitos_estagio1=int((ok&acc&(y==0)).sum()),
        erros_aceitos_como_1=int((acc&~ok&(b==0)).sum()))
for sim in [False,True]:
    x=np.load('tela_features.npy' if sim else 'dino_features.npy')[:318]
    mob=[m['antes'],m['depois']] if sim else [np.load('comparacao_lpp.npz')['new'],m['normal']]
    dino=[prever(np.load('classificador_'+n+'.npz'),x) for n in ['dino','tela']]
    for i,j in [(0,0),(0,1),(1,0),(1,1)]:
        k=('simulada' if sim else 'original')+str(i)+str(j)
        res[k]=resumo((mob[i]+dino[j])/2)
        print(k,*res[k].values())
    for i in range(2):
        k=('simulada' if sim else 'original')+'75_'+str(i)
        res[k]=resumo(.75*dino[0]+.25*mob[i])
        print(k,*res[k].values())
Path('avaliacao_tela.json').write_text(json.dumps(res,indent=2))
