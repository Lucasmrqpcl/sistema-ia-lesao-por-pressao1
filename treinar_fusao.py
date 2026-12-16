"""Comparação reproduzível. Ajuste usa somente os 1174 arquivos de treino."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import csv, json
import numpy as np
from treinar_dino import normal,prever,soft

ROOT=Path(__file__).resolve().parent

def transformar(raw,centro):
    tokens=np.split(raw.astype(np.float64),2,axis=1)
    # Normalizar separadamente o token global e a média dos blocos.
    x=np.concatenate([normal(t) for t in tokens],axis=1)/np.sqrt(2.)
    if centro is None:centro=x.mean(0)
    return normal(x-centro),centro

def nucleo(x,ref):
    dot=x@ref.T
    return 1.0 + dot + np.exp(1.5*(dot-1))

def predicao(params,raw):
    x,_=transformar(raw,params['centro'])
    return soft(nucleo(x,params['ref'])@params['coef']*float(params['escala']))

def ajustar(raw,y):
    x,centro=transformar(raw,None)
    k=nucleo(x,x)
    yy=np.eye(4)[y]
    best=np.inf
    for reg in [.05,.3,1.,3.]:
        inv=np.linalg.inv(k+np.eye(len(y))*reg)
        coef=inv@yy
        cv=yy-coef/np.diag(inv)[:,None]
        for scale in np.arange(2.,16.,.25):
            nll=-np.log(soft(scale*cv)[np.arange(len(y)),y]).mean()
            if nll<best:
                best=nll
                principal=dict(centro=centro,ref=x,coef=coef,escala=scale,reg=reg)
    print('LOO',best,principal['reg'],principal['escala'])
    return principal

def metricas(p,y):
    b=p.argmax(1)
    ac=p.max(1)>=.70
    m=np.zeros((4,4),int)
    np.add.at(m,(y,b),1)
    ok=b==y
    return dict(n=len(y),acertos=int(ok.sum()),aceitas=int(ac.sum()),erros_aceitos=int((ac&~ok).sum()),
        acertos_por_estagio=np.diag(m).tolist(),aceitas_corretas=[int((ac&ok&(y==c)).sum()) for c in range(4)],
        erros_por_saida=[int((ac&~ok&(b==c)).sum()) for c in range(4)],matriz=m.tolist(),
        perda=float(-np.log(p[np.arange(len(y)),y].clip(1e-8)).mean()))

def main():
    os.chdir(ROOT)
    d=np.load('features_lpp.npz')
    g,y=d['g'],d['y']
    rows=list(csv.DictReader(open('manifesto_lpp.csv')))
    assert all(r['grupo']==gr and int(r['rotulo_0_a_3'])==c for r,gr,c in zip(rows,g,y,strict=True))
    assert len(set(r['sha256'] for r in rows))==len(rows)
    t=np.isin(g,['treino','fig_treino','novo_treino'])
    assert t.sum()==1174 and not t[:318].any()
    raw=np.load('dino_features.npy')
    old=prever(np.load('classificador_dino.npz'),raw[:318])
    mobile=np.load('comparacao_lpp.npz')['new']
    baseline=(mobile+old)/2
    modelos={'anterior':baseline}
    for tipo in ['small','base']:
        if tipo=='base':
            if not Path('base_features.npy').exists():break
            raw=np.load('base_features.npy')
        params=ajustar(raw[t],y[t])
        np.savez('ridge_'+tipo+'.npz',**params)
        pred=predicao(params,raw[:318])
        modelos[tipo]=pred
        modelos[tipo+'_mobile']=(mobile+pred)/2
        modelos[tipo+'_ensemble']=(mobile+old+pred)/3
    if 'base' in modelos:
        modelos['duplo']=(modelos['small']+modelos['base']+mobile)/3
    res={}
    for nome,z in modelos.items():
        grupos={'total':np.ones(318,bool),**{c:g[:318]==c for c in np.unique(g[:318])}}
        res[nome]={c:metricas(z[mask],y[:318][mask]) for c,mask in grupos.items()}
        m=res[nome]['total']
        print(nome,*list(m.values())[1:7],round(m['perda'],4))
    Path('avaliacao_fusao.json').write_text(json.dumps(res,indent=2))
    np.savez('previsoes_fusao.npz',**modelos)
if __name__=='__main__':main()
