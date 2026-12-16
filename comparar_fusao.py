"""Compara decisões combinadas na mesma ordem do manifesto e preserva cada divisão."""
from treinar_fusao import metricas,predicao,prever,np,Path,ROOT,json,os

from fusao_lpp import combinar

def comparar():
    os.chdir(ROOT)
    d=np.load('features_lpp.npz')
    g,y=d['g'][:318],d['y'][:318]
    report={}
    for tela in (False,True):
        modo='tela' if tela else 'direta'
        mob=np.load('mobilenet_tela.npz')['depois'] if tela else np.load('comparacao_lpp.npz')['new']
        sm=np.load('tela_features.npy' if tela else 'dino_features.npy')[:318]
        p=prever(np.load('classificador_dino.npz'),sm)
        atual=(mob*.25+p*.75) if tela else (mob+p)/2
        modelos={'atual':atual}
        if Path('ridge_base.npz').exists():
            xb=np.load('base_simuladas.npy' if tela else 'base_features.npy')[:318]
            b=predicao(np.load('ridge_base.npz'),xb)
            modelos.update(base=b,base_mobile=.75*b+.25*mob if tela else .5*(mob+b),
                           trio=.5*mob+.25*(p+b) if not tela else .25*mob+.375*(p+b),
                           media3=(mob+p+b)/3)
            modelos['integrado']=np.stack([combinar(mi,pi,tela,bi)[0] for mi,pi,bi in zip(mob,p,b)])
        report[modo]={}
        for nome,z in modelos.items():
            a=metricas(z,y)
            a['por_fonte']={str(c):metricas(z[g==c],y[g==c]) for c in np.unique(g)}
            discrepa=(p.argmax(1)!=mob.argmax(1))
            a['discordantes_aceitas']=int(np.sum(discrepa&(z.max(1)>=.7)))
            a['discordantes_erradas']=int(np.sum(discrepa&(z.max(1)>=.7)&(z.argmax(1)!=y)))
            report[modo][nome]=a
            print(modo,nome,*list(a.values())[1:7],round(a['perda'],4),a['discordantes_aceitas'],a['discordantes_erradas'])
        np.savez('predicoes_'+modo+'.npz',**modelos)
    Path('comparacao_fusao.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':comparar()
