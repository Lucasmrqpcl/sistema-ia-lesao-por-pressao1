from treinar_dino import *
d=np.load('features_lpp.npz')
a=np.load('comparacao_lpp.npz')
p=prever(np.load('classificador_dino.npz'),np.load('dino_features.npy')[:318])
y=d['y'][:318]
g=d['g'][:318]
assert set(g)=={'validacao','kaggle','figshare'}
def eval_model(z,expert=False):
    b=z.argmax(1)
    accept=z.max(1)>=.70
    if expert:
        mask=b>=2
        b[mask]=2+(a['expert'][mask]>=.5).astype(int)
        accept[mask]&=np.maximum(a['expert'][mask],1-a['expert'][mask])>=.70
    result={}
    for group in ['validacao','figshare','kaggle','total']:
        keep=np.ones(len(y),bool) if group=='total' else g==group
        mat=np.zeros((4,4),int)
        np.add.at(mat,(y[keep],b[keep]),1)
        ok=(y==b)&keep
        result[group]=dict(n=int(keep.sum()),acertos=int(ok.sum()),aceitas=int((accept&keep).sum()),corretas_aceitas=int((accept&ok).sum()),matriz=mat.tolist())
    return result
r={}
for nome,z,esp in [('atual',a['old'],True),('multibase',a['new'],True),('dino',p,False),('dino_34',p,True),('media',(p+a['old'])/2,False),('media_34',(p+a['old'])/2,True),('multibase_dino_34',(p+a['new'])/2,True),('multibase_dino',(p+a['new'])/2,False)]:
    res=eval_model(z,esp)
    r[nome]=res
    print(nome,[(v['acertos'],v['aceitas'],v['corretas_aceitas']) for v in res.values()],np.diag(res['total']['matriz']))
Path('avaliacao_dino.json').write_text(json.dumps(r,indent=2))
