"""Ajuste do classificador com MobileNetV2 congelada. Executar após preparar_lpp.py."""
from pathlib import Path
import os,json
os.chdir(Path(__file__).resolve().parent)
import numpy as np
import tensorflow as tf
from tensorflow import keras
tf.config.threading.set_intra_op_parallelism_threads(5)
tf.config.threading.set_inter_op_parallelism_threads(2)
d=np.load('features_lpp.npz',allow_pickle=False)
x,y,g=d['x'],d['y'],d['g']
train=np.flatnonzero(np.isin(g,['treino','fig_treino','novo_treino']))
assert x.shape==(len(y),1280) and len(train)==1174
def build():
    keras.utils.set_random_seed(451)
    model=keras.models.load_model('modelo_lesao_lpp.h5',compile=False)
    model.layers[0].trainable=False
    head=keras.Sequential([keras.Input((1280,)),*model.layers[2:]])
    head.compile(optimizer=keras.optimizers.Adam(0.0001),loss='sparse_categorical_crossentropy')
    return model,head
def fit(head,idx,epochs,dev=None):
    rng=np.random.default_rng(451)
    losses=[]
    for epoch in range(epochs):
        order=rng.permutation(idx)
        for i in range(0,len(order),32):
            k=order[i:i+32]
            head.train_on_batch(x[k],y[k])
        if dev is not None:
            p=head(x[dev],training=False).numpy()
            losses.append(float(-np.log(np.maximum(1e-7,p[np.arange(len(dev)),y[dev]])).mean()))
    return losses
# Escolha de época exclusivamente em uma divisão interna das fontes adicionais.
rng=np.random.default_rng(135)
dev=[]
for source in ['fig_treino','novo_treino']:
    for c in range(4):
        ids=np.flatnonzero((g==source)&(y==c))
        dev.extend(rng.permutation(ids)[:max(1,round(len(ids)*.2))])
dev=np.asarray(dev)
_,probe=build()
loss=fit(probe,np.setdiff1d(train,dev),15,dev)
epochs=int(np.argmin(loss))+1
print('epocas',epochs,loss)
model,head=build()
old=head(x,training=False).numpy()
fit(head,train,epochs)
new=head(x,training=False).numpy()
out='modelo_lpp_multibase.keras'
model.save(out)
def score(p,mask):
    a=y[mask];p=p[mask];b=p.argmax(1);ok=a==b;acc=p.max(1)>=.70
    mat=np.zeros((4,4),int)
    np.add.at(mat,(a,b),1)
    return dict(n=len(a),acertos=int(ok.sum()),aceitas=int(acc.sum()),acertos_aceitas=int((ok&acc).sum()),matriz=mat.tolist())
report={'epocas':epochs,'perda_interna':loss,'treino':len(train)}
for source in ['validacao','figshare','kaggle']:
    result={name:score(pred,g==source) for name,pred in [('original',old),('novo',new)]}
    print(source,result)
    report[source]=result
from PIL import Image
import csv
rows=list(csv.DictReader(open('manifesto_lpp.csv')))
m=keras.models.load_model(out,compile=False)
check=[0,230,285]
batch=np.stack([np.asarray(Image.open(rows[i]['arquivo']).convert('RGB').resize((224,224)),np.float32)/255 for i in check])
np.testing.assert_allclose(m(batch,training=False).numpy(),new[check],atol=0.0001)
from localizacao_lesao import localizar_lesao
for i in check:
    r=localizar_lesao(m,Image.open(rows[i]['arquivo']))
    np.testing.assert_allclose(r['_previsoes'],new[i],atol=.0001)
print('Recarga e Grad-CAM OK')
Path('resultado_multibase.json').write_text(json.dumps(report,indent=2),encoding='utf8')
