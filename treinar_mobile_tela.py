from treinar_tela import simular
from PIL import Image,ImageOps
import csv,numpy as np,os
from pathlib import Path
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(3)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.keras.utils.set_random_seed(47)
m=tf.keras.models.load_model('modelo_lpp_multibase.keras',compile=False)
base=tf.keras.Sequential(m.layers[:2])
head=tf.keras.Sequential([tf.keras.Input((1280,)),*m.layers[2:]])
rows=list(csv.DictReader(open('manifesto_lpp.csv')))
def batch(arr):
 return np.stack([np.asarray(im.convert('RGB').resize((224,224)),np.float32)/255 for im in arr])
d=np.load('features_lpp.npz')
xs=[]
for i in range(0,len(rows),16):
    ims=[]
    for j,r in enumerate(rows[i:i+16]):
        with Image.open(r['arquivo']) as im:
            ims.append(simular(ImageOps.exif_transpose(im),i+j+817))
    xs.append(base(batch(ims),training=False).numpy())
    if i%320==0:print(i)
xt=np.concatenate(xs)
old=head(xt[:318],training=False).numpy()
train=np.isin(d['g'],['treino','novo_treino','fig_treino'])
x=np.vstack([d['x'][train],xt[train]])
y=np.tile(d['y'][train],2)
head.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),loss='sparse_categorical_crossentropy')
rng=np.random.default_rng(47)
for epoch in range(8):
 order=rng.permutation(len(x))
 for i in range(0,len(order),32):
    ids=order[i:i+32]
    head.train_on_batch(x[ids],y[ids])
m.save('modelo_lpp_tela.keras')
np.savez('mobilenet_tela.npz',antes=old,depois=head(xt[:318],training=False).numpy(),normal=head(d['x'][:318],training=False).numpy())
print('MobileNet OK')
