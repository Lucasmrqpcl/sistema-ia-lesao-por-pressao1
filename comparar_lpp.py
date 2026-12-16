import numpy as np,csv
from PIL import Image,ImageOps
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(3)
tf.config.threading.set_inter_op_parallelism_threads(1)
rows=list(csv.DictReader(open('manifesto_lpp.csv')))[:318]
m=tf.keras.models.load_model('modelo_estagios34.keras',compile=False)
p=[]
for i in range(0,len(rows),12):
 b=[]
 for r in rows[i:i+12]:
  with Image.open(r['arquivo']) as im:
   b.append(np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize((224,224)),np.float32)/255)
 p.extend(m(np.stack(b),training=False).numpy().ravel())
d=np.load('features_lpp.npz')
def prob(path):
 m=tf.keras.models.load_model(path,compile=False)
 x=d['x'][:318]
 for layer in m.layers[2:]:x=layer(x,training=False)
 return x.numpy()
np.savez('comparacao_lpp.npz',old=prob('modelo_lesao_lpp.h5'),new=prob('modelo_lpp_multibase.keras'),expert=p)
