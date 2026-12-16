import os,sys
from pathlib import Path
import numpy as np
from PIL import Image
from treinar_dino import prever
from extrair_dino import session,extrair,entrada
im=Image.open(sys.argv[1]).convert('RGB')
w,h=im.size
ims=[im.crop((int(w*f),int(h*f),int(w*(1-f)),int(h*(1-f)))) for f in [0,.08,.15,.2]]
ims.append(im.crop((int(w*.05),int(h*.21),int(w*.97),int(h*.92))))
x=extrair(session(),[entrada(i) for i in ims])
ds=[prever(np.load('classificador_'+n+'.npz'),x) for n in ['dino','tela']]
print('DINO',np.round(np.array(ds)*100,1))
import tensorflow as tf
batch=np.stack([np.asarray(i.resize((224,224)),np.float32)/255 for i in ims])
for n in ['multibase','tela']:
    m=tf.keras.models.load_model('modelo_lpp_'+n+'.keras',compile=False)
    z=m(batch,training=False).numpy()
    for i,d in enumerate(ds):print(n,i, np.round((z+d)*50,1))
