from extrair_base import carregar,entrada,extrair,Image,ImageOps,ROOT,csv
from treinar_tela import simular
import numpy as np,time
s=carregar()
t=time.time()
rows=list(csv.DictReader(open(ROOT/'manifesto_lpp.csv')))[:318]
x=[]
for i,r in enumerate(rows):
    with Image.open(ROOT/r['arquivo']) as im:
        b=entrada(simular(ImageOps.exif_transpose(im),i+817))
    x.append(extrair(s,[b]))
    if i%100==0:print(i,round(time.time()-t,1))
np.save(ROOT/'base_simuladas.npy',np.concatenate(x))
