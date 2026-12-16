from pathlib import Path
import numpy as np, csv, zipfile, hashlib, random, json
from PIL import Image, ImageOps
from collections import Counter
from treinar_modelo_externo import clean_original_splits, split_external, ROOT, tf, keras
import os
os.chdir(ROOT)
tf.config.threading.set_intra_op_parallelism_threads(6)
tf.config.threading.set_inter_op_parallelism_threads(2)
keras.utils.set_random_seed(42)
train,val,audit=clean_original_splits()
fig,test,_=split_external()
def load(p):
    with Image.open(p) as im:
        return ImageOps.exif_transpose(im).convert('RGB')
def signature(p):
    a=np.asarray(load(p).convert('L').resize((17,16)),dtype=float)
    return [int.from_bytes(np.packbits(np.diff(x)>0)) for x in [a,a[:,::-1],a[::-1],a[::-1,::-1]]]
known=[signature(r['path'])[0] for r in train+val+fig+test]
ex={r['filename'] for r in csv.DictReader(open('exclusoes_kaggle.csv'))}
z=zipfile.ZipFile('kaggle_lpp.zip')
rng=random.Random(42)
extra,hold=[],[]
for label,roman in enumerate(['I','II','III','IV']):
    rec=[]
    for n in sorted(z.namelist()):
        if not n.startswith('Dataset/Stage_'+roman+'/') or Path(n).name in ex:continue
        p=Path('dataset/kaggle_lpp')/('estagio'+str(label+1))/Path(n).name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(z.read(n))
        h=signature(p)
        if min((i^j).bit_count() for i in h for j in known)<=22:
            print('similar',p.name);continue
        known.append(h[0])
        rec.append(dict(path=p,label=label,hash=hashlib.sha256(p.read_bytes()).hexdigest()))
    rng.shuffle(rec)
    k=round(len(rec)*.25)
    hold.extend(rec[:k]);extra.extend(rec[k:])
sets={'validacao':val,'figshare':test,'kaggle':hold,'treino':train,'fig_treino':fig,'novo_treino':extra}
seen=set()
records=[]
for name,items in sets.items():
    for r in items:
        if r['hash'] not in seen:
            seen.add(r['hash'])
            records.append((name,r['label'],str(Path(r['path']).resolve().relative_to(ROOT)),r['hash']))
print(Counter(r[0] for r in records))
with open('manifesto_lpp.csv','w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['grupo','rotulo_0_a_3','arquivo','sha256']);wr.writerows(records)
m=keras.models.load_model('modelo_lesao_lpp.h5',compile=False)
print([l.name for l in m.layers])
extract=keras.Sequential(m.layers[:2])
xs=[]
for i in range(0,len(records),24):
    batch=np.stack([np.asarray(load(r[2]).resize((224,224)),np.float32)/255 for r in records[i:i+24]])
    xs.append(extract(batch,training=False).numpy())
    if i%240==0:print(i)
x=np.concatenate(xs)
np.savez('features_lpp.npz',x=x,y=[r[1] for r in records],g=[r[0] for r in records])
print(x.shape)
