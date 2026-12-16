import numpy as np,onnxruntime as ort,requests,csv,time,hashlib
from pathlib import Path
from PIL import Image,ImageOps
def session():
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=5
    opt.inter_op_num_threads=1
    return ort.InferenceSession(str(Path(__file__).resolve().with_name('dino_small.onnx')),sess_options=opt,providers=['CPUExecutionProvider'])
def entrada(im):
    rgb=im.convert('RGB').resize((224,224),Image.Resampling.BICUBIC)
    return ((np.asarray(rgb,np.float32)/255-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])).transpose(2,0,1)
def extrair(s,b):
    h=s.run(None,{'pixel_values':np.stack(b)})[0]
    return np.concatenate([h[:,0],h[:,1:].mean(axis=1)],axis=1)
if __name__=='__main__':
    p=Path('dino_small.onnx')
    if not p.exists():
        meta=requests.get('https://huggingface.co/api/models/Xenova/dinov2-small?blobs=true').json()
        sha=next(x['lfs']['sha256'] for x in meta['siblings'] if x['rfilename']=='onnx/model.onnx')
        r=requests.get('https://huggingface.co/Xenova/dinov2-small/resolve/'+meta['sha']+'/onnx/model.onnx',timeout=100)
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest()==sha
        p.write_bytes(r.content)
        print(sha)
    s=session()
    print([(t.name,t.shape) for t in s.get_outputs()])
    rows=list(csv.DictReader(open('manifesto_lpp.csv')))
    t=time.time()
    chunks=[]
    for i in range(0,len(rows),8):
        b=[]
        for r in rows[i:i+8]:
            with Image.open(r['arquivo']) as im:
                b.append(entrada(ImageOps.exif_transpose(im)))
        chunks.append(extrair(s,b))
        if i%160==0:print(i,round(time.time()-t,1))
    np.save('dino_features.npy',np.concatenate(chunks))
