from pathlib import Path
import csv,hashlib,time,requests,onnxruntime as ort,numpy as np
from PIL import Image,ImageOps
from extrair_dino import entrada,extrair
ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'dino_base_u8.onnx'
def carregar():
    o=ort.SessionOptions()
    o.intra_op_num_threads=5
    o.inter_op_num_threads=1
    return ort.InferenceSession(str(MODEL),sess_options=o,providers=['CPUExecutionProvider'])
def main():
    if not MODEL.exists():
        meta=requests.get('https://huggingface.co/api/models/Xenova/dinov2-base?blobs=true',timeout=20).json()
        nome='onnx/model_uint8.onnx'
        sha=next(x['lfs']['sha256'] for x in meta['siblings'] if x['rfilename']==nome)
        r=requests.get('https://huggingface.co/Xenova/dinov2-base/resolve/'+meta['sha']+'/'+nome,timeout=90)
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest()==sha
        MODEL.write_bytes(r.content)
        print(sha)
    s=carregar()
    print([(i.name,i.shape) for i in s.get_outputs()])
    rows=list(csv.DictReader(open(ROOT/'manifesto_lpp.csv')))
    xs=[]
    t=time.time()
    for i,r in enumerate(rows):
        p=ROOT/r['arquivo']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        with Image.open(p) as im:
            xs.append(extrair(s,[entrada(ImageOps.exif_transpose(im))]))
        if i in (0,10) or i%150==0: print(i,round(time.time()-t,1))
    np.save(ROOT/'base_features.npy',np.concatenate(xs))
if __name__=='__main__':main()
